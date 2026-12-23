"""PyTorch-backed unit tests: BF16 metrics, Ascend MXFP8 packing, directional/outlier/preset/batch generation."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def test_bf16_metrics_and_edge_stress() -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit.generator import OperandGenerator
    from llm_operand_toolkit.metrics import eval_bf16_metrics

    gen = OperandGenerator(None)
    bundle = gen.generate_standalone_stress(
        shape=(128, 256), dtype="float32", stress_kind="bf16_edge", stress_fraction=1.0
    )
    m = eval_bf16_metrics(bundle["tensor"])
    assert m["subnormal_rate"] > 0.10
    assert m["overflow_rate"] == 0.0
    assert m["sqnr_db"] > 35.0
    assert bundle["tensor"].dtype == torch.float32


def test_ascend_mxfp8_pack_expand_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit.metrics import expand_ascend_e8m0_scale, pack_ascend_mxfp8

    g = torch.Generator().manual_seed(123)
    for ax in (-1, -2):
        x = torch.randn((97, 131), generator=g)
        pk = pack_ascend_mxfp8(x, axis=ax, scale_rule="ocp_floor")
        s = expand_ascend_e8m0_scale(pk["scale_u8"], tuple(x.shape), ax, 32, None)
        deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s
        assert torch.allclose(deq, pk["dequantized"], atol=0.0, rtol=0.0)

    ends = [0, 1, 32, 97, 161]
    xm = torch.randn((185, 64), generator=g)
    xm[161:] = 0.0
    pk = pack_ascend_mxfp8(xm, axis=0, scale_rule="ocp_floor", group_ends=ends)
    s = expand_ascend_e8m0_scale(pk["scale_u8"], tuple(xm.shape), 0, 32, ends)
    deq = pk["payload_u8"].view(torch.float8_e4m3fn).float() * s
    assert torch.allclose(deq, pk["dequantized"], atol=0.0, rtol=0.0)
    assert bool((deq[161:] == 0).all())


def test_all_base_distributions_and_directional_outliers() -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit.generator import OperandGenerator
    from llm_operand_toolkit.presets import BASE_DISTRIBUTIONS

    gen = OperandGenerator(None)
    for dist in BASE_DISTRIBUTIONS:
        out = gen.generate_parametric(shape=(64, 128), dist=dist, rms=0.25, dtype="bfloat16", seed=7)
        assert out["shape"] == [64, 128]
        assert out["tensor"].dtype == torch.bfloat16

    # Directional column outliers + contiguous zero rows + block_head spikes
    out = gen.generate_parametric(
        shape=(128, 256),
        dist="normal",
        rms=0.1,
        dtype="float32",
        col_scale_mode="outlier_cols",
        col_outlier_ratio=0.05,
        col_outlier_mult=20.0,
        zero_row_ratio=0.25,
        zero_row_contiguous=True,
        outlier_mode="block_head",
        outlier_ratio=0.2,
        outlier_mult=30.0,
        outlier_sign="pos",
        pack_mxfp8=True,
    )
    t = out["tensor"]
    assert bool((t[96:] == 0).all())
    assert float(t[:96].abs().max().item()) > 1.0
    assert "mxfp8" in out


def test_all_presets_and_batch_suite(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from llm_operand_toolkit.generator import OperandGenerator, run_batch_config
    from llm_operand_toolkit.presets import list_presets

    gen = OperandGenerator(None)
    for pname in list_presets():
        shape = [32, 128, 32] if pname == "cancel_pair" else [64, 128]
        bundle = gen.generate_from_spec({"preset": pname, "shape": shape, "seed": 11})
        assert "tensor" in bundle or ("A" in bundle and "B" in bundle and "ref_fp64" in bundle)

    cfg = {
        "out_dir": str(tmp_path / "suite_out"),
        "defaults": {"dtype": "bfloat16", "seed": 42},
        "cases": [
            {"name": "c1", "preset": "dpsk_swiglu_act", "shape": [64, 128], "pack_mxfp8": True},
            {"name": "c2", "preset": "qwen_attn_act", "shape": [64, 128], "export_format": "npy"},
            {"name": "c3", "preset": "bf16_edge", "shape": [64, 128]},
            {"name": "c4", "preset": "cancel_pair", "shape": [16, 64, 16]},
        ],
    }
    cfg_path = tmp_path / "suite.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    manifest = run_batch_config(str(cfg_path))
    assert manifest["num_cases"] == 4
    assert (tmp_path / "suite_out" / "suite_manifest.json").is_file()
    assert (tmp_path / "suite_out" / "c2.npy").is_file()


def test_profile_roundtrip_and_random_override(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit.analyzer import analyze_single_tensor
    from llm_operand_toolkit.generator import OperandGenerator

    x = torch.randn((128, 64))
    x[80:] = 0.0
    prof = analyze_single_tensor(
        x,
        identity={"precision": "bf16", "step": 30, "layer": 0, "rank": 0, "module": "mlp.down_proj", "operand": "activation", "consumer_role": "forward"},
    )
    db_path = tmp_path / "profiles.json"
    db_path.write_text(
        json.dumps({"model_name": "Demo", "detected_scale_rule": "ocp_floor", "aggregated_profiles": {"bf16|step_0030|layer_all|mlp.down_proj|activation|forward": prof}}),
        encoding="utf-8",
    )
    gen = OperandGenerator(str(db_path))
    out = gen.generate(key="random", key_filter="mlp.down_proj", outlier_mode="col", outlier_count=2, outlier_mult=20.0, dtype="bfloat16")
    assert out["shape"] == [128, 64]
    assert out["tensor"].dtype == torch.bfloat16


def test_normalize_device_and_1d_bias_and_causal_scores(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    import math

    from llm_operand_toolkit.analyzer import analyze_single_tensor
    from llm_operand_toolkit.generator import OperandGenerator
    from llm_operand_toolkit.metrics import normalize_device

    assert normalize_device("cuda") == "cuda:0"
    assert normalize_device("cuda:3") == "cuda:3"
    assert normalize_device("cpu") == "cpu"

    # 1D bias tensor (M_f == 1) preserves block-32 scale envelope without collapsing X_c or blowing up b_c_norm
    bias = torch.randn((256,)) * 0.05 + 0.1
    b_prof = analyze_single_tensor(
        bias,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "self_attn.k_proj", "operand": "bias", "consumer_role": "forward"},
    )
    assert b_prof["canonical_shape"] == [256]
    assert max(abs(v) for v in b_prof["generative_model"]["chan_norm_bias_quantiles"]) < 1e-6
    z_st = b_prof["generative_model"]["z_stats"]
    assert abs(math.hypot(z_st["mean"], z_st["std"]) - 1.0) < 0.15
    assert z_st["std"] > 0.15

    # Heterogeneous block-32 1D bias (like Qwen k_proj.bias) must match real MXFP8 SQNR closely
    g_b = torch.Generator().manual_seed(17)
    bias_het = torch.cat([torch.randn((128,), generator=g_b) * 0.02, torch.randn((128,), generator=g_b) * 2.5])
    bh_prof = analyze_single_tensor(
        bias_het,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "self_attn.k_proj", "operand": "bias", "consumer_role": "forward"},
    )
    db_path = tmp_path / "bias_profiles.json"
    db_path.write_text(
        json.dumps({"model_name": "QwenDemo", "detected_scale_rule": "ocp_floor", "aggregated_profiles": {"fp32|step_0000|layer_all|self_attn.k_proj|bias|forward": bh_prof}}),
        encoding="utf-8",
    )
    gen = OperandGenerator(str(db_path))
    syn_b = gen.generate(key="self_attn.k_proj", dtype="float32", seed=9)["tensor"]
    assert list(syn_b.shape) == [256]
    assert bool(torch.isfinite(syn_b).all())
    from llm_operand_toolkit.metrics import eval_mxfp8_axis_metrics

    sq_real_b = eval_mxfp8_axis_metrics(bias_het, axis=0)["sqnr_db"]
    sq_syn_b = eval_mxfp8_axis_metrics(syn_b, axis=0)["sqnr_db"]
    assert abs(sq_real_b - sq_syn_b) < 2.0

    # Causal attention Scores with -inf and -finfo.max must produce strictly finite JSON-safe profiles
    scores = torch.randn((4, 64, 64))
    tri = torch.triu(torch.ones((64, 64), dtype=torch.bool), diagonal=1)
    scores[:, tri] = float("-inf")
    s_prof = analyze_single_tensor(
        scores,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "self_attn", "operand": "attn_scores", "consumer_role": "forward"},
    )
    assert math.isfinite(s_prof["global"]["rms"])
    assert math.isfinite(s_prof["bf16_metrics"]["sqnr_db"])
    assert math.isfinite(s_prof["mxfp8_axis_neg1"]["sqnr_db"])
    assert s_prof["global"]["nonfinite_ratio"] > 0.4
    json.dumps(s_prof, allow_nan=False)

    scores_fmin = torch.randn((4, 64, 64))
    scores_fmin[:, tri] = torch.finfo(torch.float32).min
    sf_prof = analyze_single_tensor(
        scores_fmin,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "self_attn", "operand": "attn_scores", "consumer_role": "forward"},
    )
    assert math.isfinite(sf_prof["global"]["rms"])
    assert math.isfinite(sf_prof["bf16_metrics"]["sqnr_db"])
    assert math.isfinite(sf_prof["mxfp8_axis_neg1"]["sqnr_db"])
    json.dumps(sf_prof, allow_nan=False)


def test_analyzer_markdown_report_per_layer_breakdown(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from llm_operand_toolkit.analyzer import write_markdown_report

    def _entry(lyr: int | str, mx: bool):
        return {
            "canonical_shape": [11680, 3072],
            "identity": {"precision": "bf16", "step": 185, "layer": lyr, "mx_enabled": mx},
            "global": {"rms": 2.2, "absmax": 32.0, "excess_kurtosis": 11.4, "skewness": 0.0},
            "structure": {"chan_absmax_max_over_med": 1.6, "row_rms_max_over_med": 1.2},
            "bf16_metrics": {"sqnr_db": 350.0},
            "mxfp8_axis_neg1": {"sqnr_db": 29.5, "crest_p50_p90_p99_max": [2.2, 3.5, 5.2, 5.6]},
            "mxfp8_axis_neg2": {"sqnr_db": 29.5, "crest_p50_p90_p99_max": [2.2, 3.5, 5.2, 5.6]},
            "distribution_tags": ["high_block32_crest"],
        }

    agg = {"bf16|step_0185|layer_all|ffn.experts.down_proj|activation|forward": _entry("all", True)}
    pl = {
        "bf16|step_0185|layer_01|ffn.experts.down_proj|activation|forward": _entry(1, True),
        "bf16|step_0185|layer_92|ffn.experts.down_proj|activation|forward": _entry(92, False),
    }
    out_md = tmp_path / "analysis_report.md"
    write_markdown_report(str(out_md), "Kimi-K3", agg, {"ocp_floor": 4}, per_layer_profiles=pl)
    txt = out_md.read_text(encoding="utf-8")
    assert "## Per-Layer Breakdown" in txt
    assert "| `MXFP8` |" in txt
    assert "| `BF16` |" in txt


def test_gen_data_in_memory_single_and_triplet(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit import gen_data, gen_matmul_data
    from llm_operand_toolkit.matmul_sim import eval_three_matmul_precision, quick_spatial_metrics
    from llm_operand_toolkit.presets import list_triplet_presets

    # 1. Single tensor: returns torch.Tensor directly & writes NO files by default
    before_files = set(tmp_path.iterdir())
    x = gen_data(preset="kimi_down_act", shape=(128, 256), dtype="bfloat16", seed=13)
    assert isinstance(x, torch.Tensor)
    assert list(x.shape) == [128, 256]
    assert x.dtype == torch.bfloat16
    assert set(tmp_path.iterdir()) == before_files

    # Stress preset also returns plain torch.Tensor directly unless pack_mxfp8=True / return_bundle=True
    x_stress = gen_data(preset="mxfp8_e8m0_boundary", shape=(64, 128), seed=5)
    assert isinstance(x_stress, torch.Tensor)
    b_stress = gen_data(preset="mxfp8_e8m0_boundary", shape=(64, 128), pack_mxfp8=True, seed=5)
    assert isinstance(b_stress, dict) and "tensor" in b_stress and "mxfp8" in b_stress

    # 2. Architectural & 2D spatial features verification
    x_dc = gen_data(preset="dpsk_wqb_act", shape=(256, 256), dtype="float32", seed=7)
    col_rms = x_dc.pow(2).mean(dim=0).sqrt().clamp_min(1e-12)
    col_cons = (x_dc.mean(dim=0).abs() / col_rms)
    assert float(col_cons.max().item()) >= 0.85

    x_rope = gen_data(preset="dpsk_wqb_wt", shape=(128, 512), dtype="float32", seed=7)
    c_rms = x_rope.pow(2).mean(dim=0).sqrt()
    assert float(c_rms[192].item()) > 2.5 * float(c_rms.median().item())
    assert float(c_rms[192 + 256].item()) > 2.5 * float(c_rms.median().item())

    x_l92 = gen_data(preset="kimi_l92_grad", shape=(256, 128), dtype="float32", seed=7)
    sp_l92 = quick_spatial_metrics(x_l92)
    assert sp_l92["zero_row_pct"] > 20.0
    assert sp_l92["row0_ratio"] > 5.0

    # 3. All 8 curated 3-MatMul triplet presets (Dense + MoE) with compute_ref & pack_mxfp8
    for tname in list_triplet_presets():
        pkg = gen_data(preset=tname, M=96, C_in=64, C_out=96, compute_ref=True, pack_mxfp8=True, seed=21)
        assert pkg["mode"] == "triplet"
        assert list(pkg["X"].shape) == [96, 64]
        assert list(pkg["dY"].shape) == [96, 96]
        if pkg["architecture"] == "moe":
            assert pkg["W"].ndim == 3 and pkg["group_list"] is not None
            assert pkg["group_list"].dtype == torch.int64
            if pkg["group_ends"][-1] < 96:
                assert bool((pkg["X"][pkg["group_ends"][-1] :] == 0).all())
                assert bool((pkg["dY"][pkg["group_ends"][-1] :] == 0).all())
        else:
            assert list(pkg["W"].shape) == [64, 96]
            assert pkg["group_list"] is None
        assert set(pkg["ref"].keys()) == {"Y", "dX", "dW"}
        assert set(pkg["mxfp8"].keys()) >= {"fwd", "dgrad", "wgrad"}
        mm_eval = eval_three_matmul_precision(pkg["X"], pkg["W"], pkg["dY"], group_ends=pkg["group_ends"])
        assert all(k in mm_eval for k in ("fwd", "dgrad", "wgrad"))

    # 4. Explicit out_in layout matches PyTorch nn.Linear W [C_out, C_in]
    pkg_oi = gen_matmul_data(preset="qwen_mlp_down_triplet", M=64, C_in=128, C_out=64, weight_layout="out_in", compute_ref=True)
    assert list(pkg_oi["W"].shape) == [64, 128]
    assert list(pkg_oi["ref"]["dW"].shape) == [64, 128]

    # 5. Profile-driven triplet generation (both MoE in_out and Qwen out_in)
    from llm_operand_toolkit.analyzer import analyze_single_tensor

    p_x = analyze_single_tensor(
        torch.randn((96, 64)),
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "mlp.down_proj", "operand": "activation", "consumer_role": "forward", "source_format": "ctlab_manifest"},
    )
    p_w = analyze_single_tensor(
        torch.randn((32, 64)) * 0.02,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "mlp.down_proj", "operand": "weights", "consumer_role": "forward", "source_format": "ctlab_manifest"},
    )
    p_dy = analyze_single_tensor(
        torch.randn((96, 32)) * 1e-4,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "mlp.down_proj", "operand": "activation_grad", "consumer_role": "dgrad_and_wgrad", "source_format": "ctlab_manifest"},
    )
    assert "spatial_model" in p_x["generative_model"]
    db_path = tmp_path / "triplet_profiles.json"
    db_path.write_text(
        json.dumps(
            {
                "model_name": "QwenMini",
                "detected_scale_rule": "ocp_floor",
                "aggregated_profiles": {
                    "fp32|step_0000|layer_all|mlp.down_proj|activation|forward": p_x,
                    "fp32|step_0000|layer_all|mlp.down_proj|weights|forward": p_w,
                    "fp32|step_0000|layer_all|mlp.down_proj|activation_grad|dgrad_and_wgrad": p_dy,
                },
            }
        ),
        encoding="utf-8",
    )
    prof_pkg = gen_matmul_data(profiles=str(db_path), module="mlp.down_proj", M=80, weight_layout="in_out", compute_ref=True)
    assert list(prof_pkg["X"].shape) == [80, 64]
    assert list(prof_pkg["W"].shape) == [64, 32]
    assert list(prof_pkg["dY"].shape) == [80, 32]
    assert list(prof_pkg["ref"]["Y"].shape) == [80, 32]


def test_v31_fp8_grid_sr_and_spectral_coupling(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit import (
        compute_spectral_gain,
        eval_mxfp8_axis_metrics,
        eval_three_matmul_precision,
        gen_matmul_data,
        pack_ascend_mxfp8,
        safe_bias_variance_metrics,
    )
    from llm_operand_toolkit.analyzer import analyze_single_tensor
    from llm_operand_toolkit.generator import OperandGenerator

    # 1. Exact FP8 stochastic rounding ('sr') must be unbiased compared to 'rne'
    g = torch.Generator().manual_seed(101)
    x_sr = torch.full((4096, 32), 0.1333, dtype=torch.float32)  # between FP8 grid points
    q_rne = pack_ascend_mxfp8(x_sr, axis=-1, rounding_mode="rne")["dequantized"]
    q_sr = pack_ascend_mxfp8(x_sr, axis=-1, rounding_mode="sr", sr_seed=7)["dequantized"]
    err_rne = abs(float(q_rne.mean().item()) - 0.1333)
    err_sr = abs(float(q_sr.mean().item()) - 0.1333)
    assert err_sr < 0.002 and err_sr < err_rne
    bv_sr = safe_bias_variance_metrics(x_sr, q_sr)
    assert abs(bv_sr["rel_bias"]) < 0.02

    # 2. Cliff-safe FP8-grid weight synthesis must preserve ~70 dB BF16 weights without ocp_floor cliff drop
    w_raw = torch.randn((2, 128, 256), generator=g) * 0.0223
    g_scale = 2.0 ** (int(torch.floor(torch.log2(w_raw.abs().max())).item()) - 8)
    q_fp8 = (w_raw / g_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    q_u8 = q_fp8.view(torch.uint8)
    bad_m = ((q_u8 & 0x78) != 0) & ((q_u8 & 0x07) == 0x07)
    q_u8 = torch.where(bad_m, q_u8 - 1, q_u8)
    w_grid = (q_u8.view(torch.float8_e4m3fn).float() * g_scale).to(torch.bfloat16)
    # Perturb ~12% of small elements by 1 BF16 ULP toward safe interior
    w_f = w_grid.float()
    nz = w_f != 0
    ulp = torch.where(nz, torch.exp2(torch.floor(torch.log2(w_f.abs().clamp_min(1e-12))) - 7), torch.zeros_like(w_f))
    elig = nz & (ulp <= 2e-4)
    flip = elig & (torch.rand(w_f.shape, generator=g) < 0.08)
    val_sgn = torch.sign(w_f)
    delta = val_sgn * torch.where((q_u8 & 7) == 6, -ulp, ulp)
    w_real_fp8 = torch.where(flip, w_f + delta, w_f).to(torch.bfloat16)

    w_prof = analyze_single_tensor(
        w_real_fp8.float(),
        identity={"precision": "bf16", "step": 30, "layer": 0, "rank": 0, "module": "ffn.experts.down_proj", "operand": "weights", "consumer_role": "forward"},
    )
    real_w_sqnr = eval_mxfp8_axis_metrics(w_real_fp8.float(), axis=-1)["sqnr_db"]
    assert w_prof["fp8_grid_init"]["enabled"] is True and real_w_sqnr > 55.0

    db_p = tmp_path / "fp8_grid_w.json"
    db_p.write_text(
        json.dumps({"model_name": "DeepSeek-V4.1", "detected_scale_rule": "ocp_floor", "aggregated_profiles": {"bf16|step_0030|layer_all|ffn.experts.down_proj|weights|forward": w_prof}}),
        encoding="utf-8",
    )
    gen = OperandGenerator(str(db_p))
    syn_w = gen.generate(key="ffn.experts.down_proj", shape=(2, 128, 256), dtype="bfloat16", seed=13)["tensor"]
    syn_w_sqnr = eval_mxfp8_axis_metrics(syn_w.float(), axis=-1)["sqnr_db"]
    assert abs(real_w_sqnr - syn_w_sqnr) < 2.5

    # 3. Subspace spectral coupling boosts Fwd spectral_gain & output SQNR while preserving X and rms(W)
    pkg_iso = gen_matmul_data(preset="dpsk_attn_wqa_triplet", M=128, C_in=256, C_out=128, dtype="float32", seed=33, spectral_coupling=0.0)
    pkg_cpl = gen_matmul_data(preset="dpsk_attn_wqa_triplet", M=128, C_in=256, C_out=128, dtype="float32", seed=33, spectral_coupling=0.5, spectral_rank=16)
    assert torch.equal(pkg_iso["X"], pkg_cpl["X"])
    rms_w0 = float(pkg_iso["W"].pow(2).mean().sqrt().item())
    rms_w1 = float(pkg_cpl["W"].pow(2).mean().sqrt().item())
    assert abs(rms_w0 - rms_w1) / rms_w0 < 0.02

    g_iso = compute_spectral_gain(pkg_iso["X"], pkg_iso["W"], pkg_iso["dY"])
    g_cpl = compute_spectral_gain(pkg_cpl["X"], pkg_cpl["W"], pkg_cpl["dY"])
    assert g_cpl["fwd"] > g_iso["fwd"] * 1.35

    ev_cpl = eval_three_matmul_precision(pkg_cpl["X"], pkg_cpl["W"], pkg_cpl["dY"], eval_bf16=False, rounding_mode="sr", sr_seed=5)
    assert ev_cpl["fwd"]["spectral_gain"] == g_cpl["fwd"]
    assert "mxfp8_scale_bias_pct" in ev_cpl["fwd"] and "mxfp8_bias_energy_pct" in ev_cpl["fwd"]


def test_v32_hadamard_exactness_and_mxfp8_ablation() -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit import (
        evaluate_layer_ablation,
        gen_matmul_data,
        make_hadamard_matrix,
        simulate_multistep_wgrad_drift,
        simulate_three_matmul,
    )

    # 1. Balanced randomized Hadamard matrix is strictly orthonormal and flattens spikes + DC vectors
    q32 = make_hadamard_matrix(32, seed=42)
    assert torch.allclose(q32 @ q32.T, torch.eye(32), atol=1e-5)
    assert torch.allclose(q32.T @ q32, torch.eye(32), atol=1e-5)
    spike = torch.zeros(32)
    spike[7] = 100.0
    rot_s = spike @ q32
    assert float(rot_s.abs().max().item() / rot_s.pow(2).mean().sqrt().item()) < 1.05
    ones = torch.ones(32)
    assert abs(float((ones @ q32)[0].item())) < 1e-5

    # 2. Block-32 Hadamard rotation preserves FP32 3-MatMul bit-accurately on both Dense (non-mult-32) and MoE grouped shapes
    g = torch.Generator().manual_seed(77)
    X_d = torch.randn((75, 133), generator=g)
    W_d = torch.randn((133, 99), generator=g) * 0.05
    dY_d = torch.randn((75, 99), generator=g) * 1e-3
    ref_d = simulate_three_matmul(X_d, W_d, dY_d, quant_mode="fp32")
    had_d = simulate_three_matmul(X_d, W_d, dY_d, quant_mode="fp32", hadamard_block_size=32)
    for k in ("Y", "dX", "dW"):
        assert torch.allclose(ref_d[k], had_d[k], rtol=1e-4, atol=1e-4)

    ends_m = [0, 17, 53, 121]
    X_m = torch.randn((130, 96), generator=g)
    X_m[121:] = 0.0
    W_m = torch.randn((4, 96, 64), generator=g) * 0.05
    dY_m = torch.randn((130, 64), generator=g) * 1e-3
    dY_m[121:] = 0.0
    ref_m = simulate_three_matmul(X_m, W_m, dY_m, group_ends=ends_m, quant_mode="fp32")
    had_m = simulate_three_matmul(X_m, W_m, dY_m, group_ends=ends_m, quant_mode="fp32", hadamard_block_size=32)
    for k in ("Y", "dX", "dW"):
        assert torch.allclose(ref_m[k], had_m[k], rtol=1e-4, atol=1e-4)

    # 3. Single-step ablation & multi-step wgrad drift: Ceil+SR eliminates negative scale bias and beats Floor+RNE at T=32
    pkg = gen_matmul_data(preset="kimi_moe_down_triplet", M=128, C_in=96, C_out=96, num_experts=2, dtype="float32", seed=19)
    strats = ["baseline_floor_rne", "ceil_bwd_sr", "hadamard32_ceil_bwd_sr"]
    ab = evaluate_layer_ablation(pkg["X"], pkg["W"], pkg["dY"], group_ends=pkg["group_ends"], strategy_names=strats, seed=19)
    assert abs(ab["ceil_bwd_sr"]["fwd"]["mxfp8_scale_bias_pct"]) < abs(ab["baseline_floor_rne"]["fwd"]["mxfp8_scale_bias_pct"]) + 0.25
    assert ab["hadamard32_ceil_bwd_sr"]["wgrad"]["mxfp8_sqnr_db"] > ab["ceil_bwd_sr"]["wgrad"]["mxfp8_sqnr_db"] - 0.5

    drift = simulate_multistep_wgrad_drift(
        pkg["X"], pkg["W"], pkg["dY"], group_ends=pkg["group_ends"], steps=(1, 8, 32), strategy_names=strats, max_bootstrap_rows=128, seed=19
    )
    assert drift["steps"] == [1, 8, 32]
    # Unbiased ceil+SR must gain > +8 dB from T=1 to T=32 (theoretical +15 dB)
    sr_gain = drift["curves"]["ceil_bwd_sr"][-1]["sqnr_db"] - drift["curves"]["ceil_bwd_sr"][0]["sqnr_db"]
    assert sr_gain > 8.0
    assert drift["curves"]["hadamard32_ceil_bwd_sr"][-1]["sqnr_db"] > drift["curves"]["baseline_floor_rne"][-1]["sqnr_db"]


def test_v33_auto_spectral_coupling_and_backfill(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit import (
        backfill_module_coupling,
        compute_spectral_gain,
        gen_matmul_data,
    )
    from llm_operand_toolkit.adapters import save_torch_as_npy
    from llm_operand_toolkit.analyzer import analyze_single_tensor

    # 1. Exact joint target_gamma_fwd + target_gamma_dgrad calibration (dense)
    pkg0 = gen_matmul_data(preset="dpsk_attn_wqa_triplet", M=128, C_in=256, C_out=128, dtype="float32", seed=21)
    pkg1 = gen_matmul_data(
        preset="dpsk_attn_wqa_triplet",
        M=128,
        C_in=256,
        C_out=128,
        dtype="float32",
        seed=21,
        target_gamma_fwd=1.90,
        target_gamma_dgrad=1.45,
        spectral_rank=16,
    )
    assert torch.equal(pkg0["X"], pkg1["X"])
    assert torch.equal(pkg0["dY"], pkg1["dY"])
    rms_w0 = float(pkg0["W"].pow(2).mean().sqrt().item())
    rms_w1 = float(pkg1["W"].pow(2).mean().sqrt().item())
    assert abs(rms_w0 - rms_w1) / rms_w0 < 0.02
    assert pkg1["spectral_coupling"]["mode"] == "target"

    g1 = compute_spectral_gain(pkg1["X"], pkg1["W"], pkg1["dY"])
    assert abs(g1["fwd"] - 1.90) < 0.12, f"Expected gamma_fwd ~ 1.90, got {g1['fwd']}"
    assert abs(g1["dgrad"] - 1.45) < 0.12, f"Expected gamma_dgrad ~ 1.45, got {g1['dgrad']}"

    # 2. Exact MoE 3D target_gamma_fwd calibration
    pkg_moe = gen_matmul_data(
        preset="kimi_moe_down_triplet",
        M=128,
        C_in=96,
        C_out=96,
        num_experts=2,
        dtype="float32",
        seed=22,
        target_gamma_fwd=1.60,
        spectral_rank=16,
    )
    g_moe = compute_spectral_gain(pkg_moe["X"], pkg_moe["W"], pkg_moe["dY"], group_ends=pkg_moe["group_ends"])
    assert abs(g_moe["fwd"] - 1.60) < 0.12, f"Expected MoE gamma_fwd ~ 1.60, got {g_moe['fwd']}"

    # 3. End-to-end backfill_module_coupling -> profiles.json -> spectral_coupling="auto" (with ctlab [C_out, C_in] weight layout)
    x_npy = tmp_path / "X.npy"
    w_npy = tmp_path / "W.npy"
    dy_npy = tmp_path / "dY.npy"
    w_out_in = pkg1["W"].transpose(0, 1).contiguous()
    save_torch_as_npy(pkg1["X"], str(x_npy))
    save_torch_as_npy(w_out_in, str(w_npy))
    save_torch_as_npy(pkg1["dY"], str(dy_npy))

    id_base = {"source_format": "ctlab_manifest", "precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "attn.wq_a"}
    px = analyze_single_tensor(pkg1["X"], identity={**id_base, "operand": "activation", "consumer_role": "forward", "source_file": str(x_npy)})
    pw = analyze_single_tensor(w_out_in, identity={**id_base, "operand": "weights", "consumer_role": "forward", "source_file": str(w_npy)})
    pdy = analyze_single_tensor(pkg1["dY"], identity={**id_base, "operand": "activation_grad", "consumer_role": "dgrad_and_wgrad", "source_file": str(dy_npy)})

    kx = "fp32|step_0000|layer_00|attn.wq_a|activation|forward"
    kw = "fp32|step_0000|layer_00|attn.wq_a|weights|forward"
    kdy = "fp32|step_0000|layer_00|attn.wq_a|activation_grad|dgrad_and_wgrad"
    prof_path = tmp_path / "profiles.json"
    prof_path.write_text(
        json.dumps(
            {
                "schema": "llm_operand_profiles_v3",
                "model_name": "UnitTestModel",
                "detected_scale_rule": "ocp_floor",
                "aggregated_profiles": {
                    kx.replace("layer_00", "layer_all"): px,
                    kw.replace("layer_00", "layer_all"): pw,
                    kdy.replace("layer_00", "layer_all"): pdy,
                },
                "per_layer_profiles": {kx: px, kw: pw, kdy: pdy},
            }
        ),
        encoding="utf-8",
    )

    cpl = backfill_module_coupling(str(prof_path), device="cpu")
    assert "fp32|step_0000|layer_00|attn.wq_a" in cpl
    assert "fp32|step_0000|layer_all|attn.wq_a" in cpl
    rec_g_fwd = cpl["fp32|step_0000|layer_00|attn.wq_a"]["gamma_fwd"]
    rec_g_dg = cpl["fp32|step_0000|layer_00|attn.wq_a"]["gamma_dgrad"]
    assert abs(rec_g_fwd - g1["fwd"]) < 0.02
    assert abs(rec_g_dg - g1["dgrad"]) < 0.02

    auto_pkg = gen_matmul_data(
        profiles=str(prof_path),
        module="attn.wq_a",
        M=128,
        C_in=256,
        C_out=128,
        dtype="float32",
        seed=55,
        spectral_coupling="auto",
        spectral_rank=16,
    )
    assert auto_pkg["spectral_coupling"]["mode"] == "auto"
    g_auto = compute_spectral_gain(auto_pkg["X"], auto_pkg["W"], auto_pkg["dY"])
    assert abs(g_auto["fwd"] - rec_g_fwd) < 0.15, f"Auto gamma_fwd {g_auto['fwd']} vs {rec_g_fwd}"
    assert abs(g_auto["dgrad"] - rec_g_dg) < 0.15, f"Auto gamma_dgrad {g_auto['dgrad']} vs {rec_g_dg}"


def test_v34_precision_bench_end_to_end(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    from llm_operand_toolkit import run_precision_bench

    def fp32_ref_mm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        return torch.matmul(A.float(), B.float())

    def broken_nan_mm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
        out = torch.matmul(A.float(), B.float())
        out[0, 0] = float("nan")
        return out

    def leaky_moe_three_mm(X: torch.Tensor, W: torch.Tensor, dY: torch.Tensor, group_ends=None) -> dict:
        from llm_operand_toolkit.matmul_sim import simulate_three_matmul

        res = simulate_three_matmul(X, W, dY, group_ends=group_ends, quant_mode="fp32")
        if group_ends and group_ends[-1] < X.shape[0]:
            res["Y"] = res["Y"].clone()
            res["Y"][group_ends[-1] :] = 1.0  # deliberate capacity-tail leak
        return res

    # Run representative subset spanning all 5 tiers in quick mode (fast on CPU)
    subset_cases = [
        "dpsk_wq_a_spectral",
        "kimi_l92_fallback_trigger",
        "dir_col_outlier_dc",
        "edge_moe_unaligned_empty",
        "edge_catastrophic_cancel",
        "drift_dpsk_moe_wgrad_t32",
    ]
    out_dir = str(tmp_path / "bench_out")
    res = run_precision_bench(
        {
            "FP32_Custom2Arg": fp32_ref_mm,
            "MXFP8_Ceil_SR": "mxfp8_ceil_bwd_sr",
            "MXFP8_Floor_RNE": "mxfp8_floor_rne",
            "Broken_NaN": broken_nan_mm,
            "Leaky_MoE": leaky_moe_three_mm,
        },
        cases=subset_cases,
        quick=True,
        device="cpu",
        seed=42,
        out_dir=out_dir,
    )
    sc = res["scorecards"]
    assert sc["FP32_Custom2Arg"]["verdict"] == "PASS" and sc["FP32_Custom2Arg"]["score_100"] == 100.0
    assert sc["Broken_NaN"]["verdict"] == "FAIL" and sc["Broken_NaN"]["any_nan_inf"] is True
    assert sc["Leaky_MoE"]["verdict"] == "FAIL" and sc["Leaky_MoE"]["any_tail_leak"] is True
    assert sc["MXFP8_Ceil_SR"]["score_100"] >= sc["MXFP8_Floor_RNE"]["score_100"]

    # T5 multi-step drift: Ceil+SR must beat Floor+RNE cleanly
    drift_sr = next(r for r in res["results"]["MXFP8_Ceil_SR"] if r["id"] == "drift_dpsk_moe_wgrad_t32")
    drift_fl = next(r for r in res["results"]["MXFP8_Floor_RNE"] if r["id"] == "drift_dpsk_moe_wgrad_t32")
    assert drift_sr["metrics"]["sqnr_t_db"] > drift_fl["metrics"]["sqnr_t_db"] + 3.0

    # Artifacts saved cleanly
    assert (tmp_path / "bench_out" / "precision_bench_report.md").is_file()
    assert (tmp_path / "bench_out" / "precision_bench_results.json").is_file()
    assert (tmp_path / "bench_out" / "precision_bench_gallery.html").is_file()




