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

    # 1D bias tensor (M_f == 1) must not collapse X_c to 0 or blow up b_c_norm
    bias = torch.randn((256,)) * 0.05 + 0.1
    b_prof = analyze_single_tensor(
        bias,
        identity={"precision": "fp32", "step": 0, "layer": 0, "rank": 0, "module": "self_attn.k_proj", "operand": "bias", "consumer_role": "forward"},
    )
    assert b_prof["canonical_shape"] == [256]
    assert max(abs(v) for v in b_prof["generative_model"]["chan_norm_bias_quantiles"]) < 1e-6
    assert abs(b_prof["generative_model"]["z_stats"]["std"] - 1.0) < 0.25

    db_path = tmp_path / "bias_profiles.json"
    db_path.write_text(
        json.dumps({"model_name": "QwenDemo", "detected_scale_rule": "ocp_floor", "aggregated_profiles": {"fp32|step_0000|layer_all|self_attn.k_proj|bias|forward": b_prof}}),
        encoding="utf-8",
    )
    gen = OperandGenerator(str(db_path))
    syn_b = gen.generate(key="self_attn.k_proj", dtype="float32", seed=9)["tensor"]
    assert list(syn_b.shape) == [256]
    assert bool(torch.isfinite(syn_b).all())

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


