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
