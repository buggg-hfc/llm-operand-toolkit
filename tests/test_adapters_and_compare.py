"""Pure-Python unit tests (no PyTorch required): adapters, presets, comparator, LFS resolver, configs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from llm_operand_toolkit.adapters import (
    CtlabManifestAdapter,
    normalize_group_ends,
    parse_ctlab_module_name,
)
from llm_operand_toolkit.comparator import (
    compare_profile_dbs,
    map_semantic_group,
    write_comparison_outputs,
)
from llm_operand_toolkit.presets import BASE_DISTRIBUTIONS, PRESETS, get_preset, list_presets

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_presets_integrity() -> None:
    names = list_presets()
    assert len(names) >= 18
    assert "dpsk_swiglu_act" in names
    assert "qwen_attn_act" in names
    assert "qwen_attn_probs" in names
    assert "qwen_massive_gate_act" in names
    assert "bf16_edge" in names
    assert "moe_unaligned_groups" in names
    for name in names:
        spec = get_preset(name)
        assert "description" in spec
        assert "mode" in spec
        if spec["mode"] == "parametric":
            assert spec["dist"] in BASE_DISTRIBUTIONS
    assert PRESETS["bf16_edge"]["stress_kind"] == "bf16_edge"


def test_ctlab_manifest_adapter_discovery(tmp_path: Path) -> None:
    manifest = {
        "schema_version": "1.0",
        "metadata": {
            "producer": "ctlab.capture_sft",
            "model_path": "/weights/Qwen2.5-3B",
            "training": "full_parameter_sft",
            "dtype": "fp32",
            "sequence_length": 64,
        },
        "data_bytes": 1024,
        "tensors": {
            "t_a": {"path": "tensors/t_a.npy", "dtype": "float32", "shape": [64, 2048]},
            "t_w": {"path": "tensors/t_w.npy", "dtype": "float32", "shape": [2048, 2048]},
            "t_dy": {"path": "tensors/t_dy.npy", "dtype": "float32", "shape": [64, 2048]},
            "t_q": {"path": "tensors/t_q.npy", "dtype": "float32", "shape": [1, 16, 64, 128]},
        },
        "cases": [
            {
                "id": "s0000.model.layers.0.self_attn.q_proj.call000",
                "metadata": {"step": 0, "rank": 0, "family": "linear", "module": "model.layers.0.self_attn.q_proj"},
                "tensors": {"A": "t_a", "W": "t_w", "dY": "t_dy"},
            },
            {
                "id": "s0000.model.layers.1.self_attn.call000",
                "metadata": {"step": 0, "rank": 0, "family": "attention", "module": "model.layers.1.self_attn"},
                "tensors": {"Q": "t_q"},
            },
        ],
    }
    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps(manifest), encoding="utf-8")

    adapter = CtlabManifestAdapter(str(tmp_path))
    assert adapter.model_name() == "Qwen2.5-3B"
    assert adapter.precision_name() == "fp32"
    assert len(adapter.discover_units()) == 2

    summary = adapter.summarize_manifest()
    assert summary["captured_layers"] == [0, 1]
    assert summary["families"] == {"linear": 1, "attention": 1}

    adapter_l0 = CtlabManifestAdapter(str(tmp_path), layers=["layer_00"], include_attention=False)
    assert adapter_l0.discover_units() == ["s0000.model.layers.0.self_attn.q_proj.call000"]


def test_parse_ctlab_and_semantic_mapping() -> None:
    assert parse_ctlab_module_name("model.layers.3.self_attn.v_proj") == (3, "self_attn.v_proj")
    assert parse_ctlab_module_name("model.layers.0.mlp.down_proj") == (0, "mlp.down_proj")
    assert map_semantic_group("attn.wq_a")[0] == "attn_q_proj"
    assert map_semantic_group("self_attn.q_proj")[0] == "attn_q_proj"
    assert map_semantic_group("ffn.experts.down_proj")[0] == "ffn_down"
    assert map_semantic_group("mlp.down_proj")[0] == "ffn_down"
    assert map_semantic_group("ffn.experts.gate_up_proj")[0] == "ffn_gate_up"
    assert map_semantic_group("mlp.gate_proj")[0] == "ffn_gate_up"


def test_normalize_group_ends_pure_python() -> None:
    assert normalize_group_ends([130, 50, 40, 12], 300, False, {}) == [130, 180, 220, 232]
    assert normalize_group_ends([10, 20, 35, 50], 64, False, {"group_list_type": 0}) == [10, 20, 35, 50]
    assert normalize_group_ends([0, 1, 32, 97], 128, True, {}) == [0, 1, 32, 97]


def test_cross_model_comparator_end_to_end(tmp_path: Path) -> None:
    def _mock_prof(mod: str, op: str, prec: str, step: int, rms: float, kurt: float, skew: float, sqnr1: float, sqnr2: float, chan: float, zrow: float, grid: bool = False):
        return {
            "canonical_shape": [512, 2048],
            "identity": {"precision": prec, "step": step, "layer": "all", "rank": 0, "module": mod, "operand": op, "consumer_role": "forward"},
            "global": {"rms": rms, "absmax": rms * 15.0, "excess_kurtosis": kurt, "skewness": skew, "zero_row_ratio": zrow, "exp_span": [-10, 3]},
            "structure": {"chan_absmax_max_over_med": chan, "row_rms_max_over_med": 2.0, "row0_scale_ratio": 1.2},
            "bf16_metrics": {"sqnr_db": 45.0, "subnormal_rate": 0.0},
            "mxfp8_axis_neg1": {"sqnr_db": sqnr1, "crest_p50_p90_p99_max": [2.5, 3.2, 5.1, 5.6], "zero_flush_rate": 0.0001, "clipped_rate": 0.007},
            "mxfp8_axis_neg2": {"sqnr_db": sqnr2, "crest_p50_p90_p99_max": [2.4, 3.0, 4.6, 5.2], "zero_flush_rate": 0.0001, "clipped_rate": 0.008},
            "fp8_grid_init": {"enabled": grid},
            "moe": None,
            "generative_model": {"q_grid_core": [0.0, 0.5, 1.0], "global_core_quantiles": [-rms, 0.0, rms * 2.0]},
            "distribution_tags": ["heavy_tail"] if kurt > 20 else ["near_gaussian"],
        }

    db_dpsk = {
        "model_name": "DeepSeek-V4.1",
        "aggregated_profiles": {
            "bf16|step_0030|layer_all|ffn.experts.down_proj|activation|forward": _mock_prof(
                "ffn.experts.down_proj", "activation", "bf16", 30, 0.122, 10909.0, 19.6, 29.54, 30.34, 17.7, 0.0
            ),
            "bf16|step_0030|layer_all|ffn.experts.down_proj|weights|forward": _mock_prof(
                "ffn.experts.down_proj", "weights", "bf16", 30, 0.022, 0.1, 0.0, 69.2, 69.2, 2.7, 0.0, grid=True
            ),
        },
    }
    db_qwen = {
        "model_name": "Qwen2.5-3B",
        "aggregated_profiles": {
            "fp32|step_0000|layer_all|mlp.down_proj|activation|forward": _mock_prof(
                "mlp.down_proj", "activation", "fp32", 0, 0.25, 45.0, 2.1, 30.2, 30.6, 8.2, 0.0
            ),
            "fp32|step_0000|layer_all|mlp.down_proj|weights|forward": _mock_prof(
                "mlp.down_proj", "weights", "fp32", 0, 0.031, 0.3, 0.0, 30.5, 30.5, 2.1, 0.0, grid=False
            ),
        },
    }

    comp = compare_profile_dbs(db_dpsk, db_qwen)
    assert comp["summary_counts"]["aligned_pairs"] == 2
    assert len(comp["insights"]) >= 2

    out_paths = write_comparison_outputs(comp, str(tmp_path / "cmp"))
    assert Path(out_paths["json"]).is_file()
    assert Path(out_paths["markdown"]).is_file()
    html_text = Path(out_paths["html"]).read_text(encoding="utf-8")
    assert "DeepSeek-V4.1" in html_text and "Qwen2.5-3B" in html_text


def test_sample_json_config_valid() -> None:
    cfg_path = REPO_ROOT / "configs" / "sample_suite.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert len(cfg["cases"]) >= 8
    for c in cfg["cases"]:
        if "preset" in c:
            assert c["preset"] in PRESETS


def test_extract_from_lfs_pointer_resolution(tmp_path: Path) -> None:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from extract_from_lfs import resolve_part_files  # type: ignore[import-not-found]

    repo = tmp_path / "repo"
    sub = repo / "ds"
    oid = "2d8b6fc015b7bf2f829f550e34124a936a37fe03fd18bfc64c420093cc04076b"
    obj = repo / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4] / oid
    obj.parent.mkdir(parents=True)
    sub.mkdir(parents=True)

    payload = b"hello-llm-operand-toolkit"
    obj.write_bytes(payload)
    (sub / "bf16.tar.zst.part0000").write_text(
        f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(payload)}\n",
        encoding="utf-8",
    )

    resolved = resolve_part_files(str(repo), "ds", "bf16")
    assert resolved == [(str(obj), len(payload))]
