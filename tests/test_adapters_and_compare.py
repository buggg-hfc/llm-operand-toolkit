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


def test_visualizer_tables_ccdf_and_gallery(tmp_path: Path) -> None:
    from llm_operand_toolkit.visualizer import (
        collect_moe_routing_stats,
        compute_empirical_tail_ccdf,
        generate_visualization_suite,
    )

    def _entry(step: int, layer: str | int, mod: str, op: str, rms: float, kurt: float, skew: float, sqnr1: float, sqnr2: float, moe=None):
        return {
            "canonical_shape": [512, 2304],
            "identity": {"precision": "bf16", "step": step, "layer": layer, "rank": 0, "module": mod, "operand": op, "consumer_role": "forward"},
            "global": {
                "mean": 0.0, "std": rms, "rms": rms, "min": -rms * 5.0, "max": rms * 40.0, "absmax": rms * 40.0,
                "skewness": skew, "excess_kurtosis": kurt, "exact_zero_ratio": 0.0, "zero_row_ratio": 0.05 if op == "activation_grad" else 0.0,
                "zero_col_ratio": 0.0, "outlier_6sigma_ratio": 0.002, "exp_span": [-10, 3], "exp_hist": {"-4": 0.5, "-3": 0.5},
            },
            "structure": {"chan_absmax_max_over_med": 17.7, "chan_rms_max_over_med": 4.2, "row_rms_max_over_med": 3.9, "row0_scale_ratio": 1.1},
            "mxfp8_axis_neg1": {"sqnr_db": sqnr1, "crest_p50_p90_p99_max": [2.2, 3.1, 5.2, 5.6], "intra_dr_bits_p50_p90_p99_max": [3.0, 5.0, 8.0, 12.0], "zero_flush_rate": 0.0001, "clipped_rate": 0.007, "e8m0_span": [110, 122], "e8m0_hist": {"115": 0.6, "116": 0.4}},
            "mxfp8_axis_neg2": {"sqnr_db": sqnr2, "crest_p50_p90_p99_max": [2.1, 3.0, 4.6, 5.3], "intra_dr_bits_p50_p90_p99_max": [3.0, 5.0, 7.0, 11.0], "zero_flush_rate": 0.0001, "clipped_rate": 0.008, "e8m0_span": [110, 122], "e8m0_hist": {"115": 0.5, "116": 0.5}},
            "fp8_grid_init": {"enabled": op == "weights", "moved_ratio": 0.125 if op == "weights" else 1.0},
            "moe": moe,
            "generative_model": {
                "q_grid_core": [0.0, 0.001, 0.1, 0.5, 0.9, 0.999, 1.0],
                "global_core_quantiles": [-rms * 5.0, -rms * 3.0, -rms, 0.0, rms, rms * 15.0, rms * 40.0],
            },
        }

    moe_agg = {"num_groups": 4, "mean_imbalance_max_over_mean": 2.58, "mean_capacity_tail": 12.0, "non_mult32_rate": 0.891, "non_mult64_rate": 0.906, "zero_len_rate": 0.084, "pooled_group_lengths_quantiles": [0, 31, 120, 400]}
    moe_pl = {"num_groups": 4, "group_lengths": [0, 31, 127, 410], "imbalance_max_over_mean": 2.88, "capacity_tail": 12}

    db = {
        "model_name": "DeepSeek-V4.1",
        "aggregated_profiles": {
            "bf16|step_0030|layer_all|ffn.experts.down_proj|activation|forward": _entry(30, "all", "ffn.experts.down_proj", "activation", 0.122, 10909.0, 19.6, 29.54, 30.34, moe=moe_agg),
            "bf16|step_0030|layer_all|attn.wq_b|activation_grad|forward": _entry(30, "all", "attn.wq_b", "activation_grad", 1e-6, 2058.0, -0.67, 30.43, 29.65),
            "bf16|step_0030|layer_all|ffn.experts.down_proj|weights|forward": _entry(30, "all", "ffn.experts.down_proj", "weights", 0.022, 0.1, 0.0, 69.2, 69.2),
        },
        "per_layer_profiles": {
            "bf16|step_0030|layer_00|ffn.experts.down_proj|activation|forward": _entry(30, 0, "ffn.experts.down_proj", "activation", 0.12, 9500.0, 18.0, 29.6, 30.3, moe=moe_pl),
            "bf16|step_0030|layer_01|ffn.experts.down_proj|activation|forward": _entry(30, 1, "ffn.experts.down_proj", "activation", 0.13, 11200.0, 20.1, 29.4, 30.2, moe=moe_pl),
        },
    }
    p_path = tmp_path / "profiles.json"
    p_path.write_text(json.dumps(db), encoding="utf-8")

    ccdf = compute_empirical_tail_ccdf(db["aggregated_profiles"]["bf16|step_0030|layer_all|ffn.experts.down_proj|activation|forward"])
    assert len(ccdf["t"]) == 80
    assert ccdf["pos_tail"][-1] >= 0.0

    moe_s = collect_moe_routing_stats(db, "bf16")
    assert len(moe_s["by_step"]) == 1
    assert len(moe_s["all_lengths"]) == 8

    res = generate_visualization_suite(str(p_path), str(tmp_path / "viz"), precision="bf16", step=30, tables_only=True)
    assert Path(res["notes_md"]).is_file()
    assert Path(res["glossary_md"]).is_file()
    assert Path(res["gallery_html"]).is_file()
    assert Path(res["tables"]["universal"]).is_file()
    assert Path(res["tables"]["summary"]).is_file()
    assert Path(res["tables"]["layerwise"]).is_file()
    assert Path(res["tables"]["moe"]).is_file()
    assert Path(res["tables"]["risk_ranking"]).is_file()
    assert "DeepSeek-V4.1" in Path(res["notes_md"]).read_text(encoding="utf-8")
    assert "指标名词词典" in Path(res["gallery_html"]).read_text(encoding="utf-8")


def test_universal_stats_matches_exact_gaussian() -> None:
    from llm_operand_toolkit.universal_stats import (
        METRIC_GLOSSARY,
        compute_universal_stats,
        gaussian_pareto_energy_share,
        norm_ppf,
    )

    p_grid = sorted(
        set(
            [1e-6, 1e-4, 1e-3, 0.01, 0.05]
            + [round(i * 0.01, 4) for i in range(1, 100)]
            + [0.95, 0.99, 0.999, 0.9999, 1.0 - 1e-6]
        )
    )
    q_grid = [norm_ppf(p) for p in p_grid]
    gauss_prof = {
        "global": {
            "mean": 0.0,
            "std": 1.0,
            "rms": 1.0,
            "min": q_grid[0],
            "max": q_grid[-1],
            "absmax": abs(q_grid[-1]),
            "skewness": 0.0,
            "excess_kurtosis": 0.0,
            "exact_zero_ratio": 0.0,
            "near_zero_ratio": 0.0,
            "neg_ratio": 0.5,
            "outlier_6sigma_ratio": 0.0,
            "outlier_10sigma_ratio": 0.0,
            "exp_hist": {"-1": 0.5, "0": 0.5},
        },
        "generative_model": {"q_grid_core": p_grid, "global_core_quantiles": q_grid},
    }
    u = compute_universal_stats(gauss_prof)
    assert u["ks_vs_normal"] < 0.005
    assert u["w1_vs_normal"] < 0.02
    assert abs(u["iqr"] - 1.349) < 0.02
    assert abs(u["mad"] - 0.6745) < 0.02
    assert abs(u["outlier_3sigma_pct"] - 0.27) < 0.05
    assert abs(u["tukey_iqr_outlier_pct"] - 0.70) < 0.10
    assert abs(u["top_1_pct_energy_pct"] - gaussian_pareto_energy_share(0.01) * 100.0) < 1.0
    assert len(METRIC_GLOSSARY) >= 20


def test_executive_ppt_exporter_generates_html_deck(tmp_path: Path) -> None:
    from llm_operand_toolkit.ppt_exporter import export_executive_presentation

    db = {
        "meta": {"model_name": "DeepSeek-V4.1", "detected_scale_rule_votes": {"ocp_floor": 576}},
        "aggregated_profiles": {
            "bf16|step_0030|layer_all|ffn.experts.gate_up_proj|activation_grad|dgrad": {
                "identity": {
                    "precision": "bf16",
                    "step": 30,
                    "layer": "all",
                    "module": "ffn.experts.gate_up_proj",
                    "operand": "activation_grad",
                    "consumer_role": "dgrad",
                },
                "canonical_shape": [2435, 4608],
                "global": {
                    "mean": 0.0,
                    "std": 3e-6,
                    "rms": 3e-6,
                    "absmax": 5.9e-4,
                    "skewness": -1.8,
                    "excess_kurtosis": 2196.0,
                    "exact_zero_ratio": 0.06,
                    "zero_row_ratio": 0.06,
                    "neg_ratio": 0.47,
                    "exp_hist": {"-19": 0.6, "-18": 0.4},
                },
                "structure": {"chan_rms_max_over_med": 14.9, "row_rms_max_over_med": 101.0},
                "mxfp8_axis_neg1": {"sqnr_db": 29.47, "crest_p50_p90_p99_max": [2.2, 3.8, 5.12, 5.5], "zero_flush_rate": 0.00012},
                "mxfp8_axis_neg2": {"sqnr_db": 29.04, "crest_p50_p90_p99_max": [2.5, 4.1, 5.51, 5.6], "zero_flush_rate": 0.00043},
                "generative_model": {"q_grid_core": [0.0, 0.25, 0.5, 0.75, 1.0], "global_core_quantiles": [-5e-4, -1e-6, 0.0, 1e-6, 5e-4]},
                "moe": {"mean_imbalance_max_over_mean": 2.58, "non_mult32_rate": 0.891, "non_mult64_rate": 0.906, "zero_len_rate": 0.084},
            },
            "bf16|step_0030|layer_all|ffn.experts.down_proj|activation|forward": {
                "identity": {
                    "precision": "bf16",
                    "step": 30,
                    "layer": "all",
                    "module": "ffn.experts.down_proj",
                    "operand": "activation",
                    "consumer_role": "forward",
                },
                "canonical_shape": [3464, 2304],
                "global": {
                    "mean": 0.02,
                    "std": 0.12,
                    "rms": 0.122,
                    "absmax": 8.79,
                    "skewness": 19.6,
                    "excess_kurtosis": 10909.0,
                    "exact_zero_ratio": 0.0,
                    "zero_row_ratio": 0.0,
                    "neg_ratio": 0.45,
                    "exp_hist": {"-4": 0.5, "-3": 0.5},
                },
                "structure": {"chan_rms_max_over_med": 17.7, "row_rms_max_over_med": 3.9},
                "mxfp8_axis_neg1": {"sqnr_db": 29.54, "crest_p50_p90_p99_max": [2.2, 3.8, 5.21, 5.5], "zero_flush_rate": 0.00007},
                "mxfp8_axis_neg2": {"sqnr_db": 30.34, "crest_p50_p90_p99_max": [2.0, 3.3, 4.64, 5.1], "zero_flush_rate": 0.00004},
                "generative_model": {"q_grid_core": [0.0, 0.25, 0.5, 0.75, 1.0], "global_core_quantiles": [-1.2, -0.05, 0.01, 0.06, 8.79]},
                "moe": {"mean_imbalance_max_over_mean": 2.58, "non_mult32_rate": 0.891, "non_mult64_rate": 0.906, "zero_len_rate": 0.084},
            },
            "bf16|step_0030|layer_all|ffn.experts.down_proj|weights|forward": {
                "identity": {
                    "precision": "bf16",
                    "step": 30,
                    "layer": "all",
                    "module": "ffn.experts.down_proj",
                    "operand": "weights",
                    "consumer_role": "forward",
                },
                "canonical_shape": [4, 2304, 5120],
                "global": {"mean": 0.0, "std": 0.022, "rms": 0.022, "absmax": 0.25, "skewness": 0.0, "excess_kurtosis": 0.1},
                "structure": {"chan_rms_max_over_med": 2.0, "row_rms_max_over_med": 1.3},
                "mxfp8_axis_neg1": {"sqnr_db": 69.2, "crest_p50_p90_p99_max": [2.0, 2.8, 3.4, 3.9], "zero_flush_rate": 0.0},
                "mxfp8_axis_neg2": {"sqnr_db": 69.2, "crest_p50_p90_p99_max": [2.0, 2.8, 3.4, 3.9], "zero_flush_rate": 0.0},
                "fp8_grid_init": {"enabled": True},
            },
        },
        "per_layer_profiles": {
            "bf16|step_0030|layer_09|rank_0|ffn.experts.gate_up_proj|activation_grad|dgrad": {
                "identity": {
                    "precision": "bf16",
                    "step": 30,
                    "layer": 9,
                    "rank": 0,
                    "module": "ffn.experts.gate_up_proj",
                    "operand": "activation_grad",
                    "consumer_role": "dgrad",
                },
                "global": {"zero_row_ratio": 0.416},
            }
        },
    }
    p_path = tmp_path / "profiles.json"
    p_path.write_text(json.dumps(db), encoding="utf-8")

    # Create a tiny valid 1x1 PNG inside viz_dir/figures (pure stdlib) to verify base64 embedding
    import base64

    viz_figs = tmp_path / "viz" / "figures"
    viz_figs.mkdir(parents=True)
    png_1x1 = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
    )
    (viz_figs / "00c_energy_concentration_pareto.png").write_bytes(png_1x1)

    res = export_executive_presentation(
        profiles_path=str(p_path),
        out_dir=str(tmp_path / "ppt_out"),
        viz_dir=str(tmp_path / "viz"),
        precision="bf16",
        step=30,
    )
    html_file = Path(res["html_path"])
    assert html_file.is_file()
    txt = html_file.read_text(encoding="utf-8")
    assert txt.count('class="slide') == 8
    assert "data:image/png;base64," in txt
    assert res["summary"]["top_risks"][0]["min_sqnr"] == 29.04
    assert res["summary"]["peak_zero_row_pct"] == 41.6
    assert res["summary"]["moe_non32_pct"] == 89.1


def test_spatial_periodicity_zero_runs_and_persistence(tmp_path: Path) -> None:
    from llm_operand_toolkit.spatial_analyzer import (
        _write_spatial_gallery,
        compute_cross_slice_persistence,
        detect_column_periodicity,
        jaccard_similarity,
        render_spatial_markdown,
        spearman_rank_corr,
        summarize_zero_row_runs,
    )

    # Periodic head_dim=128 signal across 1024 columns (e.g., Q-nope vs Q-rope)
    col_rms = [4.0 if (i % 128) >= 96 else 1.0 for i in range(1024)]
    per = detect_column_periodicity(col_rms)
    assert per["dominant_period"] == 128
    assert per["dominant_period_corr"] > 0.7
    assert per["head_fold_max_over_min"] >= 3.9

    # Contiguous tail zero rows
    z_flags = [False] * 70 + [True] * 30
    zr = summarize_zero_row_runs(z_flags)
    assert zr["zero_row_pct"] == 30.0
    assert zr["num_runs"] == 1
    assert zr["max_run_len"] == 30
    assert zr["location_tag"] == "tail_concentrated"

    # Cross-step / cross-layer persistence
    assert abs(jaccard_similarity([1, 2, 3], [2, 3, 4]) - 0.5) < 1e-6
    assert spearman_rank_corr([1.0, 2.0, 3.0, 4.0], [10.0, 20.0, 30.0, 40.0]) > 0.99

    recs = [
        {"precision": "bf16", "step": 1, "layer": 0, "rank": 0, "module": "attn.wq_a", "operand": "activation", "top_channel_ids": [5, 10, 20], "_col_rms_vec": [1.0, 5.0, 2.0, 8.0]},
        {"precision": "bf16", "step": 30, "layer": 0, "rank": 0, "module": "attn.wq_a", "operand": "activation", "top_channel_ids": [5, 10, 20], "_col_rms_vec": [1.1, 4.9, 2.1, 8.2]},
        {"precision": "mxfp8", "step": 30, "layer": 0, "rank": 0, "module": "attn.wq_a", "operand": "activation", "top_channel_ids": [5, 10, 25], "_col_rms_vec": [1.0, 4.8, 2.2, 7.9]},
    ]
    pers = compute_cross_slice_persistence(recs)
    p0 = pers["attn.wq_a|activation"]
    assert p0["cross_step_jaccard"] == 1.0
    assert p0["cross_prec_jaccard"] == 0.5
    md = render_spatial_markdown("DeepSeek-V4.1", [], pers)
    assert "跨步 Step" in md

    g_html = _write_spatial_gallery(
        "DeepSeek-V4.1",
        str(tmp_path),
        {
            "S5": str(tmp_path / "figures" / "S5_architecture_fingerprints_rope_swiglu_residual.png"),
            "S6": str(tmp_path / "figures" / "S6_forward_vs_backward_mirror_and_token0.png"),
        },
    )
    g_txt = Path(g_html).read_text(encoding="utf-8")
    assert "S5_architecture_fingerprints_rope_swiglu_residual.png" in g_txt
    assert "S6_forward_vs_backward_mirror_and_token0.png" in g_txt


def test_plot_3d_interactive_html_and_hero_selection(tmp_path: Path) -> None:
    from llm_operand_toolkit.plot_3d import _select_hero_four, build_interactive_3d_html, smooth_grid_2d

    sample_grid = [[0.1, 0.2, 1.5], [0.1, 0.2, 1.4]]
    items = [
        {"module": "attn.wq_a", "operand": "activation", "label": "wq_a | act", "title": "前向激活 wq_a", "slug": "wq_a_act", "shape": (481, 5120), "absmax": 0.59, "rms": 0.03, "med_abs": 0.02, "bar_grid": sample_grid},
        {"module": "attn.wq_a", "operand": "activation_grad", "label": "wq_a | grad", "title": "反向梯度 wq_a", "slug": "wq_a_grad", "shape": (481, 1280), "absmax": 1e-3, "rms": 5e-5, "med_abs": 2e-5, "bar_grid": sample_grid},
        {"module": "ffn.experts.down_proj", "operand": "activation", "label": "moe.down | act", "title": "MoE 下投影激活", "slug": "moe_down_act", "shape": (2435, 2304), "absmax": 8.79, "rms": 0.12, "med_abs": 0.05, "bar_grid": sample_grid},
        {"module": "attn.wq_a", "operand": "weights", "label": "wq_a | wt", "title": "模型权重 wq_a", "slug": "wq_a_wt", "shape": (5120, 1280), "absmax": 0.12, "rms": 0.02, "med_abs": 0.01, "bar_grid": sample_grid},
    ]
    hero = _select_hero_four(items)
    assert len(hero) == 4
    out_html = build_interactive_3d_html("DeepSeek-V4.1", hero, str(tmp_path / "3d.html"))
    txt = Path(out_html).read_text(encoding="utf-8")
    assert "3D 离群值立体直方图" in txt
    assert "开启高斯平滑" in txt
    assert "wq_a_act" in txt
    assert "5120" in txt

    # Verify smooth_grid_2d preserves constants and softens sharp spikes
    const_g = [[2.5, 2.5, 2.5], [2.5, 2.5, 2.5], [2.5, 2.5, 2.5]]
    sm_c = smooth_grid_2d(const_g, upsample=2, sigma=1.2)
    assert len(sm_c) == 5 and len(sm_c[0]) == 5
    assert all(abs(v - 2.5) < 1e-9 for row in sm_c for v in row)

    spiky_g = [[0.0] * 5 for _ in range(5)]
    spiky_g[2][2] = 10.0
    sm_s = smooth_grid_2d(spiky_g, upsample=2, sigma=1.2)
    assert sm_s[4][4] < 10.0 and sm_s[4][4] > sm_s[0][0] > 0.0


def test_kimi_k3_gmm_adapter_discovery_and_block_reader(tmp_path: Path) -> None:
    from llm_operand_toolkit.adapters import KimiK3GmmAdapter, _extract_kimi_block_bytes, detect_adapter

    root = tmp_path / "kimi_k3_extracted"
    for name, step, lyr, mx in [
        ("step_0001_layer_46", 1, 46, True),
        ("step_0185_layer_01", 185, 1, True),
        ("step_0185_layer_92", 185, 92, False),
    ]:
        sdir = root / name
        sdir.mkdir(parents=True)
        (sdir / "bytes.bin").write_bytes(b"\x01\x02\x03\x04\x05\x06\x07\x08")
        idx = {
            "blocks": [[0, 4, "h0"], [4, 4, "h1"]],
            "identity": {"arm": "T2", "rank": 0, "run": "t2-formal-03", "step": step},
            "events": [{"id": 0, "phase": "fwd", "pass_id": 0, "layer": lyr, "proj": "down_proj", "mx": mx}],
        }
        (sdir / "index.json").write_text(json.dumps(idx), encoding="utf-8")

    # Auto-detect parent directory
    adp = detect_adapter(str(root))
    assert isinstance(adp, KimiK3GmmAdapter)
    assert adp.format_name == "kimi_gmm"
    assert adp.model_name() == "Kimi-K3"
    assert len(adp.discover_units()) == 3

    # Step & layer filtering
    adp_f = detect_adapter(str(root), steps=["step_0185"], layers=["layer_92"])
    units_f = adp_f.discover_units()
    assert len(units_f) == 1 and units_f[0].endswith("step_0185_layer_92")

    # Single sample directory auto-detection + block concatenation reader
    adp_single = detect_adapter(str(root / "step_0185_layer_01"))
    assert isinstance(adp_single, KimiK3GmmAdapter)
    assert len(adp_single.discover_units()) == 1

    raw = _extract_kimi_block_bytes(
        str(root / "step_0185_layer_01" / "bytes.bin"),
        [[0, 4, "h0"], [4, 4, "h1"]],
        [1, 0],
        6,
    )
    assert bytes(raw) == b"\x05\x06\x07\x08\x01\x02"

    # Regression: analyzer passes precisions=None, steps=None, ranks=None by default,
    # so kimi_gmm must discover ALL steps (including step_0185), while dsv41 keeps its defaults.
    adp_default = detect_adapter(str(root), precisions=None, steps=None, ranks=None)
    assert len(adp_default.discover_units()) == 3

    dsv_root = tmp_path / "dsv41_fake"
    (dsv_root / "bf16" / "entry_snapshot").mkdir(parents=True)
    (dsv_root / "bf16" / "module_dump").mkdir(parents=True)
    adp_dsv = detect_adapter(str(dsv_root), precisions=None, steps=None, ranks=None)
    assert adp_dsv.precisions == ["bf16", "mxfp8"]
    assert adp_dsv.steps == ["step_0001", "step_0015", "step_0030"]
    assert adp_dsv.ranks == ["rank_0"]


def test_visualizer_multimodel_archetype_selection() -> None:
    from llm_operand_toolkit.visualizer import _pick_diverse_archetypes, _select_plot_rows

    def _row(mod: str, op: str, kurt: float, chan: float, sqnr: float):
        return {
            "module": mod,
            "operand": op,
            "label": f"{mod} | {op}",
            "excess_kurtosis": kurt,
            "chan_absmax_max_over_med": chan,
            "mxfp8_min_sqnr_db": sqnr,
            "_prof": {"global": {"exp_hist": {"-2": 1.0}}, "mxfp8_axis_neg1": {"e8m0_hist": {"120": 1.0}}},
        }

    # Qwen-like 30 rows (>24): should cap cleanly at 24 keeping core A/W/dY + worst extras
    qwen_rows = (
        [_row(f"mod_{i}", "activation", 10.0 + i, 5.0 + i, 29.5) for i in range(7)]
        + [_row(f"mod_{i}", "activation_grad", 50.0 + i, 8.0, 29.0) for i in range(7)]
        + [_row(f"mod_{i}", "weights", 0.5, 2.0, 30.5) for i in range(7)]
        + [_row(f"mod_{i}", "output_activation", 4.0, 3.0, 26.5 + i) for i in range(9)]
    )
    sel_q = _select_plot_rows(qwen_rows, max_rows=24)
    assert len(sel_q) == 24
    # DeepSeek-only preferred list must still fall back to 5 diverse Qwen rows
    picked_q = _pick_diverse_archetypes(sel_q, [("attn.wq_a", "activation", "#2563eb", "wq_a")], n=5, require_field="exp_hist")
    assert len(picked_q) == 5

    # Kimi-K3-like 6 rows (single module): keep all 6 and pick 4 diverse archetypes without empty slots
    kimi_rows = [
        _row("ffn.experts.down_proj", "activation", 11.4, 1.5, 29.45),
        _row("ffn.experts.down_proj", "activation_grad", 81.6, 2.4, 29.52),
        _row("ffn.experts.down_proj", "weights", 0.0, 1.6, 30.67),
        _row("ffn.experts.down_proj", "output_activation", 0.0, 1.4, 30.77),
        _row("ffn.experts.down_proj", "input_grad", 82.0, 2.2, 29.53),
        _row("ffn.experts.down_proj", "weight_grad", 1.1, 2.7, 30.34),
    ]
    assert len(_select_plot_rows(kimi_rows, max_rows=24)) == 6
    picked_k = _pick_diverse_archetypes(kimi_rows, [("ffn.experts.down_proj", "activation", "#2563eb", "moe.down | act")], n=4)
    assert len(picked_k) == 4


def test_compact_outlier_plot_classifier_and_grid_layouts() -> None:
    from llm_operand_toolkit.compact_outlier_plot import (
        OUTLIER_TYPES,
        classify_outlier_pattern,
        format_compact_metrics_line,
        plan_compact_grid,
    )

    assert set(OUTLIER_TYPES.keys()) == {"col", "row", "both", "scatter", "uniform"}

    # Verify exact real-model archetypes across all 5 unified classes
    assert classify_outlier_pattern(7.9, 1.1, 0.99, 70.9, 97.5, 2.5) == "col"        # DeepSeek wq_a act
    assert classify_outlier_pattern(4.9, 1.1, 0.98, 1.8, 36.4, 1.6) == "col"         # DeepSeek wq_b wt (RoPE periodic)
    assert classify_outlier_pattern(3.3, 184.5, 11.99, 69.3, 3.6, 97.9) == "row"     # DeepSeek wq_a grad
    assert classify_outlier_pattern(2.4, 184.5, 12.77, 47.3, 1.8, 86.1) == "row"     # Kimi-K3 down_proj grad
    assert classify_outlier_pattern(22.7, 50.0, 6.82, 1700.8, 25.7, 61.9) == "both"  # DeepSeek wq_b grad
    assert classify_outlier_pattern(1.5, 1.2, 0.95, 11.4, 4.2, 2.0) == "scatter"     # Kimi-K3 down_proj act
    assert classify_outlier_pattern(12.8, 3.4, 1.09, 1605.2, 13.4, 11.1) == "scatter"  # DeepSeek down_proj act
    assert classify_outlier_pattern(1.6, 1.0, 1.02, 0.0, 1.3, 1.5) == "uniform"      # Kimi-K3 weights

    # Verify grid plans for DeepSeek (3x4), Qwen (4x7 and 3x7), and Kimi-K3 (2x3)
    dpsk_keys = [(m, op) for m in ("attn.wq_a", "attn.wq_b", "ffn.experts.gate_up_proj", "ffn.experts.down_proj") for op in ("activation", "activation_grad", "weights")]
    g_dpsk, r_dpsk, c_dpsk = plan_compact_grid("dsv41", dpsk_keys)
    assert len(g_dpsk) == 3 and len(g_dpsk[0]) == 4 and len(r_dpsk) == 3 and len(c_dpsk) == 4

    qwen_mods = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
    qwen_keys = [(m, op) for m in qwen_mods for op in ("activation", "activation_grad", "weight_grad", "weights")]
    g_q4, _, _ = plan_compact_grid("ctlab_manifest", qwen_keys, include_wgrad=True)
    g_q3, _, _ = plan_compact_grid("ctlab_manifest", qwen_keys, include_wgrad=False)
    assert len(g_q4) == 4 and len(g_q4[0]) == 7
    assert len(g_q3) == 3 and len(g_q3[0]) == 7

    kimi_keys = [("ffn.experts.down_proj", op) for op in ("activation", "output_activation", "weights", "activation_grad", "input_grad", "weight_grad")]
    g_k, r_k, _ = plan_compact_grid("kimi_gmm", kimi_keys)
    assert len(g_k) == 2 and len(g_k[0]) == 3 and r_k == ["forward_and_weights", "backward_grads"]

    line = format_compact_metrics_line({"chan_ratio": 2.4, "row_ratio": 184.5, "row0_ratio": 12.8, "zero_row_pct": 26.6, "col_pct": 1.8, "row_pct": 86.1, "isolated_pct": 13.7}, "row", lang="zh")
    assert "首行12.8×" in line and "零行27%" in line


def test_ppt_section_figs_slice_extraction(tmp_path: Path) -> None:
    from llm_operand_toolkit.ppt_section_figs import (
        extract_kimi_layer_slices,
        find_down_proj_row,
        load_profile_slice,
    )

    def _p(step: int, lyr: str | int, op: str, rms: float, mx: bool = True):
        return {
            "canonical_shape": [11680, 3072],
            "identity": {"precision": "bf16", "step": step, "layer": lyr, "rank": 0, "module": "ffn.experts.down_proj", "operand": op, "consumer_role": "forward", "mx_enabled": mx},
            "global": {"rms": rms, "absmax": rms * 14.0, "excess_kurtosis": 11.4, "skewness": 0.01, "zero_row_ratio": 0.266},
            "structure": {"chan_absmax_max_over_med": 1.6, "row_rms_max_over_med": 1.2, "row0_scale_ratio": 1.0},
            "mxfp8_axis_neg1": {"sqnr_db": 29.45, "crest_p50_p90_p99_max": [2.2, 3.5, 5.19, 5.6]},
            "mxfp8_axis_neg2": {"sqnr_db": 29.31, "crest_p50_p90_p99_max": [2.2, 3.5, 5.57, 5.6]},
        }

    kimi_db = {
        "model_name": "Kimi-K3",
        "aggregated_profiles": {
            "bf16|step_0185|layer_all|ffn.experts.down_proj|activation|forward": _p(185, "all", "activation", 2.21, True),
            "bf16|step_0185|layer_all|ffn.experts.down_proj|activation_grad|dgrad": _p(185, "all", "activation_grad", 5.3e-5, True),
        },
        "per_layer_profiles": {
            "bf16|step_0001|layer_46|ffn.experts.down_proj|activation_grad|dgrad": _p(1, 46, "activation_grad", 4.3e-6, True),
            "bf16|step_0185|layer_01|ffn.experts.down_proj|activation_grad|dgrad": _p(185, 1, "activation_grad", 1.06e-4, True),
            "bf16|step_0185|layer_92|ffn.experts.down_proj|activation_grad|dgrad": _p(185, 92, "activation_grad", 5.5e-7, False),
        },
    }
    kp = tmp_path / "kimi.json"
    kp.write_text(json.dumps(kimi_db), encoding="utf-8")

    b = load_profile_slice(str(kp))
    assert b["step"] == 185 and b["precision"] == "bf16"
    assert find_down_proj_row(b["rows"], "activation")["rms"] == 2.21
    slices = extract_kimi_layer_slices(b)
    assert [(s["step"], s["layer"], s["policy"]) for s in slices] == [
        (1, 46, "MXFP8"),
        (185, 1, "MXFP8"),
        (185, 92, "BF16"),
    ]

    from llm_operand_toolkit.ppt_section_figs import extract_three_matmul_metrics

    def _bundle(name: str, mod: str, w_shape: list[int], sq_a1: float, sq_a2: float, sq_g1: float, sq_g2: float, sq_w1: float, sq_w2: float):
        def _r(op: str, sh: list[int], s1: float, s2: float, c1: float, c2: float):
            return {
                "module": mod,
                "operand": op,
                "shape": str(sh),
                "rms": 1.0,
                "mxfp8_sqnr_neg1_db": s1,
                "mxfp8_sqnr_neg2_db": s2,
                "crest_p99_neg1": c1,
                "crest_p99_neg2": c2,
            }
        return {
            "model_name": name,
            "rows": [
                _r("activation", [64, 3072], sq_a1, sq_a2, 5.2, 4.6),
                _r("activation_grad", [64, 3584], sq_g1, sq_g2, 3.3, 5.4),
                _r("weights", w_shape, sq_w1, sq_w2, 3.4, 3.5),
            ],
            "per_layer": [],
        }

    # DeepSeek/Kimi use [C_in, C_out] weights; Qwen uses [C_out, C_in] weights
    mm = extract_three_matmul_metrics(
        _bundle("DeepSeek-V4.1", "ffn.experts.down_proj", [4, 3072, 3584], 29.4, 30.3, 30.5, 29.3, 70.0, 69.8),
        _bundle("Qwen2.5-3B", "mlp.down_proj", [3584, 3072], 28.9, 30.1, 30.4, 29.2, 30.2, 30.5),
        _bundle("Kimi-K3", "ffn.experts.down_proj", [4, 3072, 3584], 29.5, 29.5, 30.5, 29.5, 30.7, 30.7),
    )
    assert len(mm) == 3
    assert mm[0]["fwd_min_sqnr"] == 29.4 and mm[0]["dgrad_min_sqnr"] == 30.5 and mm[0]["wgrad_min_sqnr"] == 29.3
    # Qwen W is [3584, 3072] -> last dim matches X's 3072 -> Fwd uses W ax=-1 (30.2), dgrad uses W ax=-2 (30.5)
    assert mm[1]["sides_sqnr"][1] == 30.2 and mm[1]["sides_sqnr"][3] == 30.5
    # DeepSeek W is [4, 3072, 3584] -> Fwd contracts along C_in (ax=-2 = 69.8), dgrad along C_out (ax=-1 = 70.0)
    assert mm[0]["sides_sqnr"][1] == 69.8 and mm[0]["sides_sqnr"][3] == 70.0


def test_v3_presets_triplets_and_outlier_patterns() -> None:
    import pytest

    import llm_operand_toolkit as lot
    from llm_operand_toolkit.presets import (
        OUTLIER_PATTERNS,
        PRESETS,
        TRIPLET_PRESETS,
        expand_outlier_pattern,
        get_preset,
        get_triplet_preset,
        list_presets,
        list_triplet_presets,
    )

    assert lot.__version__ == "3.4.0"
    assert "backfill_module_coupling" in lot.__all__
    assert "compute_module_coupling_from_profiles" in lot.__all__
    assert "run_precision_bench" in lot.__all__
    assert "BENCH_CASES" in lot.__all__
    assert set(OUTLIER_PATTERNS) == {"col", "row", "dual", "isolated", "uniform"}
    assert len(TRIPLET_PRESETS) == len(list_triplet_presets()) == 8

    # New Kimi-K3, DeepSeek spatial, and 5-type presets must exist
    for expected in (
        "kimi_down_act",
        "kimi_down_grad",
        "kimi_l92_grad",
        "kimi_down_wt",
        "dpsk_wqb_act",
        "dpsk_wqb_wt",
        "dpsk_gate_up_grad",
        "pattern_col_outlier",
        "pattern_row_outlier",
        "pattern_dual_outlier",
        "pattern_isolated_spike",
        "pattern_uniform",
    ):
        assert expected in PRESETS
        p = get_preset(expected)
        assert p.get("description")
        assert p.get("shape")

    # No name overlap between single-tensor and triplet presets
    assert set(list_presets()).isdisjoint(set(list_triplet_presets()))
    assert len(list_triplet_presets()) == 8

    for tname in list_triplet_presets():
        tp = get_triplet_preset(tname)
        assert tp["architecture"] in ("dense", "moe")
        assert tp["default_M"] > 0 and tp["default_C_in"] > 0 and tp["default_C_out"] > 0
        if tp["architecture"] == "moe":
            assert tp["default_E"] and tp["default_E"] >= 1
        for sub_key in ("X_spec", "W_spec", "dY_spec"):
            sub = tp[sub_key]
            assert isinstance(sub, dict)
            if "preset" in sub:
                assert sub["preset"] in PRESETS

    # expand_outlier_pattern expands defaults without overwriting caller overrides
    c_col = expand_outlier_pattern({"outlier_pattern": "col", "col_outlier_mult": 42.0})
    assert "outlier_pattern" not in c_col
    assert c_col["col_scale_mode"] == "outlier_cols"
    assert c_col["col_outlier_mult"] == 42.0

    c_iso = expand_outlier_pattern({"outlier_pattern": "isolated"})
    assert c_iso["isolated_spike_ratio"] > 0.0 and c_iso["isolated_spike_mult"] > 5.0

    c_row = expand_outlier_pattern({"outlier_pattern": "row"})
    assert c_row["row0_mult"] >= 5.0 and c_row["zero_row_mode"] == "scattered"

    c_dual = expand_outlier_pattern({"outlier_pattern": "dual"})
    assert c_dual["col_scale_mode"] == "outlier_cols" and c_dual["row_scale_mode"] == "outlier_rows"

    with pytest.raises(ValueError):
        expand_outlier_pattern({"outlier_pattern": "nonexistent_mode"})


def test_validation_plotter_helpers(tmp_path: Path) -> None:
    from llm_operand_toolkit.validation_plotter import (
        _infer_model_name,
        _write_validation_gallery_html,
        select_validation_heroes,
        summarize_validation_fit,
    )

    assert _infer_model_name({}, ["bf16|step_0030|layer_00|rank_0|attn.wq_a|activation|forward"]) == "DeepSeek-V4.1"
    assert _infer_model_name({"model_name": "LLM"}, ["bf16|step_0185|layer_01|ffn.experts.down_proj"], "kimi_out/profiles.json") == "Kimi-K3"
    assert _infer_model_name({"model_name": "Qwen2.5-3B"}, []) == "Qwen2.5-3B"

    def _rec(mod: str, op: str, role: str, r1: float, s1: float, g1: float, r2: float, s2: float, g2: float, pat: str):
        return {
            "module": mod,
            "operand": op,
            "role": role,
            "w1_norm": 0.01,
            "sqnr_r1": r1,
            "sqnr_s1": s1,
            "sqnr_g1": g1,
            "sqnr_r2": r2,
            "sqnr_s2": s2,
            "sqnr_g2": g2,
            "d_sqnr1": abs(r1 - s1),
            "d_sqnr2": abs(r2 - s2),
            "chan_r": 12.0 if op == "activation" else 2.0,
            "pattern_r": pat,
            "pattern_s": pat,
            "status": "PASS",
        }

    recs = [
        _rec("ffn.experts.down_proj", "activation", "forward", 29.5, 29.4, 30.7, 29.5, 29.6, 30.7, "isolated"),
        _rec("ffn.experts.down_proj", "activation", "wgrad", 29.5, 29.4, 30.7, 29.5, 29.6, 30.7, "isolated"),
        _rec("attn.wq_a", "activation", "forward", 30.3, 30.3, 30.7, 30.6, 30.6, 30.7, "col"),
        _rec("ffn.experts.down_proj", "activation_grad", "dgrad", 30.5, 30.3, 30.7, 28.6, 28.5, 30.7, "row"),
        _rec("ffn.experts.down_proj", "weights", "forward", 30.7, 30.7, 30.7, 30.7, 30.7, 30.7, "uniform"),
        _rec("attn.wq_b", "activation_grad", "dgrad_and_wgrad", 30.4, 29.8, 30.7, 29.1, 28.9, 30.7, "dual"),
    ]
    heroes = select_validation_heroes(recs, max_n=4)
    assert len(heroes) == 4
    # Deduplicated (down_proj, activation) should appear once with forward role
    pairs = [(h["module"], h["operand"]) for h in heroes]
    assert len(set(pairs)) == 4
    assert ("ffn.experts.down_proj", "activation") in pairs
    assert ("ffn.experts.down_proj", "activation_grad") in pairs
    assert ("ffn.experts.down_proj", "weights") in pairs

    mm = [{"d_fwd": 0.3, "d_dgrad": 0.4, "d_wgrad": 0.5, "status": "PASS"}]
    s = summarize_validation_fit(recs, mm)
    assert s["pass_rate_pct"] == 100.0
    assert s["pattern_match_rate_pct"] == 100.0
    assert s["mean_dsqnr_neg2_db"] < s["gauss_mean_dsqnr_neg2_db"]
    assert s["matmul_pass_count"] == 1

    html_p = _write_validation_gallery_html(
        str(tmp_path), "DemoModel", s, [("V1", "V1.png", "desc1")]
    )
    assert Path(html_p).is_file()
    assert "DemoModel" in Path(html_p).read_text(encoding="utf-8")


def test_ablation_helpers_and_reports(tmp_path: Path) -> None:
    from llm_operand_toolkit.ablation import (
        ABLATION_STRATEGIES,
        DEFAULT_ABLATION_ORDER,
        _write_ablation_gallery_html,
        parse_profile_spec,
        summarize_ablation_results,
        write_ablation_markdown,
    )

    assert len(DEFAULT_ABLATION_ORDER) == 6
    assert all(s in ABLATION_STRATEGIES for s in DEFAULT_ABLATION_ORDER)
    assert parse_profile_spec("DeepSeek-V4.1|p.json|bf16|step_0030|layer_00|") == ("DeepSeek-V4.1", "p.json", "bf16|step_0030|layer_00|")
    assert parse_profile_spec("p.json|bf16|step_0030|") == ("", "p.json", "bf16|step_0030|")

    def _mm(sq_f: float, sq_d: float, sq_w: float, bias_f: float, bias_w: float):
        return {
            "fwd": {"mxfp8_sqnr_db": sq_f, "mxfp8_scale_bias_pct": bias_f},
            "dgrad": {"mxfp8_sqnr_db": sq_d, "mxfp8_scale_bias_pct": bias_f},
            "wgrad": {"mxfp8_sqnr_db": sq_w, "mxfp8_scale_bias_pct": bias_w},
        }

    layer_recs = [
        {
            "display_label": "DPSK L00 moe.down",
            "shape": [1024, 2304, 5120],
            "is_moe": True,
            "strategies": {
                "baseline_floor_rne": _mm(29.0, 29.5, 28.0, -1.2, -1.1),
                "ceil_bwd_sr": _mm(28.5, 29.0, 27.6, -0.02, 0.01),
                "hadamard32_ceil_bwd_sr": _mm(31.2, 31.0, 30.8, 0.01, -0.01),
            },
        }
    ]
    drift_recs = [
        {
            "display_label": "DPSK L00 moe.down",
            "steps": [1, 16, 64],
            "curves": {
                "baseline_floor_rne": [
                    {"step": 1, "sqnr_db": 28.0, "rel_l2": 0.0398, "scale_bias_pct": -1.1},
                    {"step": 16, "sqnr_db": 35.0, "rel_l2": 0.0178, "scale_bias_pct": -1.1},
                    {"step": 64, "sqnr_db": 36.2, "rel_l2": 0.0155, "scale_bias_pct": -1.1},
                ],
                "ceil_bwd_sr": [
                    {"step": 1, "sqnr_db": 27.6, "rel_l2": 0.0417, "scale_bias_pct": 0.01},
                    {"step": 16, "sqnr_db": 39.5, "rel_l2": 0.0106, "scale_bias_pct": 0.01},
                    {"step": 64, "sqnr_db": 45.4, "rel_l2": 0.0054, "scale_bias_pct": 0.0},
                ],
                "hadamard32_ceil_bwd_sr": [
                    {"step": 1, "sqnr_db": 30.8, "rel_l2": 0.0288, "scale_bias_pct": -0.01},
                    {"step": 16, "sqnr_db": 42.7, "rel_l2": 0.0073, "scale_bias_pct": 0.0},
                    {"step": 64, "sqnr_db": 48.6, "rel_l2": 0.0037, "scale_bias_pct": 0.0},
                ],
            },
        }
    ]
    strats = ["baseline_floor_rne", "ceil_bwd_sr", "hadamard32_ceil_bwd_sr"]
    summ = summarize_ablation_results(layer_recs, drift_recs, strats)
    assert summ["best_fwd_sqnr"] == "hadamard32_ceil_bwd_sr"
    assert summ["best_multistep_drift"] == "hadamard32_ceil_bwd_sr"
    assert summ["best_low_bias"] == "hadamard32_ceil_bwd_sr"

    md_p = write_ablation_markdown(str(tmp_path / "ablation_report.md"), summ, layer_recs, drift_recs)
    assert "多步梯度累积漂移" in Path(md_p).read_text(encoding="utf-8")
    html_p = _write_ablation_gallery_html(str(tmp_path), summ, [("A1", "A1.png", "desc")])
    assert Path(html_p).is_file()


def test_v34_precision_bench_catalog_and_reports(tmp_path: Path) -> None:
    from llm_operand_toolkit.benchmark import (
        BENCH_CASES,
        BENCH_TIERS,
        BUILTIN_BENCH_OPS,
        grade_case_result,
        list_bench_cases,
        render_bench_markdown,
        summarize_operator_scorecard,
        write_bench_gallery_html,
    )
    from llm_operand_toolkit.presets import PRESETS, TRIPLET_PRESETS

    # 1. Catalog integrity: 5 tiers summing to 1.0, 18 unique cases, every referenced preset must exist!
    assert len(BENCH_TIERS) == 5
    assert abs(sum(t["weight"] for t in BENCH_TIERS.values()) - 1.0) < 1e-9
    assert len(BENCH_CASES) == len(list_bench_cases()) == 18
    ids = [c["id"] for c in BENCH_CASES]
    assert len(set(ids)) == 18
    assert len(BUILTIN_BENCH_OPS) >= 7

    for c in BENCH_CASES:
        assert c["tier"] in BENCH_TIERS
        assert c["kind"] in ("triplet", "triplet_moe_leak", "cancel_pair", "multistep_drift")
        kw = c["gen_kwargs"]
        if "preset" in kw:
            assert kw["preset"] in TRIPLET_PRESETS, f"Missing triplet preset {kw['preset']!r} in case {c['id']}"
        for sub_k in ("x_spec", "w_spec", "dy_spec"):
            sub = kw.get(sub_k)
            if isinstance(sub, dict) and "preset" in sub:
                assert sub["preset"] in PRESETS, f"Missing preset {sub['preset']!r} in {c['id']}.{sub_k}"

    # 2. Grading rubric: PASS, WARN, FAIL, NaN/Inf, tail-leak
    c_trip = BENCH_CASES[0]
    ok_m = {
        "has_nan_inf": False,
        "tail_leak_fail": False,
        "fwd": {"sqnr_db": 30.2, "cosine": 0.9995, "scale_bias_pct": -0.1},
        "dgrad": {"sqnr_db": 29.8, "cosine": 0.9994, "scale_bias_pct": -0.15},
        "wgrad": {"sqnr_db": 29.5, "cosine": 0.9993, "scale_bias_pct": -0.05},
    }
    assert grade_case_result(c_trip, ok_m, profile="mxfp8")["status"] == "PASS"
    assert grade_case_result(c_trip, ok_m, profile="bf16")["status"] == "FAIL"

    bias_warn = {**ok_m, "wgrad": {"sqnr_db": 29.5, "cosine": 0.9993, "scale_bias_pct": -2.1}}
    assert grade_case_result(c_trip, bias_warn, profile="mxfp8")["status"] == "WARN"

    nan_m = {**ok_m, "has_nan_inf": True}
    assert grade_case_result(c_trip, nan_m, profile="mxfp8")["status"] == "FAIL"

    leak_m = {**ok_m, "tail_leak_fail": True, "tail_leak_max": 0.5}
    assert grade_case_result(c_trip, leak_m, profile="mxfp8")["status"] == "FAIL"

    # 3. Scorecard aggregation + Markdown + HTML gallery rendering
    good_rows = [
        {"id": c["id"], "tier": c["tier"], "status": "PASS", "headline_sqnr_db": 32.0, "headline_bias_pct": 0.05, "reasons": [], "metrics": {"has_nan_inf": False, "tail_leak_fail": False}}
        for c in BENCH_CASES
    ]
    bad_rows = [
        {"id": c["id"], "tier": c["tier"], "status": "FAIL" if c["tier"] == "T5_multistep_drift" else "WARN", "headline_sqnr_db": 25.5, "headline_bias_pct": -1.8, "reasons": ["drift bias"], "metrics": {"has_nan_inf": False, "tail_leak_fail": False}}
        for c in BENCH_CASES
    ]
    sc_good = summarize_operator_scorecard("mxfp8_ceil_bwd_sr", good_rows)
    sc_bad = summarize_operator_scorecard("mxfp8_floor_rne", bad_rows)
    assert sc_good["verdict"] == "PASS" and sc_good["score_100"] == 100.0
    assert sc_bad["verdict"] == "FAIL" and sc_bad["score_100"] < 65.0

    payload = {
        "profile": "mxfp8",
        "quick": True,
        "elapsed_sec": 1.2,
        "num_cases": 18,
        "cases": [{"id": c["id"], "tier": c["tier"], "kind": c["kind"], "title": c["title"], "short": c["short"]} for c in BENCH_CASES],
        "op_order": ["mxfp8_ceil_bwd_sr", "mxfp8_floor_rne"],
        "op_labels": {"mxfp8_ceil_bwd_sr": "MXFP8 Ceil+SR", "mxfp8_floor_rne": "MXFP8 Floor+RNE"},
        "scorecards": {"mxfp8_ceil_bwd_sr": sc_good, "mxfp8_floor_rne": sc_bad},
        "results": {"mxfp8_ceil_bwd_sr": good_rows, "mxfp8_floor_rne": bad_rows},
    }
    md = render_bench_markdown(payload)
    assert "LLM-Precision-Bench 算子精度回归测评报告" in md
    assert "MXFP8 Ceil+SR" in md and "drift_dpsk_moe_wgrad_t32" in md
    html_p = write_bench_gallery_html(str(tmp_path), payload, [("B1", "B1.png", "desc")])
    assert Path(html_p).is_file() and "LLM-Precision-Bench" in Path(html_p).read_text(encoding="utf-8")



