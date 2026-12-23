"""General-purpose LLM BF16/MXFP8 operand characterization, cross-model comparison, and synthetic data toolkit."""

from __future__ import annotations

import importlib
from typing import Any

from .ablation import (
    ABLATION_STRATEGIES,
    DEFAULT_ABLATION_ORDER,
    evaluate_layer_ablation,
    run_mxfp8_ablation,
    simulate_multistep_wgrad_drift,
    summarize_ablation_results,
)
from .adapters import CtlabManifestAdapter, DeepSeekV41Adapter, GenericDirAdapter, KimiK3GmmAdapter, detect_adapter
from .benchmark import (
    BENCH_CASES,
    BENCH_TIERS,
    BUILTIN_BENCH_OPS,
    grade_case_result,
    list_bench_cases,
    render_bench_markdown,
    run_precision_bench,
    summarize_operator_scorecard,
)
from .compact_outlier_plot import classify_outlier_pattern, generate_compact_outlier_figure, plan_compact_grid
from .comparator import compare_profile_dbs, write_comparison_outputs
from .plot_3d import build_interactive_3d_html, generate_3d_outlier_visuals
from .ppt_exporter import build_executive_summary_data, export_executive_presentation
from .presets import (
    BASE_DISTRIBUTIONS,
    OUTLIER_PATTERNS,
    PRESETS,
    TRIPLET_PRESETS,
    expand_outlier_pattern,
    get_preset,
    get_triplet_preset,
    list_presets,
    list_triplet_presets,
)
from .spatial_analyzer import (
    analyze_tensor_spatial_features,
    compute_cross_slice_persistence,
    detect_column_periodicity,
    run_spatial_analysis,
)
from .universal_stats import METRIC_GLOSSARY, compute_universal_stats
from .validation_plotter import generate_validation_plots, select_validation_heroes, summarize_validation_fit
from .visualizer import export_numeric_tables, generate_visualization_suite

__version__ = "3.4.0"

_LAZY_EXPORTS = {
    "OperandGenerator": (".generator", "OperandGenerator"),
    "backfill_module_coupling": (".analyzer", "backfill_module_coupling"),
    "compute_module_coupling_from_profiles": (".analyzer", "compute_module_coupling_from_profiles"),
    "gen_data": (".generator", "gen_data"),
    "gen_matmul_data": (".generator", "gen_matmul_data"),
    "inject_outliers": (".generator", "inject_outliers"),
    "parse_shape": (".generator", "parse_shape"),
    "run_batch_config": (".generator", "run_batch_config"),
    "block_hadamard_transform": (".matmul_sim", "block_hadamard_transform"),
    "classify_2d_outlier_pattern": (".matmul_sim", "classify_2d_outlier_pattern"),
    "compute_spectral_gain": (".matmul_sim", "compute_spectral_gain"),
    "eval_three_matmul_precision": (".matmul_sim", "eval_three_matmul_precision"),
    "make_hadamard_matrix": (".matmul_sim", "make_hadamard_matrix"),
    "quick_spatial_metrics": (".matmul_sim", "quick_spatial_metrics"),
    "simulate_three_matmul": (".matmul_sim", "simulate_three_matmul"),
    "FP8_SPECS": (".metrics", "FP8_SPECS"),
    "Q_GRID_CORE": (".metrics", "Q_GRID_CORE"),
    "Q_GRID_STRUCT": (".metrics", "Q_GRID_STRUCT"),
    "align_marginal_quantiles": (".metrics", "align_marginal_quantiles"),
    "classify_distribution_tags": (".metrics", "classify_distribution_tags"),
    "compute_e8m0_codes": (".metrics", "compute_e8m0_codes"),
    "eval_bf16_metrics": (".metrics", "eval_bf16_metrics"),
    "eval_mxfp8_axis_metrics": (".metrics", "eval_mxfp8_axis_metrics"),
    "expand_ascend_e8m0_scale": (".metrics", "expand_ascend_e8m0_scale"),
    "fast_quantiles": (".metrics", "fast_quantiles"),
    "normalize_device": (".metrics", "normalize_device"),
    "pack_ascend_mxfp8": (".metrics", "pack_ascend_mxfp8"),
    "safe_bias_variance_metrics": (".metrics", "safe_bias_variance_metrics"),
    "safe_rms": (".metrics", "safe_rms"),
    "safe_sqnr_metrics": (".metrics", "safe_sqnr_metrics"),
    "sample_empirical_cdf": (".metrics", "sample_empirical_cdf"),
    "wasserstein_1d": (".metrics", "wasserstein_1d"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        mod_name, attr_name = _LAZY_EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ABLATION_STRATEGIES",
    "BASE_DISTRIBUTIONS",
    "BENCH_CASES",
    "BENCH_TIERS",
    "BUILTIN_BENCH_OPS",
    "CtlabManifestAdapter",
    "DEFAULT_ABLATION_ORDER",
    "DeepSeekV41Adapter",
    "FP8_SPECS",
    "GenericDirAdapter",
    "KimiK3GmmAdapter",
    "METRIC_GLOSSARY",
    "OUTLIER_PATTERNS",
    "OperandGenerator",
    "PRESETS",
    "Q_GRID_CORE",
    "Q_GRID_STRUCT",
    "TRIPLET_PRESETS",
    "align_marginal_quantiles",
    "analyze_tensor_spatial_features",
    "backfill_module_coupling",
    "block_hadamard_transform",
    "build_executive_summary_data",
    "build_interactive_3d_html",
    "classify_2d_outlier_pattern",
    "classify_distribution_tags",
    "classify_outlier_pattern",
    "compare_profile_dbs",
    "compute_cross_slice_persistence",
    "compute_e8m0_codes",
    "compute_module_coupling_from_profiles",
    "compute_spectral_gain",
    "compute_universal_stats",
    "detect_adapter",
    "detect_column_periodicity",
    "eval_bf16_metrics",
    "eval_mxfp8_axis_metrics",
    "eval_three_matmul_precision",
    "evaluate_layer_ablation",
    "expand_ascend_e8m0_scale",
    "expand_outlier_pattern",
    "export_executive_presentation",
    "export_numeric_tables",
    "fast_quantiles",
    "gen_data",
    "gen_matmul_data",
    "generate_3d_outlier_visuals",
    "generate_compact_outlier_figure",
    "generate_validation_plots",
    "generate_visualization_suite",
    "get_preset",
    "get_triplet_preset",
    "grade_case_result",
    "inject_outliers",
    "list_bench_cases",
    "list_presets",
    "list_triplet_presets",
    "make_hadamard_matrix",
    "normalize_device",
    "pack_ascend_mxfp8",
    "parse_shape",
    "plan_compact_grid",
    "quick_spatial_metrics",
    "render_bench_markdown",
    "run_batch_config",
    "run_mxfp8_ablation",
    "run_precision_bench",
    "run_spatial_analysis",
    "safe_bias_variance_metrics",
    "safe_rms",
    "safe_sqnr_metrics",
    "sample_empirical_cdf",
    "select_validation_heroes",
    "simulate_multistep_wgrad_drift",
    "simulate_three_matmul",
    "summarize_ablation_results",
    "summarize_operator_scorecard",
    "summarize_validation_fit",
    "wasserstein_1d",
    "write_comparison_outputs",
]
