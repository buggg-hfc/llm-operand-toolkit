"""Curated preset library & distribution definitions for configurable LLM operand synthesis.

Presets span:
  - DeepSeek V4.1 measured numerical archetypes (SwiGLU positive-skew heavy tail, tiny-RMS MoE grad,
    32K-dim channel-disparate grad, attention activation)
  - Qwen2.5 Dense SFT archetypes (GQA attention activation, wide SwiGLU activation, prompt-masked SFT grad)
  - Directional structural stress patterns (fixed channel outliers, attention-sink token-0 burst, sparse/zero masks)
  - BF16 & MXFP8 hardware boundary test suites (BF16 subnormal/RNE/overflow edges, E8M0 clipping boundary,
    high block-32 crest, zero/subnormal cliff, MoE unaligned groups, MatMul catastrophic cancellation)
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List

BASE_DISTRIBUTIONS: List[str] = [
    "normal",
    "uniform",
    "laplace",
    "student_t",
    "lognormal",
    "skew_normal",
    "bimodal",
    "exponential",
    "sparse_normal",
    "constant",
]

PRESETS: Dict[str, Dict[str, Any]] = {
    # --- DeepSeek V4.1 inspired archetypes (work standalone without profiles.json) ---
    "dpsk_swiglu_act": {
        "description": "DeepSeek SwiGLU down_proj activation: strong positive skew, ultra-heavy tail, fixed outlier channels",
        "mode": "parametric",
        "dist": "skew_normal",
        "shape": [1024, 2304],
        "dtype": "bfloat16",
        "rms": 0.122,
        "skew": 8.0,
        "df": 3.0,
        "col_scale_mode": "outlier_cols",
        "col_outlier_ratio": 0.015,
        "col_outlier_mult": 16.0,
        "outlier_mode": "element",
        "outlier_ratio": 0.0005,
        "outlier_mult": 45.0,
        "outlier_sign": "pos",
    },
    "dpsk_moe_grad": {
        "description": "DeepSeek gate_up_proj activation_grad: tiny RMS (~3e-6), near-sqrt(32) wgrad Crest, zero-flush stress",
        "mode": "parametric",
        "dist": "student_t",
        "shape": [2048, 4608],
        "dtype": "bfloat16",
        "rms": 3.0e-6,
        "df": 2.4,
        "col_scale_mode": "lognormal",
        "col_scale_sigma": 0.55,
        "row_scale_mode": "outlier_rows",
        "row_outlier_ratio": 0.03,
        "row_outlier_mult": 20.0,
        "block_crest_ratio": 0.25,
        "block_crest_mult": 18.0,
        "block_crest_axis": -2,
    },
    "dpsk_wqb_grad": {
        "description": "DeepSeek attn.wq_b activation_grad: smallest magnitude (1e-6) + 25x channel dynamic range + 40% zero rows",
        "mode": "parametric",
        "dist": "student_t",
        "shape": [512, 4096],
        "dtype": "bfloat16",
        "rms": 1.0e-6,
        "df": 2.8,
        "col_scale_mode": "outlier_cols",
        "col_outlier_ratio": 0.03,
        "col_outlier_mult": 25.0,
        "zero_row_ratio": 0.40,
        "zero_row_contiguous": True,
    },
    "dpsk_attn_act": {
        "description": "DeepSeek attn.wq_a activation: moderate channel outliers (7.5x) with mild negative skew",
        "mode": "parametric",
        "dist": "skew_normal",
        "shape": [512, 5120],
        "dtype": "bfloat16",
        "rms": 0.0304,
        "skew": -2.2,
        "col_scale_mode": "outlier_cols",
        "col_outlier_ratio": 0.02,
        "col_outlier_mult": 7.5,
        "col_bias_std": 0.25,
    },
    # --- Qwen2.5 Dense SFT inspired archetypes ---
    "qwen_attn_act": {
        "description": "Qwen2.5-3B Dense self_attn input activation: smooth RMSNorm rows + fixed outlier channels",
        "mode": "parametric",
        "dist": "normal",
        "shape": [512, 2048],
        "dtype": "bfloat16",
        "rms": 0.35,
        "col_scale_mode": "outlier_cols",
        "col_outlier_ratio": 0.015,
        "col_outlier_mult": 12.0,
        "row_scale_mode": "first_row_burst",
        "row_outlier_mult": 4.0,
    },
    "qwen_mlp_swiglu": {
        "description": "Qwen2.5-3B Dense wide SwiGLU down_proj input (11008-dim): skewed heavy-tailed channels",
        "mode": "parametric",
        "dist": "skew_normal",
        "shape": [512, 11008],
        "dtype": "bfloat16",
        "rms": 0.20,
        "skew": 4.5,
        "col_scale_mode": "lognormal",
        "col_scale_sigma": 0.45,
        "outlier_mode": "col",
        "outlier_ratio": 0.005,
        "outlier_mult": 15.0,
        "outlier_sign": "pos",
    },
    "qwen_sft_grad": {
        "description": "Qwen2.5 SFT gradient with contiguous 50% prompt-mask zero rows (labels=-100)",
        "mode": "parametric",
        "dist": "laplace",
        "shape": [512, 2048],
        "dtype": "bfloat16",
        "rms": 5.0e-4,
        "zero_row_ratio": 0.50,
        "zero_row_contiguous": True,
        "row_scale_mode": "lognormal",
        "row_scale_sigma": 0.6,
    },
    # --- Generic directional & outlier test presets ---
    "channel_outlier_heavy": {
        "description": "Classic LLM systematic fixed-channel outlier stress (2% channels scaled 25x)",
        "mode": "parametric",
        "dist": "normal",
        "shape": [1024, 2048],
        "dtype": "bfloat16",
        "rms": 0.5,
        "col_scale_mode": "outlier_cols",
        "col_outlier_ratio": 0.02,
        "col_outlier_mult": 25.0,
    },
    "token_burst": {
        "description": "Attention-sink / massive token-row burst (row 0 = 30x + 2% burst rows = 15x)",
        "mode": "parametric",
        "dist": "normal",
        "shape": [1024, 2048],
        "dtype": "bfloat16",
        "rms": 0.5,
        "row_scale_mode": "first_row_burst",
        "row_outlier_ratio": 0.02,
        "row_outlier_mult": 30.0,
    },
    "sparse_bimodal": {
        "description": "Bimodal distribution with 30% element-wise sparsity + random extreme spikes",
        "mode": "parametric",
        "dist": "bimodal",
        "shape": [1024, 2048],
        "dtype": "bfloat16",
        "rms": 0.5,
        "bimodal_sep": 2.5,
        "elem_zero_ratio": 0.30,
        "outlier_mode": "element",
        "outlier_ratio": 0.001,
        "outlier_mult": 20.0,
    },
    # --- Hardware & numeric boundary stress presets (BF16 + MXFP8 + MoE + MatMul) ---
    "bf16_edge": {
        "description": "BF16 corner cases: subnormals (2^-133..2^-127), min normal (2^-126), RNE tie midpoints, high dynamic range",
        "mode": "stress",
        "stress_kind": "bf16_edge",
        "shape": [512, 1024],
        "dtype": "bfloat16",
        "stress_fraction": 0.8,
    },
    "mxfp8_e8m0_boundary": {
        "description": "MXFP8 E8M0 scale transition & ocp_floor 448*2^k clipping boundary stress",
        "mode": "stress",
        "stress_kind": "e8m0_boundary",
        "shape": [512, 2048],
        "dtype": "bfloat16",
        "pack_mxfp8": True,
        "quant_axis": -1,
    },
    "mxfp8_high_crest": {
        "description": "MXFP8 intra-block-32 single massive spike swallowing 31 tiny elements (high Crest / zero-flush)",
        "mode": "stress",
        "stress_kind": "high_crest",
        "shape": [512, 2048],
        "dtype": "bfloat16",
        "pack_mxfp8": True,
        "quant_axis": -1,
    },
    "zero_and_subnormal": {
        "description": "All-zero blocks, E8M0 minimum exponent, FP8/BF16 subnormal cliff, and saturated max blocks",
        "mode": "stress",
        "stress_kind": "zero_and_subnormal",
        "shape": [512, 2048],
        "dtype": "bfloat16",
        "pack_mxfp8": True,
        "quant_axis": -1,
    },
    "moe_unaligned_groups": {
        "description": "Adversarial MoE grouped lengths (0, 1, 31, 33, 63, 65) + capacity tail + Ascend grouped scale packing",
        "mode": "stress",
        "stress_kind": "moe_unaligned_groups",
        "shape": [512, 2304],
        "dtype": "bfloat16",
        "pack_mxfp8": True,
        "quant_axis": 0,
    },
    "cancel_pair": {
        "description": "Paired (A, B) BF16 MatMul catastrophic cancellation inside 32-element dot blocks with FP64 reference",
        "mode": "cancel_pair",
        "shape": [128, 1024, 128],
        "dtype": "bfloat16",
    },
}


def list_presets() -> List[str]:
    """Return sorted names of all built-in generation presets."""
    return sorted(PRESETS.keys())


def get_preset(name: str) -> Dict[str, Any]:
    """Return a deep copy of a named preset spec."""
    if name not in PRESETS:
        raise KeyError(f"Unknown preset '{name}'. Available presets: {list_presets()}")
    return deepcopy(PRESETS[name])
