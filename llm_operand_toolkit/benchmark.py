"""LLM-Precision-Bench: Standardized 18-case operator accuracy regression suite & scorecard.

Evaluates any MatMul / Grouped-MatMul operator (PyTorch, Triton, Ascend NPU, custom C++/CUDA, or built-in
BF16 / FP16 / Ascend MXFP8 reference simulators) across 5 empirical risk tiers distilled from real
DeepSeek-V4.1, Qwen2.5-3B, and Kimi-K3 training dumps:

  - **T1_real_models** (5 cases): Real-model triplets with measured Auto-gamma spectral alignment & FP8-grid weights
  - **T2_extreme_triggers** (3 cases): Kimi L92 fallback trigger, Kimi L01 high-crest MoE, Qwen Kurt=4857 SwiGLU tail
  - **T3_directional_outliers** (4 cases): Fixed DC columns, Row-0/row bursts, isolated 2D spikes, SwiGLU twin cols + zero rows
  - **T4_hw_boundaries** (4 cases): E8M0 power-of-2 cliff, sub-micro (5e-7) grad floor, adversarial MoE empty/unaligned tail leak, big-number cancellation
  - **T5_multistep_drift** (2 cases): T=32 paired-row bootstrap wgrad accumulation drift (catches invisible single-step systematic bias)

Plug in any operator in one line::

    from llm_operand_toolkit import run_precision_bench

    # 1) Compare built-in MXFP8 / BF16 reference operators out-of-the-box
    res = run_precision_bench(["bf16", "mxfp8_floor_rne", "mxfp8_ceil_bwd_sr"], device="cuda")

    # 2) Plug in your own 2-arg matmul(A, B) -> C or 3-MatMul (X, W, dY, group_ends=...) -> {"Y","dX","dW"}
    res = run_precision_bench({"MyKernel": my_matmul_fn, "AscendBaseline": "mxfp8_floor_rne"}, device="cuda")
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Pure-Python Catalog: 5 Risk Tiers & 18 Standardized Benchmark Cases
# ---------------------------------------------------------------------------

BENCH_TIERS: Dict[str, Dict[str, Any]] = {
    "T1_real_models": {
        "title": "T1 · 真实模型核心层（含谱对齐 γ）",
        "en_title": "T1 Real-Model Core Layers",
        "weight": 0.30,
        "description": "复现 DeepSeek-V4.1 / Qwen2.5-3B 真实前反向操作数与跨张量 X–W 子空间谱对齐增益。",
    },
    "T2_extreme_triggers": {
        "title": "T2 · 极值与回退触发层",
        "en_title": "T2 Extreme & Fallback Triggers",
        "weight": 0.20,
        "description": "覆盖 Kimi-K3 L92 BF16 回退末层、Kimi L01 高峰值比与 Qwen 超重尾 SwiGLU。",
    },
    "T3_directional_outliers": {
        "title": "T3 · 空间方向离群专项",
        "en_title": "T3 Directional Outlier Stress",
        "weight": 0.15,
        "description": "按列离群/直流偏置、行爆发/首行、零散单点、SwiGLU 孪生列与零行拆解方向性误差。",
    },
    "T4_hw_boundaries": {
        "title": "T4 · 硬件编码与边界条件",
        "en_title": "T4 Hardware & Format Boundaries",
        "weight": 0.20,
        "description": "覆盖 E8M0 跳变悬崖、5e-7 超微梯度下溢、MoE 空专家/尾部越界泄漏与大数抵消累加器。",
    },
    "T5_multistep_drift": {
        "title": "T5 · 多步累积漂移与无偏性",
        "en_title": "T5 Multi-Step Drift (T=32)",
        "weight": 0.15,
        "description": "模拟 T=32 步配对行累加 dW，暴露单步不可见的系统性截断偏差与舍入偏差墙。",
    },
}

BUILTIN_BENCH_OPS: Dict[str, Dict[str, Any]] = {
    "bf16": {
        "label": "BF16 Native",
        "desc": "Native BF16 3-MatMul (FP32 accumulation)",
        "quant_mode": "bf16",
    },
    "fp16": {
        "label": "FP16 Native",
        "desc": "Native FP16 3-MatMul (exposes 5e-7 grad underflow without loss scaling)",
        "quant_mode": "fp16",
    },
    "mxfp8_floor_rne": {
        "label": "MXFP8 Floor+RNE",
        "desc": "Ascend default MXFP8 E4M3 (ocp_floor + RNE)",
        "quant_mode": "mxfp8",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "rne",
        "hadamard_block_size": None,
    },
    "mxfp8_ceil_rne": {
        "label": "MXFP8 Ceil+RNE",
        "desc": "MXFP8 E4M3 with ceil E8M0 scale + RNE",
        "quant_mode": "mxfp8",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "rne",
        "hadamard_block_size": None,
    },
    "mxfp8_floor_bwd_sr": {
        "label": "MXFP8 Floor+SR",
        "desc": "MXFP8 E4M3 with ocp_floor + backward stochastic rounding",
        "quant_mode": "mxfp8",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": None,
    },
    "mxfp8_ceil_bwd_sr": {
        "label": "MXFP8 Ceil+SR",
        "desc": "MXFP8 E4M3 with ceil E8M0 scale + backward stochastic rounding (Recommended)",
        "quant_mode": "mxfp8",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": None,
    },
    "mxfp8_hadamard32_ceil_bwd_sr": {
        "label": "MXFP8 Had32+Ceil+SR",
        "desc": "Block-32 orthonormal Hadamard rotation + ceil + backward SR",
        "quant_mode": "mxfp8",
        "scale_rule": "ceil",
        "fp8_dtype": "float8_e4m3fn",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "sr",
        "hadamard_block_size": 32,
    },
    "mxfp8_hybrid_e5m2_bwd": {
        "label": "MXFP8 E5M2-Bwd",
        "desc": "MXFP8 E4M3 Fwd + E5M2 backward gradients (anti-pattern reference)",
        "quant_mode": "mxfp8",
        "scale_rule": "ocp_floor",
        "fp8_dtype": "float8_e4m3fn",
        "grad_fp8_dtype": "float8_e5m2",
        "rounding_mode": "rne",
        "bwd_rounding_mode": "rne",
        "hadamard_block_size": None,
    },
}

DEFAULT_COMPARE_OPS: List[str] = [
    "bf16",
    "mxfp8_floor_rne",
    "mxfp8_ceil_rne",
    "mxfp8_ceil_bwd_sr",
    "mxfp8_hadamard32_ceil_bwd_sr",
]

BENCH_CASES: List[Dict[str, Any]] = [
    # --- Tier 1: Real-Model Core Layers (5 cases) ---
    {
        "id": "dpsk_wq_a_spectral",
        "tier": "T1_real_models",
        "kind": "triplet",
        "title": "DeepSeek wq_a (列离群 + 谱对齐 1.42x)",
        "short": "DPSK wq_a",
        "seed_offset": 101,
        "gen_kwargs": {
            "preset": "dpsk_attn_wqa_triplet",
            "M": 512,
            "C_in": 1024,
            "C_out": 512,
            "target_gamma_fwd": 1.42,
            "target_gamma_dgrad": 1.20,
            "spectral_rank": 24,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 256, "C_out": 128},
        "pass_sqnr_db": 27.5,
        "warn_sqnr_db": 24.5,
        "max_bias_pct": 1.5,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "dpsk_wq_b_dc_rope",
        "tier": "T1_real_models",
        "kind": "triplet",
        "title": "DeepSeek wq_b (直流列 + RoPE 周期 + 1.60x)",
        "short": "DPSK wq_b",
        "seed_offset": 102,
        "gen_kwargs": {
            "preset": "dpsk_attn_wqb_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 1024,
            "target_gamma_fwd": 1.60,
            "target_gamma_dgrad": 1.38,
            "spectral_rank": 24,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 256},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.5,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "dpsk_moe_down_unaligned",
        "tier": "T1_real_models",
        "kind": "triplet",
        "title": "DeepSeek MoE down_proj (4 专家非对齐)",
        "short": "DPSK MoE down",
        "seed_offset": 103,
        "gen_kwargs": {
            "preset": "dpsk_moe_down_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 1024,
            "num_experts": 4,
            "moe_unaligned": True,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 256, "num_experts": 4},
        "pass_sqnr_db": 26.5,
        "warn_sqnr_db": 23.5,
        "max_bias_pct": 1.6,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "qwen_mlp_gate_spectral",
        "tier": "T1_real_models",
        "kind": "triplet",
        "title": "Qwen mlp.gate_proj (强双向谱对齐 2.12x/1.74x)",
        "short": "Qwen gate",
        "seed_offset": 104,
        "gen_kwargs": {
            "preset": "qwen_attn_q_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 1024,
            "x_spec": {"preset": "qwen_massive_gate_act"},
            "target_gamma_fwd": 2.12,
            "target_gamma_dgrad": 1.74,
            "spectral_rank": 24,
            "dtype": "float32",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 256},
        "pass_sqnr_db": 26.5,
        "warn_sqnr_db": 23.5,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 40.0,
    },
    {
        "id": "qwen_attn_k_antigrad",
        "tier": "T1_real_models",
        "kind": "triplet",
        "title": "Qwen k_proj (正反向相反谱增益 1.76x/0.79x)",
        "short": "Qwen k_proj",
        "seed_offset": 105,
        "gen_kwargs": {
            "preset": "qwen_attn_q_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "target_gamma_fwd": 1.76,
            "target_gamma_dgrad": 0.79,
            "spectral_rank": 24,
            "dtype": "float32",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 26.0,
        "warn_sqnr_db": 23.0,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 40.0,
    },
    # --- Tier 2: Extreme Tail & Fallback Triggers (3 cases) ---
    {
        "id": "kimi_l01_moe_down_iso",
        "tier": "T2_extreme_triggers",
        "kind": "triplet",
        "title": "Kimi-K3 L01 MoE (零散单点 + 高峰值比)",
        "short": "Kimi L01",
        "seed_offset": 201,
        "gen_kwargs": {
            "preset": "kimi_moe_down_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "num_experts": 4,
            "moe_unaligned": True,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128, "num_experts": 4},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.5,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "kimi_l92_fallback_trigger",
        "tier": "T2_extreme_triggers",
        "kind": "triplet",
        "title": "Kimi-K3 L92 回退末层 (5.5e-7 + 26% 零行)",
        "short": "Kimi L92",
        "seed_offset": 202,
        "gen_kwargs": {
            "preset": "kimi_l92_fallback_triplet",
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "num_experts": 4,
            "moe_unaligned": True,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128, "num_experts": 4},
        "pass_sqnr_db": 26.5,
        "warn_sqnr_db": 23.5,
        "max_bias_pct": 1.6,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "qwen_mlp_down_skew_tail",
        "tier": "T2_extreme_triggers",
        "kind": "triplet",
        "title": "Qwen mlp.down (超重右偏尾 Kurt=4857)",
        "short": "Qwen down",
        "seed_offset": 203,
        "gen_kwargs": {
            "preset": "qwen_mlp_down_triplet",
            "M": 512,
            "C_in": 1024,
            "C_out": 512,
            "target_gamma_fwd": 1.26,
            "dtype": "float32",
        },
        "quick_shape": {"M": 128, "C_in": 256, "C_out": 128},
        "pass_sqnr_db": 26.0,
        "warn_sqnr_db": 23.0,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 40.0,
    },
    # --- Tier 3: Directional Outlier Stress (4 cases) ---
    {
        "id": "dir_col_outlier_dc",
        "tier": "T3_directional_outliers",
        "kind": "triplet",
        "title": "定向压测 · 固定列离群 + 同号直流偏置",
        "short": "Dir Col+DC",
        "seed_offset": 301,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {
                "mode": "parametric",
                "dist": "normal",
                "rms": 0.8,
                "col_scale_mode": "outlier_cols",
                "col_outlier_ratio": 0.025,
                "col_outlier_mult": 18.0,
                "col_dc_ratio": 0.025,
                "col_dc_strength": 0.94,
            },
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.025},
            "dy_spec": {"mode": "parametric", "dist": "normal", "rms": 1.0e-4},
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "dir_row_burst_sink",
        "tier": "T3_directional_outliers",
        "kind": "triplet",
        "title": "定向压测 · Token-0 首行 + 2% 爆发行",
        "short": "Dir RowBurst",
        "seed_offset": 302,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {"mode": "parametric", "dist": "normal", "rms": 0.35},
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.025},
            "dy_spec": {
                "mode": "parametric",
                "dist": "student_t",
                "df": 3.0,
                "rms": 5.0e-5,
                "row_scale_mode": "outlier_rows",
                "row_outlier_ratio": 0.02,
                "row_outlier_mult": 20.0,
                "row0_mult": 18.0,
            },
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 26.5,
        "warn_sqnr_db": 23.5,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "dir_isolated_extreme_spike",
        "tier": "T3_directional_outliers",
        "kind": "triplet",
        "title": "定向压测 · 零散 2D 极端单点尖峰",
        "short": "Dir Isolated",
        "seed_offset": 303,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {
                "mode": "parametric",
                "dist": "normal",
                "rms": 1.0,
                "isolated_spike_ratio": 0.0015,
                "isolated_spike_mult": 18.0,
            },
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.025},
            "dy_spec": {
                "mode": "parametric",
                "dist": "normal",
                "rms": 1.0e-4,
                "isolated_spike_ratio": 0.0015,
                "isolated_spike_mult": 15.0,
            },
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 26.5,
        "warn_sqnr_db": 23.5,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "dir_swiglu_twin_zero_rows",
        "tier": "T3_directional_outliers",
        "kind": "triplet",
        "title": "定向压测 · SwiGLU 孪生列 + 零行对齐",
        "short": "Dir Twin+Zero",
        "seed_offset": 304,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {
                "mode": "parametric",
                "dist": "normal",
                "rms": 0.30,
                "col_scale_mode": "outlier_cols",
                "col_outlier_ratio": 0.02,
                "col_outlier_mult": 10.0,
                "twin_col_corr": 0.85,
                "zero_row_ratio": 0.08,
                "zero_row_mode": "scattered",
            },
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.025},
            "dy_spec": {
                "mode": "parametric",
                "dist": "student_t",
                "df": 3.0,
                "rms": 4.0e-5,
                "twin_col_corr": 0.85,
                "zero_row_ratio": 0.08,
                "zero_row_mode": "scattered",
            },
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.8,
        "bf16_pass_sqnr_db": 42.0,
    },
    # --- Tier 4: Hardware & Format Boundaries (4 cases) ---
    {
        "id": "edge_e8m0_power2_cliff",
        "tier": "T4_hw_boundaries",
        "kind": "triplet",
        "title": "硬件边界 · E8M0 2^k 跳变与 448 截断悬崖",
        "short": "Edge E8M0",
        "seed_offset": 401,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {"preset": "mxfp8_e8m0_boundary", "stress_fraction": 0.9},
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.025},
            "dy_spec": {"preset": "mxfp8_e8m0_boundary", "stress_fraction": 0.9},
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 27.5,
        "warn_sqnr_db": 24.5,
        "max_bias_pct": 1.6,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "edge_submicro_grad_floor",
        "tier": "T4_hw_boundaries",
        "kind": "triplet",
        "title": "硬件边界 · 8e-8 超微梯度与 20% 全零行下溢（暴露 FP16 无缩放下溢）",
        "short": "Edge 8e-8",
        "seed_offset": 402,
        "gen_kwargs": {
            "M": 512,
            "C_in": 512,
            "C_out": 512,
            "dtype": "bfloat16",
            "x_spec": {"mode": "parametric", "dist": "normal", "rms": 1.0, "zero_row_ratio": 0.10, "zero_row_mode": "tail"},
            "w_spec": {"mode": "parametric", "dist": "normal", "rms": 0.02},
            "dy_spec": {
                "mode": "parametric",
                "dist": "student_t",
                "df": 3.0,
                "rms": 8.0e-8,
                "row0_mult": 15.0,
                "zero_row_ratio": 0.20,
                "zero_row_mode": "scattered",
                "elem_zero_ratio": 0.10,
            },
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.6,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "edge_moe_unaligned_empty",
        "tier": "T4_hw_boundaries",
        "kind": "triplet_moe_leak",
        "title": "硬件边界 · MoE 空专家(0)/1/33/65 令牌 + 尾部防泄漏",
        "short": "Edge MoE Leak",
        "seed_offset": 403,
        "gen_kwargs": {
            "M": 256,
            "C_in": 512,
            "C_out": 512,
            "num_experts": 4,
            "group_ends": [0, 1, 34, 211],
            "dtype": "bfloat16",
            "x_spec": {"preset": "kimi_down_act"},
            "w_spec": {"preset": "kimi_down_wt"},
            "dy_spec": {"preset": "kimi_down_grad"},
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128, "num_experts": 4, "group_ends": [0, 1, 34, 99]},
        "pass_sqnr_db": 27.0,
        "warn_sqnr_db": 24.0,
        "max_bias_pct": 1.6,
        "bf16_pass_sqnr_db": 42.0,
    },
    {
        "id": "edge_catastrophic_cancel",
        "tier": "T4_hw_boundaries",
        "kind": "cancel_pair",
        "title": "硬件边界 · 块内大数抵消（检验累加器精度）",
        "short": "Edge Cancel",
        "seed_offset": 404,
        "gen_kwargs": {
            "M": 128,
            "K": 512,
            "N": 128,
            "big_scale": 4.0,
            "residual_scale": 0.5,
            "dtype": "float32",
        },
        "quick_shape": {"M": 64, "K": 256, "N": 64},
        "pass_sqnr_db": 16.0,
        "warn_sqnr_db": 13.5,
        "max_bias_pct": 2.0,
        "bf16_pass_sqnr_db": 34.0,
    },
    # --- Tier 5: Multi-Step Gradient Accumulation Drift (2 cases) ---
    {
        "id": "drift_dpsk_moe_wgrad_t32",
        "tier": "T5_multistep_drift",
        "kind": "multistep_drift",
        "title": "多步漂移 · DeepSeek MoE wgrad T=32 步累加",
        "short": "Drift DPSK T32",
        "seed_offset": 501,
        "drift_steps": 32,
        "quick_drift_steps": 12,
        "gen_kwargs": {
            "preset": "dpsk_moe_down_triplet",
            "M": 512,
            "C_in": 384,
            "C_out": 384,
            "num_experts": 4,
            "moe_unaligned": True,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128, "num_experts": 2},
        "pass_sqnr_db": 35.0,
        "warn_sqnr_db": 29.5,
        "max_bias_pct": 0.6,
        "bf16_pass_sqnr_db": 44.0,
    },
    {
        "id": "drift_kimi_l92_wgrad_t32",
        "tier": "T5_multistep_drift",
        "kind": "multistep_drift",
        "title": "多步漂移 · Kimi L92 回退层 wgrad T=32 步累加",
        "short": "Drift Kimi T32",
        "seed_offset": 502,
        "drift_steps": 32,
        "quick_drift_steps": 12,
        "gen_kwargs": {
            "preset": "kimi_l92_fallback_triplet",
            "M": 512,
            "C_in": 384,
            "C_out": 384,
            "num_experts": 4,
            "moe_unaligned": True,
            "dtype": "bfloat16",
        },
        "quick_shape": {"M": 128, "C_in": 128, "C_out": 128, "num_experts": 2},
        "pass_sqnr_db": 34.0,
        "warn_sqnr_db": 29.0,
        "max_bias_pct": 0.6,
        "bf16_pass_sqnr_db": 44.0,
    },
]

_BENCH_CASE_MAP: Dict[str, Dict[str, Any]] = {c["id"]: c for c in BENCH_CASES}


def list_bench_cases(tiers: Optional[Sequence[str]] = None) -> List[Dict[str, Any]]:
    """Return metadata records for all 18 standardized ``LLM-Precision-Bench`` cases (optionally filtered by tier)."""
    if not tiers:
        return [dict(c) for c in BENCH_CASES]
    tier_set = set(tiers)
    return [dict(c) for c in BENCH_CASES if c["tier"] in tier_set]


# ---------------------------------------------------------------------------
# Pure-Python Grading, Scoring & Diagnostic Engine
# ---------------------------------------------------------------------------


def grade_case_result(
    case_spec: Mapping[str, Any],
    metrics: Mapping[str, Any],
    profile: str = "mxfp8",
) -> Dict[str, Any]:
    """Grade one benchmark case against ``profile`` ('mxfp8' | 'bf16' | 'strict') thresholds.

    For 3-MatMul triplets under ``mxfp8``, backward (``dgrad``/``wgrad``) allows the theoretical ``-3.0 dB``
    single-step variance margin of unbiased stochastic rounding (SR), while enforcing strict zero-bias and
    ``>= 34 dB`` convergence in Tier-5 multi-step gradient accumulation (``T=32``).
    """
    reasons: List[str] = []
    if metrics.get("has_nan_inf"):
        return {
            "status": "FAIL",
            "reasons": ["输出出现 NaN 或 Inf"],
            "headline_sqnr_db": -99.0,
            "headline_bias_pct": 100.0,
            "worst_phase": "nan_inf",
        }
    if metrics.get("tail_leak_fail"):
        reasons.append(f"空专家/容量尾部非零泄漏 (max={metrics.get('tail_leak_max', 0.0):.2e})")

    kind = str(case_spec["kind"])
    if profile == "bf16":
        pass_sqnr = float(case_spec.get("bf16_pass_sqnr_db", 42.0))
        warn_sqnr = pass_sqnr - 4.0
        bwd_margin_db = 0.0
        max_bias = 0.25
        min_cos = 0.999
    elif profile == "strict":
        pass_sqnr = float(case_spec.get("pass_sqnr_db", 27.5)) + 1.0
        warn_sqnr = float(case_spec.get("warn_sqnr_db", 24.5)) + 1.0
        bwd_margin_db = 2.0
        max_bias = min(float(case_spec.get("max_bias_pct", 1.5)), 0.8)
        min_cos = 0.997
    else:
        pass_sqnr = float(case_spec.get("pass_sqnr_db", 27.0))
        warn_sqnr = float(case_spec.get("warn_sqnr_db", 24.0))
        bwd_margin_db = 3.0
        max_bias = float(case_spec.get("max_bias_pct", 1.6))
        min_cos = 0.995

    status = "PASS"
    if reasons:
        status = "FAIL"

    if kind in ("triplet", "triplet_moe_leak"):
        fwd_s = float(metrics["fwd"]["sqnr_db"])
        dg_s = float(metrics["dgrad"]["sqnr_db"])
        wg_s = float(metrics["wgrad"]["sqnr_db"])
        min_sqnr = min(fwd_s, dg_s, wg_s)
        worst_phase = "fwd" if fwd_s == min_sqnr else ("dgrad" if dg_s == min_sqnr else "wgrad")
        fwd_bias = float(metrics["fwd"]["scale_bias_pct"])
        bwd_max_bias = max(abs(float(metrics["dgrad"]["scale_bias_pct"])), abs(float(metrics["wgrad"]["scale_bias_pct"])))
        headline_bias = fwd_bias

        bwd_pass = pass_sqnr - bwd_margin_db
        bwd_warn = warn_sqnr - bwd_margin_db
        phase_checks = [
            ("fwd", fwd_s, float(metrics["fwd"]["cosine"]), pass_sqnr, warn_sqnr),
            ("dgrad", dg_s, float(metrics["dgrad"]["cosine"]), bwd_pass, bwd_warn),
            ("wgrad", wg_s, float(metrics["wgrad"]["cosine"]), bwd_pass, bwd_warn),
        ]
        for pname, psq, pcos, p_pass, p_warn in phase_checks:
            if psq < p_warn or pcos < (min_cos - 0.015):
                status = "FAIL"
                reasons.append(f"{pname} SQNR={psq:.2f} dB < {p_warn:.1f} dB (cos={pcos:.4f})")
            elif psq < p_pass or pcos < min_cos:
                if status == "PASS":
                    status = "WARN"
                reasons.append(f"{pname} SQNR={psq:.2f} dB 处于预警区间 (< {p_pass:.1f} dB)")

        # Deterministic forward scale bias catches ocp_floor systematic clipping cleanly
        if abs(fwd_bias) > max(max_bias * 2.2, 3.0):
            status = "FAIL"
            reasons.append(f"前向系统性尺度偏差过大 ({fwd_bias:+.2f}%)")
        elif abs(fwd_bias) > max_bias:
            if status == "PASS":
                status = "WARN"
            reasons.append(f"前向存在系统性尺度偏差 ({fwd_bias:+.2f}% > {max_bias:.1f}%)")
        # Guard against catastrophic backward scale collapse while tolerating single-step SR rank-1 sample variance
        if bwd_max_bias > 12.0:
            status = "FAIL"
            reasons.append(f"反向尺度严重失真 (|bias|={bwd_max_bias:.2f}%)")
    elif kind == "cancel_pair":
        min_sqnr = float(metrics["sqnr_db"])
        worst_phase = "matmul"
        headline_bias = float(metrics["scale_bias_pct"])
        min_c = float(metrics["cosine"])
        if min_sqnr < warn_sqnr or min_c < (min_cos - 0.025):
            status = "FAIL"
            reasons.append(f"matmul SQNR={min_sqnr:.2f} dB < {warn_sqnr:.1f} dB (cos={min_c:.4f})")
        elif min_sqnr < pass_sqnr or min_c < (min_cos - 0.01):
            if status == "PASS":
                status = "WARN"
            reasons.append(f"matmul SQNR={min_sqnr:.2f} dB 处于预警区间 (< {pass_sqnr:.1f} dB)")
        if abs(headline_bias) > max(max_bias * 2.5, 3.5):
            status = "FAIL"
            reasons.append(f"大数抵消尺度偏差过大 ({headline_bias:+.2f}%)")
        elif abs(headline_bias) > max_bias:
            if status == "PASS":
                status = "WARN"
            reasons.append(f"大数抵消存在尺度偏差 ({headline_bias:+.2f}%)")
    elif kind == "multistep_drift":
        steps = max(int(metrics.get("steps", 32)), 1)
        full_steps = max(int(case_spec.get("drift_steps", 32)), 1)
        # Scale T5 SQNR target by theoretical 10*log10(T / T_full) when running in --quick mode
        step_adj_db = 10.0 * math.log10(float(full_steps) / float(steps)) if steps < full_steps else 0.0
        eff_pass = pass_sqnr - step_adj_db
        eff_warn = warn_sqnr - step_adj_db
        min_sqnr = float(metrics["sqnr_t_db"])
        worst_phase = f"wgrad(T={steps})"
        headline_bias = float(metrics["scale_bias_t_pct"])
        min_c = float(metrics["cosine_t"])
        if min_sqnr < eff_warn or min_c < (min_cos - 0.015):
            status = "FAIL"
            reasons.append(f"{worst_phase} SQNR={min_sqnr:.2f} dB < {eff_warn:.1f} dB (多步累积撞上偏差墙)")
        elif min_sqnr < eff_pass or min_c < min_cos:
            if status == "PASS":
                status = "WARN"
            reasons.append(f"{worst_phase} SQNR={min_sqnr:.2f} dB 处于预警区间 (< {eff_pass:.1f} dB)")
        if abs(headline_bias) > max(max_bias * 2.5, 1.5):
            status = "FAIL"
            reasons.append(f"多步累积系统性偏差过大 ({headline_bias:+.2f}%)")
        elif abs(headline_bias) > max_bias:
            if status == "PASS":
                status = "WARN"
            reasons.append(f"多步累积存在残留偏差 ({headline_bias:+.2f}% > {max_bias:.1f}%)")
    else:
        raise ValueError(f"Unknown benchmark case kind: {kind}")

    return {
        "status": status,
        "reasons": reasons,
        "headline_sqnr_db": round(min_sqnr, 3),
        "headline_bias_pct": round(headline_bias, 4),
        "worst_phase": worst_phase,
    }


def summarize_operator_scorecard(
    op_name: str,
    case_results: Sequence[Mapping[str, Any]],
    profile: str = "mxfp8",
) -> Dict[str, Any]:
    """Aggregate per-case results into tier pass rates, weighted ``score_100``, and overall ``PASS/WARN/FAIL`` verdict."""
    by_tier: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
    for r in case_results:
        by_tier[str(r["tier"])].append(r)

    tier_summary: Dict[str, Dict[str, Any]] = {}
    weighted_num = 0.0
    weighted_den = 0.0
    for tid, tmeta in BENCH_TIERS.items():
        rows = by_tier.get(tid, [])
        if not rows:
            continue
        pts = [1.0 if r["status"] == "PASS" else (0.5 if r["status"] == "WARN" else 0.0) for r in rows]
        pass_n = sum(1 for r in rows if r["status"] == "PASS")
        warn_n = sum(1 for r in rows if r["status"] == "WARN")
        fail_n = sum(1 for r in rows if r["status"] == "FAIL")
        tier_score = 100.0 * sum(pts) / len(rows)
        valid_sqnrs = [float(r["headline_sqnr_db"]) for r in rows if float(r["headline_sqnr_db"]) > -50.0]
        mean_sqnr = sum(valid_sqnrs) / len(valid_sqnrs) if valid_sqnrs else -99.0
        mean_abs_bias = sum(abs(float(r["headline_bias_pct"])) for r in rows) / len(rows)
        tier_summary[tid] = {
            "title": tmeta["title"],
            "en_title": tmeta["en_title"],
            "num_cases": len(rows),
            "pass": pass_n,
            "warn": warn_n,
            "fail": fail_n,
            "score_100": round(tier_score, 1),
            "mean_sqnr_db": round(mean_sqnr, 2),
            "mean_abs_bias_pct": round(mean_abs_bias, 3),
        }
        w = float(tmeta["weight"])
        weighted_num += w * tier_score
        weighted_den += w

    score_100 = round(weighted_num / max(weighted_den, 1e-12), 1)
    total = len(case_results)
    pass_cnt = sum(1 for r in case_results if r["status"] == "PASS")
    warn_cnt = sum(1 for r in case_results if r["status"] == "WARN")
    fail_cnt = sum(1 for r in case_results if r["status"] == "FAIL")
    any_nan = any(bool(r.get("metrics", {}).get("has_nan_inf")) for r in case_results)
    any_leak = any(bool(r.get("metrics", {}).get("tail_leak_fail")) for r in case_results)

    if any_nan or any_leak or score_100 < 65.0 or fail_cnt > max(2, total // 5):
        verdict = "FAIL"
    elif fail_cnt == 0 and score_100 >= 85.0:
        verdict = "PASS"
    else:
        verdict = "WARN"

    valid_all = [float(r["headline_sqnr_db"]) for r in case_results if float(r["headline_sqnr_db"]) > -50.0]
    mean_sqnr_all = round(sum(valid_all) / len(valid_all), 2) if valid_all else -99.0
    mean_bias_all = round(sum(abs(float(r["headline_bias_pct"])) for r in case_results) / max(total, 1), 3)
    worst_cases = sorted(case_results, key=lambda r: (0 if r["status"] == "FAIL" else (1 if r["status"] == "WARN" else 2), float(r["headline_sqnr_db"])))[:3]

    return {
        "op_name": op_name,
        "profile": profile,
        "verdict": verdict,
        "score_100": score_100,
        "total": total,
        "pass": pass_cnt,
        "warn": warn_cnt,
        "fail": fail_cnt,
        "any_nan_inf": any_nan,
        "any_tail_leak": any_leak,
        "mean_sqnr_db": mean_sqnr_all,
        "mean_abs_bias_pct": mean_bias_all,
        "tiers": tier_summary,
        "worst_cases": [
            {
                "id": r["id"],
                "status": r["status"],
                "headline_sqnr_db": r["headline_sqnr_db"],
                "headline_bias_pct": r["headline_bias_pct"],
                "reasons": r["reasons"],
            }
            for r in worst_cases
        ],
    }


# ---------------------------------------------------------------------------
# PyTorch Operator Execution Engine (2-arg matmul / 3-MatMul / Built-in Ops)
# ---------------------------------------------------------------------------


def _callable_accepts_kw(fn: Callable[..., Any], kw: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD or p.name == kw:
            return True
    return False


def _detect_callable_kind(fn: Callable[..., Any]) -> str:
    if getattr(fn, "is_three_matmul", False):
        return "three_matmul"
    try:
        sig = inspect.signature(fn)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        names = [p.name.lower() for p in pos_params]
        if len(pos_params) >= 3 and (names[:3] == ["x", "w", "dy"] or "group_ends" in sig.parameters):
            return "three_matmul"
    except (TypeError, ValueError):
        pass
    return "matmul"


class _BenchOpRunner:
    """Unified execution wrapper for built-in ops, 2-arg ``matmul_fn(A, B)``, and 3-MatMul ``op(X, W, dY, group_ends=...)``."""

    def __init__(self, name: str, op: str | Callable[..., Any], op_kind: str = "auto") -> None:
        self.name = name
        self.raw_op = op
        if isinstance(op, str):
            if op not in BUILTIN_BENCH_OPS:
                raise KeyError(f"Unknown built-in bench op {op!r}. Available: {sorted(BUILTIN_BENCH_OPS.keys())}")
            self.kind = "builtin"
            self.builtin_cfg = dict(BUILTIN_BENCH_OPS[op])
            self.label = self.builtin_cfg["label"]
        elif callable(op):
            self.kind = _detect_callable_kind(op) if op_kind == "auto" else op_kind
            self.builtin_cfg = {}
            self.label = name
            self._has_phase_kw = _callable_accepts_kw(op, "phase")
            self._has_ge_kw = _callable_accepts_kw(op, "group_ends")
            self._has_seed_kw = _callable_accepts_kw(op, "seed")
        else:
            raise TypeError(f"Operator must be a built-in op name or callable, got {type(op).__name__}")

    def _call_2arg(self, a: Any, b: Any, phase: str, seed: int) -> Any:
        assert callable(self.raw_op)
        kw: Dict[str, Any] = {}
        if self._has_phase_kw:
            kw["phase"] = phase
        if self._has_seed_kw:
            kw["seed"] = seed
        return self.raw_op(a, b, **kw)

    def run_three_matmul(
        self,
        X: Any,
        W: Any,
        dY: Any,
        group_ends: Optional[Sequence[int]],
        seed: int,
    ) -> Dict[str, Any]:
        import torch

        from .matmul_sim import simulate_three_matmul

        if self.kind == "builtin":
            cfg = self.builtin_cfg
            return simulate_three_matmul(
                X,
                W,
                dY,
                group_ends=group_ends,
                weight_layout="in_out",
                quant_mode=str(cfg["quant_mode"]),
                fp8_dtype=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                grad_fp8_dtype=cfg.get("grad_fp8_dtype"),
                scale_rule=str(cfg.get("scale_rule", "ocp_floor")),
                rounding_mode=str(cfg.get("rounding_mode", "rne")),
                bwd_rounding_mode=cfg.get("bwd_rounding_mode"),
                hadamard_block_size=cfg.get("hadamard_block_size"),
                sr_seed=seed,
            )

        if self.kind == "three_matmul":
            assert callable(self.raw_op)
            kw: Dict[str, Any] = {}
            if self._has_ge_kw:
                kw["group_ends"] = group_ends
            if self._has_seed_kw:
                kw["seed"] = seed
            out = self.raw_op(X, W, dY, **kw)
            if not isinstance(out, Mapping) or not all(k in out for k in ("Y", "dX", "dW")):
                raise ValueError(f"3-MatMul operator {self.name!r} must return dict with keys 'Y', 'dX', 'dW'")
            return {"Y": out["Y"], "dX": out["dX"], "dW": out["dW"]}

        # 2-arg matmul(A, B) -> C wrapped seamlessly for Dense & MoE Grouped Fwd / dgrad / wgrad
        if W.ndim == 2:
            Y = self._call_2arg(X, W, "fwd", seed)
            dX = self._call_2arg(dY, W.transpose(0, 1).contiguous(), "dgrad", seed + 1)
            dW = self._call_2arg(X.transpose(0, 1).contiguous(), dY, "wgrad", seed + 2)
            return {"Y": Y, "dX": dX, "dW": dW}

        E, C_in, C_out = int(W.shape[0]), int(W.shape[1]), int(W.shape[2])
        M = int(X.shape[0])
        ends = [max(0, min(M, int(e))) for e in (group_ends or [min(M, (i + 1) * max(M // E, 1)) for i in range(E)])]
        Y = torch.zeros((M, C_out), dtype=torch.float32, device=X.device)
        dX = torch.zeros((M, C_in), dtype=torch.float32, device=X.device)
        dW = torch.zeros((E, C_in, C_out), dtype=torch.float32, device=X.device)
        start = 0
        for e, end in enumerate(ends):
            if end > start:
                xe = X[start:end]
                dye = dY[start:end]
                we = W[e]
                Y[start:end] = self._call_2arg(xe, we, "fwd", seed + e * 7).float()
                dX[start:end] = self._call_2arg(dye, we.transpose(0, 1).contiguous(), "dgrad", seed + e * 7 + 1).float()
                dW[e] = self._call_2arg(xe.transpose(0, 1).contiguous(), dye, "wgrad", seed + e * 7 + 2).float()
            start = end
        return {"Y": Y, "dX": dX, "dW": dW}

    def run_single_matmul(self, A: Any, B: Any, seed: int) -> Any:
        import torch

        from .matmul_sim import block_hadamard_transform, make_hadamard_matrix
        from .metrics import pack_ascend_mxfp8

        if self.kind == "builtin":
            cfg = self.builtin_cfg
            qm = str(cfg["quant_mode"])
            if qm == "bf16":
                return torch.matmul(A.to(torch.bfloat16).float(), B.to(torch.bfloat16).float())
            if qm == "fp16":
                return torch.matmul(A.to(torch.float16).float(), B.to(torch.float16).float())
            # MXFP8 MatMul with optional Hadamard-32 along K
            a_f, b_f = A.float(), B.float()
            hbs = cfg.get("hadamard_block_size")
            if hbs:
                q_had = make_hadamard_matrix(int(hbs), device=a_f.device, seed=seed + 101)
                a_f = block_hadamard_transform(a_f, axis=-1, q_mat=q_had)
                b_f = block_hadamard_transform(b_f, axis=-2, q_mat=q_had)
            aq = pack_ascend_mxfp8(
                a_f,
                axis=-1,
                fp8_dtype_name=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=str(cfg.get("scale_rule", "ocp_floor")),
                rounding_mode=str(cfg.get("rounding_mode", "rne")),
                sr_seed=seed,
            )["dequantized"]
            bq = pack_ascend_mxfp8(
                b_f,
                axis=-2,
                fp8_dtype_name=str(cfg.get("fp8_dtype", "float8_e4m3fn")),
                scale_rule=str(cfg.get("scale_rule", "ocp_floor")),
                rounding_mode=str(cfg.get("rounding_mode", "rne")),
                sr_seed=seed + 11,
            )["dequantized"]
            return torch.matmul(aq, bq)

        if self.kind == "matmul":
            return self._call_2arg(A, B, "fwd", seed)

        # 3-MatMul operator fallback for cancel_pair: pass dummy dY and extract Y
        dummy_dy = torch.zeros((A.shape[0], B.shape[1]), dtype=A.dtype, device=A.device)
        return self.run_three_matmul(A, B, dummy_dy, group_ends=None, seed=seed)["Y"]

    def run_wgrad_step(
        self,
        X_t: Any,
        W_dummy: Any,
        dY_t: Any,
        group_ends: Optional[Sequence[int]],
        seed: int,
    ) -> Any:
        import torch

        if self.kind == "builtin":
            return self.run_three_matmul(X_t, W_dummy, dY_t, group_ends=group_ends, seed=seed)["dW"]
        if self.kind == "three_matmul":
            return self.run_three_matmul(X_t, W_dummy, dY_t, group_ends=group_ends, seed=seed)["dW"]
        # Fast direct wgrad path for 2-arg matmul(A, B)
        if W_dummy.ndim == 2:
            return self._call_2arg(X_t.transpose(0, 1).contiguous(), dY_t, "wgrad", seed).float()
        E, C_in, C_out = int(W_dummy.shape[0]), int(W_dummy.shape[1]), int(W_dummy.shape[2])
        M = int(X_t.shape[0])
        ends = [max(0, min(M, int(e))) for e in (group_ends or [min(M, (i + 1) * max(M // E, 1)) for i in range(E)])]
        dW = torch.zeros((E, C_in, C_out), dtype=torch.float32, device=X_t.device)
        start = 0
        for e, end in enumerate(ends):
            if end > start:
                dW[e] = self._call_2arg(X_t[start:end].transpose(0, 1).contiguous(), dY_t[start:end], "wgrad", seed + e * 7).float()
            start = end
        return dW


def _eval_tensor_vs_ref(ref: Any, test: Any) -> Dict[str, Any]:
    import torch

    from .metrics import safe_bias_variance_metrics, safe_sqnr_metrics

    test_f = test.float()
    ref_f = ref.float()
    has_bad = bool((~torch.isfinite(test_f)).any().item())
    if has_bad:
        return {
            "has_nan_inf": True,
            "sqnr_db": -99.0,
            "rel_l2": 1.0,
            "cosine": 0.0,
            "scale_bias_pct": 100.0,
            "bias_energy_pct": 100.0,
        }
    sqnr_db, rel_l2, cos_sim = safe_sqnr_metrics(ref_f, test_f)
    bv = safe_bias_variance_metrics(ref_f, test_f)
    return {
        "has_nan_inf": False,
        "sqnr_db": round(sqnr_db, 3),
        "rel_l2": round(rel_l2, 6),
        "cosine": round(cos_sim, 6),
        "scale_bias_pct": bv["scale_bias_pct"],
        "bias_energy_pct": bv["bias_energy_pct"],
    }


def _build_case_inputs(case_spec: Mapping[str, Any], quick: bool, device: str, base_seed: int) -> Dict[str, Any]:
    from .generator import OperandGenerator, gen_matmul_data

    seed = base_seed + int(case_spec.get("seed_offset", 0))
    kw = dict(case_spec["gen_kwargs"])
    if quick and case_spec.get("quick_shape"):
        kw.update(case_spec["quick_shape"])
    kind = str(case_spec["kind"])

    if kind == "cancel_pair":
        gen = OperandGenerator(None)
        return gen.generate_cancellation_pair(
            M=int(kw["M"]),
            K=int(kw["K"]),
            N=int(kw["N"]),
            big_scale=float(kw.get("big_scale", 4.0)),
            residual_scale=float(kw.get("residual_scale", 0.5)),
            dtype=str(kw.get("dtype", "float32")),
            seed=seed,
            device=device,
        )

    pkg = gen_matmul_data(**kw, seed=seed, device=device)
    return pkg


def _run_case_for_op(
    case_spec: Mapping[str, Any],
    inputs: Mapping[str, Any],
    ref_bundle: Mapping[str, Any],
    runner: _BenchOpRunner,
    quick: bool,
    base_seed: int,
    profile: str,
) -> Dict[str, Any]:
    import torch

    kind = str(case_spec["kind"])
    seed = base_seed + int(case_spec.get("seed_offset", 0))

    if kind in ("triplet", "triplet_moe_leak"):
        X, W, dY = inputs["X"], inputs["W"], inputs["dY"]
        ge = inputs.get("group_ends")
        out = runner.run_three_matmul(X, W, dY, group_ends=ge, seed=seed)
        m_fwd = _eval_tensor_vs_ref(ref_bundle["Y"], out["Y"])
        m_dg = _eval_tensor_vs_ref(ref_bundle["dX"], out["dX"])
        m_wg = _eval_tensor_vs_ref(ref_bundle["dW"], out["dW"])
        has_bad = m_fwd["has_nan_inf"] or m_dg["has_nan_inf"] or m_wg["has_nan_inf"]

        tail_leak_max = 0.0
        tail_leak_fail = False
        if kind == "triplet_moe_leak" and ge:
            active_m = int(ge[-1])
            checks: List[float] = []
            if active_m < int(X.shape[0]):
                checks.append(float(out["Y"][active_m:].float().abs().max().item()))
                checks.append(float(out["dX"][active_m:].float().abs().max().item()))
            prev = 0
            for e, end in enumerate(ge):
                if end == prev and out["dW"].ndim == 3:
                    checks.append(float(out["dW"][e].float().abs().max().item()))
                prev = end
            tail_leak_max = max(checks) if checks else 0.0
            tail_leak_fail = (not math.isfinite(tail_leak_max)) or (tail_leak_max > 1e-6)

        metrics: Dict[str, Any] = {
            "has_nan_inf": has_bad,
            "tail_leak_max": tail_leak_max,
            "tail_leak_fail": tail_leak_fail,
            "fwd": m_fwd,
            "dgrad": m_dg,
            "wgrad": m_wg,
        }
    elif kind == "cancel_pair":
        out_c = runner.run_single_matmul(inputs["A"], inputs["B"], seed=seed)
        metrics = _eval_tensor_vs_ref(ref_bundle["ref_fp64"], out_c)
        metrics["tail_leak_fail"] = False
    elif kind == "multistep_drift":
        X, W, dY = inputs["X"], inputs["W"], inputs["dY"]
        ge = inputs.get("group_ends")
        steps = int(case_spec["quick_drift_steps"] if quick else case_spec["drift_steps"])
        row_perms = ref_bundle["row_perms"]
        dw_ref_1 = ref_bundle["dw_ref_1"]
        dw_ref_t = ref_bundle["dw_ref_t"]

        acc = torch.zeros_like(dw_ref_t)
        dw_1 = None
        has_bad = False
        for t in range(steps):
            idx = row_perms[t]
            xt = X.index_select(0, idx)
            dyt = dY.index_select(0, idx)
            dwt = runner.run_wgrad_step(xt, W, dyt, group_ends=ge, seed=seed + t * 97).float()
            if bool((~torch.isfinite(dwt)).any().item()):
                has_bad = True
                break
            if t == 0:
                dw_1 = dwt
            acc.add_(dwt)
        if has_bad or dw_1 is None:
            metrics = {
                "has_nan_inf": True,
                "tail_leak_fail": False,
                "steps": steps,
                "sqnr_1_db": -99.0,
                "sqnr_t_db": -99.0,
                "gain_db": 0.0,
                "cosine_t": 0.0,
                "scale_bias_t_pct": 100.0,
            }
        else:
            m1 = _eval_tensor_vs_ref(dw_ref_1, dw_1)
            mt = _eval_tensor_vs_ref(dw_ref_t, acc / float(steps))
            metrics = {
                "has_nan_inf": False,
                "tail_leak_fail": False,
                "steps": steps,
                "sqnr_1_db": m1["sqnr_db"],
                "sqnr_t_db": mt["sqnr_db"],
                "gain_db": round(mt["sqnr_db"] - m1["sqnr_db"], 3),
                "rel_l2_t": mt["rel_l2"],
                "cosine_t": mt["cosine"],
                "scale_bias_t_pct": mt["scale_bias_pct"],
                "bias_energy_t_pct": mt["bias_energy_pct"],
            }
    else:
        raise ValueError(f"Unsupported case kind: {kind}")

    grade = grade_case_result(case_spec, metrics, profile=profile)
    return {
        "id": case_spec["id"],
        "tier": case_spec["tier"],
        "kind": kind,
        "title": case_spec["title"],
        "short": case_spec["short"],
        "status": grade["status"],
        "reasons": grade["reasons"],
        "headline_sqnr_db": grade["headline_sqnr_db"],
        "headline_bias_pct": grade["headline_bias_pct"],
        "worst_phase": grade.get("worst_phase", ""),
        "metrics": metrics,
    }


def _compute_golden_ref(case_spec: Mapping[str, Any], inputs: Mapping[str, Any], quick: bool, base_seed: int) -> Dict[str, Any]:
    import torch

    from .matmul_sim import simulate_three_matmul

    kind = str(case_spec["kind"])
    if kind == "cancel_pair":
        return {"ref_fp64": inputs["ref_fp64"]}

    X, W, dY = inputs["X"], inputs["W"], inputs["dY"]
    ge = inputs.get("group_ends")
    if kind in ("triplet", "triplet_moe_leak"):
        return simulate_three_matmul(X, W, dY, group_ends=ge, weight_layout="in_out", quant_mode="fp32")

    # Multi-step paired-row bootstrap golden reference (shared identical permutations across all compared ops)
    steps = int(case_spec["quick_drift_steps"] if quick else case_spec["drift_steps"])
    seed = base_seed + int(case_spec.get("seed_offset", 0))
    M = int(X.shape[0])
    g = torch.Generator(device="cpu").manual_seed(seed + 4242)
    row_perms: List[torch.Tensor] = []
    for t in range(steps):
        if ge:
            parts: List[torch.Tensor] = []
            start = 0
            for end in ge:
                end_i = max(start, min(M, int(end)))
                if end_i > start:
                    parts.append(torch.randint(start, end_i, (end_i - start,), generator=g))
                start = end_i
            if start < M:
                parts.append(torch.arange(start, M, dtype=torch.long))
            idx = torch.cat(parts, dim=0) if parts else torch.arange(M, dtype=torch.long)
        else:
            idx = torch.randint(0, M, (M,), generator=g)
        row_perms.append(idx.to(device=X.device))

    acc_ref: Optional[torch.Tensor] = None
    dw_ref_1: Optional[torch.Tensor] = None
    for t, idx in enumerate(row_perms):
        xt = X.index_select(0, idx)
        dyt = dY.index_select(0, idx)
        dwr = simulate_three_matmul(xt, W, dyt, group_ends=ge, weight_layout="in_out", quant_mode="fp32")["dW"].float()
        if t == 0:
            dw_ref_1 = dwr
            acc_ref = dwr.clone()
        else:
            assert acc_ref is not None
            acc_ref.add_(dwr)
    assert dw_ref_1 is not None and acc_ref is not None
    return {
        "row_perms": row_perms,
        "dw_ref_1": dw_ref_1,
        "dw_ref_t": acc_ref / float(steps),
    }


def run_precision_bench(
    ops: str | Callable[..., Any] | Sequence[str | Callable[..., Any]] | Mapping[str, str | Callable[..., Any]],
    *,
    tiers: Optional[Sequence[str]] = None,
    cases: Optional[Sequence[str]] = None,
    quick: bool = False,
    profile: str = "mxfp8",
    op_kind: str = "auto",
    device: str = "cpu",
    seed: int = 42,
    out_dir: Optional[str] = None,
    dpi: int = 300,
) -> Dict[str, Any]:
    """Run ``LLM-Precision-Bench`` (18 cases across 5 tiers) on one or more operators and produce a scorecard.

    Args:
        ops: Single built-in op name (e.g. ``"mxfp8_ceil_bwd_sr"``), single callable ``matmul_fn(A, B)`` or
             ``three_matmul_fn(X, W, dY, group_ends=...)``, list of ops, or ``{display_name: op}`` mapping.
        tiers: Optional subset of tier IDs (e.g. ``["T1_real_models", "T4_hw_boundaries"]``).
        cases: Optional explicit list of case IDs.
        quick: Compact shapes & ``T=16`` drift steps for fast CI (< 3s on CPU).
        profile: Grading contract — ``"mxfp8"`` (default), ``"bf16"``, or ``"strict"``.
        op_kind: ``"auto"`` | ``"matmul"`` | ``"three_matmul"`` for custom callables.
        device: ``"cpu"``, ``"cuda"``, or ``"cuda:<idx>"``.
        seed: Master deterministic seed.
        out_dir: Optional output directory to save ``precision_bench_report.md``, JSON, ``B1``/``B2`` PNGs, and HTML gallery.
    """
    import torch

    from .metrics import normalize_device

    device = normalize_device(device)
    t0 = time.time()

    # Normalize operators dict
    runners: List[_BenchOpRunner] = []
    if isinstance(ops, Mapping):
        for k, v in ops.items():
            runners.append(_BenchOpRunner(str(k), v, op_kind=op_kind))
    elif isinstance(ops, (str,)) or callable(ops):
        name = ops if isinstance(ops, str) else getattr(ops, "__name__", "custom_op")
        runners.append(_BenchOpRunner(str(name), ops, op_kind=op_kind))
    else:
        for i, item in enumerate(ops):
            name = item if isinstance(item, str) else getattr(item, "__name__", f"op_{i}")
            runners.append(_BenchOpRunner(str(name), item, op_kind=op_kind))

    if not runners:
        raise ValueError("At least one operator must be provided to run_precision_bench()")

    selected = list_bench_cases(tiers=tiers)
    if cases:
        want = set(cases)
        unknown = want - set(_BENCH_CASE_MAP.keys())
        if unknown:
            raise KeyError(f"Unknown bench case ID(s): {sorted(unknown)}")
        selected = [c for c in selected if c["id"] in want]
    if not selected:
        raise ValueError("No benchmark cases selected after filtering.")

    per_op_results: Dict[str, List[Dict[str, Any]]] = {r.name: [] for r in runners}

    for idx, cspec in enumerate(selected, 1):
        inputs = _build_case_inputs(cspec, quick=quick, device=device, base_seed=seed)
        ref_bundle = _compute_golden_ref(cspec, inputs, quick=quick, base_seed=seed)
        for runner in runners:
            res = _run_case_for_op(
                case_spec=cspec,
                inputs=inputs,
                ref_bundle=ref_bundle,
                runner=runner,
                quick=quick,
                base_seed=seed,
                profile=profile,
            )
            per_op_results[runner.name].append(res)
        del inputs, ref_bundle
        if device.startswith("cuda") and idx % 4 == 0:
            torch.cuda.empty_cache()

    scorecards: Dict[str, Dict[str, Any]] = {
        r.name: summarize_operator_scorecard(r.name, per_op_results[r.name], profile=profile)
        for r in runners
    }
    op_labels = {r.name: r.label for r in runners}

    payload: Dict[str, Any] = {
        "schema": "llm_precision_bench_v1",
        "profile": profile,
        "quick": quick,
        "device": device,
        "seed": seed,
        "elapsed_sec": round(time.time() - t0, 2),
        "num_cases": len(selected),
        "cases": [{"id": c["id"], "tier": c["tier"], "kind": c["kind"], "title": c["title"], "short": c["short"]} for c in selected],
        "op_order": [r.name for r in runners],
        "op_labels": op_labels,
        "scorecards": scorecards,
        "results": per_op_results,
    }

    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        md_text = render_bench_markdown(payload)
        md_path = os.path.join(out_dir, "precision_bench_report.md")
        Path(md_path).write_text(md_text, encoding="utf-8")

        json_path = os.path.join(out_dir, "precision_bench_results.json")
        Path(json_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

        figs: List[Tuple[str, str, str]] = []
        f1 = _plot_b1_scorecard_heatmap(payload, os.path.join(out_dir, "B1_bench_scorecard_heatmap.png"), dpi=dpi)
        if f1:
            figs.append(
                (
                    "B1 · 18 项标准回归测试矩阵（SQNR 与 PASS/WARN/FAIL 徽章）",
                    "B1_bench_scorecard_heatmap.png",
                    "按 5 大风险分层展示每个算子在全部 18 项测试中的最薄弱环节 SQNR 与通过状态，一眼锁定退化点。",
                )
            )
        f2 = _plot_b2_tier_and_bias_summary(payload, os.path.join(out_dir, "B2_tier_comparison_and_bias.png"), dpi=dpi)
        if f2:
            figs.append(
                (
                    "B2 · 5 大风险维度得分对比与多步偏差分布",
                    "B2_tier_comparison_and_bias.png",
                    "左：各算子在 T1–T5 五个风险维度的加权得分柱状图；右：平均 SQNR vs 平均绝对尺度偏差（越往右下角越稳健）。",
                )
            )
        html_path = write_bench_gallery_html(out_dir, payload, figs)
        payload["artifacts"] = {
            "markdown": md_path,
            "json": json_path,
            "gallery_html": html_path,
            "figures": [fn for _, fn, _ in figs],
        }

    return payload


# ---------------------------------------------------------------------------
# Pure-Python Markdown, HTML Gallery & 300-DPI Matplotlib Scorecard Renderers
# ---------------------------------------------------------------------------


def render_bench_markdown(payload: Mapping[str, Any]) -> str:
    """Render an executive plain-Chinese Markdown scorecard report from ``run_precision_bench`` output."""
    op_order: List[str] = list(payload["op_order"])
    op_labels: Mapping[str, str] = payload.get("op_labels") or {k: k for k in op_order}
    scorecards: Mapping[str, Any] = payload["scorecards"]
    results: Mapping[str, List[Dict[str, Any]]] = payload["results"]
    cases: List[Dict[str, Any]] = list(payload["cases"])

    lines: List[str] = [
        "# LLM-Precision-Bench 算子精度回归测评报告",
        "",
        f"- 评审标准：`{payload.get('profile', 'mxfp8')}` | 用例数：`{payload.get('num_cases', len(cases))}`（5 大风险维度）| 运行耗时：`{payload.get('elapsed_sec', 0.0):.2f}s` | 模式：`{'quick' if payload.get('quick') else 'full'}`",
        "",
        "## 1. 算子综合榜单（Executive Leaderboard）",
        "",
        "| 算子 | 结论 | 综合得分 (/100) | PASS / WARN / FAIL | 平均最薄弱 SQNR | 平均绝对尺度偏差 | NaN/泄漏 |",
        "|---|---|---:|:---:|---:|---:|:---:|",
    ]
    ranked = sorted(op_order, key=lambda n: (-float(scorecards[n]["score_100"]), -float(scorecards[n]["mean_sqnr_db"])))
    for name in ranked:
        sc = scorecards[name]
        lbl = op_labels.get(name, name)
        hw_flag = "FAIL" if (sc["any_nan_inf"] or sc["any_tail_leak"]) else "CLEAN"
        lines.append(
            f"| **{lbl}** (`{name}`) | **{sc['verdict']}** | **{sc['score_100']:.1f}** | "
            f"{sc['pass']} / {sc['warn']} / {sc['fail']} | {sc['mean_sqnr_db']:.2f} dB | "
            f"{sc['mean_abs_bias_pct']:.3f}% | {hw_flag} |"
        )

    lines += ["", "## 2. 五大风险维度分项得分（Tier Scorecard）", ""]
    tier_ids = [tid for tid in BENCH_TIERS if any(tid in scorecards[n]["tiers"] for n in op_order)]
    header = "| 风险维度 | " + " | ".join(op_labels.get(n, n) for n in op_order) + " |"
    sep = "|---|" + "|".join("---:" for _ in op_order) + "|"
    lines.extend([header, sep])
    for tid in tier_ids:
        row_cells = [BENCH_TIERS[tid]["title"]]
        for n in op_order:
            ts = scorecards[n]["tiers"].get(tid)
            if ts:
                row_cells.append(f"{ts['score_100']:.0f} ({ts['pass']}/{ts['num_cases']}P, {ts['mean_sqnr_db']:.1f}dB)")
            else:
                row_cells.append("-")
        lines.append("| " + " | ".join(row_cells) + " |")

    lines += ["", "## 3. 18 项用例逐项明细（最薄弱环节 SQNR / 状态）", ""]
    case_hdr = "| 维度 | 用例 | " + " | ".join(op_labels.get(n, n) for n in op_order) + " |"
    case_sep = "|---|---|" + "|".join("---:" for _ in op_order) + "|"
    lines.extend([case_hdr, case_sep])
    by_op_case = {n: {r["id"]: r for r in results[n]} for n in op_order}
    for c in cases:
        cid = c["id"]
        tshort = c["tier"].split("_")[0]
        cells = [f"`{tshort}`", f"`{cid}` ({c['short']})"]
        for n in op_order:
            rec = by_op_case[n].get(cid)
            if not rec:
                cells.append("-")
            else:
                st = rec["status"]
                sq = rec["headline_sqnr_db"]
                bs = rec["headline_bias_pct"]
                sq_s = "NaN/Inf" if sq <= -50.0 else f"{sq:.1f}dB"
                cells.append(f"**{st}** {sq_s} ({bs:+.2f}%)")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## 4. 关键薄弱项自动诊断", ""]
    for name in ranked:
        sc = scorecards[name]
        lbl = op_labels.get(name, name)
        issues = [w for w in sc["worst_cases"] if w["status"] != "PASS"]
        if not issues:
            lines.append(f"- **{lbl}**：全部 {sc['total']} 项测试均通过（综合得分 **{sc['score_100']:.1f}/100**），无明显精度或偏差退化。")
        else:
            desc_parts: List[str] = []
            for w in issues:
                detail = "; ".join(w["reasons"]) if w["reasons"] else f"SQNR={w['headline_sqnr_db']:.1f}dB"
                desc_parts.append(f"`{w['id']}` [{w['status']}] ({detail})")
            lines.append(f"- **{lbl}**（{sc['verdict']} · {sc['score_100']:.1f}/100）：主要风险点 — " + "；".join(desc_parts) + "。")

    return "\n".join(lines) + "\n"


def write_bench_gallery_html(
    out_dir: str,
    payload: Mapping[str, Any],
    figures_meta: Sequence[Tuple[str, str, str]],
) -> str:
    """Write a clean offline HTML scorecard dashboard for ``LLM-Precision-Bench``."""
    op_order: List[str] = list(payload["op_order"])
    op_labels: Mapping[str, str] = payload.get("op_labels") or {k: k for k in op_order}
    scorecards: Mapping[str, Any] = payload["scorecards"]
    ranked = sorted(op_order, key=lambda n: (-float(scorecards[n]["score_100"]), -float(scorecards[n]["mean_sqnr_db"])))

    badge_colors = {"PASS": "#16a34a", "WARN": "#d97706", "FAIL": "#dc2626"}
    cards_html = []
    for n in ranked:
        sc = scorecards[n]
        col = badge_colors.get(sc["verdict"], "#64748b")
        cards_html.append(
            f'<div class="card">'
            f'<div class="op-title">{op_labels.get(n, n)} '
            f'<span class="badge" style="background:{col}">{sc["verdict"]}</span></div>'
            f'<div class="score">{sc["score_100"]:.1f}<span>/100</span></div>'
            f'<div class="meta">PASS {sc["pass"]} · WARN {sc["warn"]} · FAIL {sc["fail"]}</div>'
            f'<div class="meta">Mean SQNR: {sc["mean_sqnr_db"]:.2f} dB | |Bias|: {sc["mean_abs_bias_pct"]:.3f}%</div>'
            f"</div>"
        )

    figs_html = []
    for title, fn, desc in figures_meta:
        figs_html.append(
            f'<section class="fig-box"><h2>{title}</h2><p>{desc}</p>'
            f'<img src="{fn}" alt="{title}"></section>'
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>LLM-Precision-Bench Scorecard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; }}
  h1 {{ margin: 0 0 6px; font-size: 24px; }}
  .sub {{ color: #475569; font-size: 14px; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 24px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px; box-shadow: 0 1px 3px rgba(15,23,42,.05); }}
  .op-title {{ font-weight: 700; font-size: 15px; display: flex; justify-content: space-between; align-items: center; }}
  .badge {{ color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 999px; font-weight: 700; }}
  .score {{ font-size: 32px; font-weight: 800; margin: 8px 0 4px; color: #0f172a; }}
  .score span {{ font-size: 14px; color: #64748b; font-weight: 500; }}
  .meta {{ font-size: 12px; color: #475569; margin-top: 3px; }}
  .fig-box {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px; margin-bottom: 20px; }}
  .fig-box h2 {{ margin: 0 0 6px; font-size: 17px; }}
  .fig-box p {{ margin: 0 0 12px; font-size: 13px; color: #475569; }}
  .fig-box img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
</style>
</head>
<body>
  <h1>LLM-Precision-Bench 算子精度回归测评看板</h1>
  <div class="sub">Profile: {payload.get('profile', 'mxfp8')} | Cases: {payload.get('num_cases', 0)} across 5 Risk Tiers | Elapsed: {payload.get('elapsed_sec', 0.0):.2f}s</div>
  <div class="grid">{''.join(cards_html)}</div>
  {''.join(figs_html)}
</body>
</html>
"""
    out_path = os.path.join(out_dir, "precision_bench_gallery.html")
    Path(out_path).write_text(html, encoding="utf-8")
    return out_path


def _plot_b1_scorecard_heatmap(payload: Mapping[str, Any], out_path: str, dpi: int = 300) -> Optional[str]:
    try:
        import numpy as np
        from matplotlib.colors import ListedColormap

        from .visualizer import _setup_matplotlib

        plt, _ = _setup_matplotlib("auto")
    except Exception:
        return None

    op_order: List[str] = list(payload["op_order"])
    op_labels: Mapping[str, str] = payload.get("op_labels") or {k: k for k in op_order}
    cases: List[Dict[str, Any]] = list(payload["cases"])
    results: Mapping[str, List[Dict[str, Any]]] = payload["results"]
    scorecards: Mapping[str, Any] = payload["scorecards"]
    if not op_order or not cases:
        return None

    n_rows, n_cols = len(cases), len(op_order)
    mat = np.zeros((n_rows, n_cols), dtype=float)
    st_grid: List[List[str]] = []
    sq_grid: List[List[float]] = []

    by_op = {n: {r["id"]: r for r in results[n]} for n in op_order}
    for i, c in enumerate(cases):
        st_row: List[str] = []
        sq_row: List[float] = []
        for j, n in enumerate(op_order):
            rec = by_op[n][c["id"]]
            st = rec["status"]
            sq = float(rec["headline_sqnr_db"])
            st_row.append(st)
            sq_row.append(sq)
            mat[i, j] = 2.0 if st == "PASS" else (1.0 if st == "WARN" else 0.0)
        st_grid.append(st_row)
        sq_grid.append(sq_row)

    cmap = ListedColormap(["#fecaca", "#fde68a", "#bbf7d0"])
    fig_w = max(8.0, 2.2 * n_cols + 3.8)
    fig_h = max(6.0, 0.44 * n_rows + 2.2)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), facecolor="#ffffff")
    ax.imshow(mat, cmap=cmap, vmin=0.0, vmax=2.0, aspect="auto")

    for i in range(n_rows):
        for j in range(n_cols):
            st = st_grid[i][j]
            sq = sq_grid[i][j]
            txt_c = "#991b1b" if st == "FAIL" else ("#92400e" if st == "WARN" else "#166534")
            sq_txt = "NaN/Inf" if sq <= -50.0 else (">99 dB" if sq >= 99.5 else f"{sq:.1f} dB")
            ax.text(j, i, f"{st}\n{sq_txt}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=txt_c)

    # Tier separator lines
    for i in range(1, n_rows):
        if cases[i]["tier"] != cases[i - 1]["tier"]:
            ax.axhline(i - 0.5, color="#334155", linewidth=1.6)
    for j in range(n_cols - 1):
        ax.axvline(j + 0.5, color="#ffffff", linewidth=1.5)
    for i in range(n_rows - 1):
        if cases[i + 1]["tier"] == cases[i]["tier"]:
            ax.axhline(i + 0.5, color="#ffffff", linewidth=0.9)

    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(
        [f"{op_labels.get(n, n)}\n({scorecards[n]['score_100']:.0f}/100 | {scorecards[n]['verdict']})" for n in op_order],
        fontsize=9.5,
        fontweight="bold",
    )
    ax.xaxis.tick_top()
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels([f"[{c['tier'].split('_')[0]}] {c['short']}" for c in cases], fontsize=9.0)
    ax.set_title(
        f"LLM-Precision-Bench Scorecard Matrix ({n_rows} Cases x {n_cols} Ops, profile={payload.get('profile', 'mxfp8')})",
        fontsize=12,
        fontweight="bold",
        pad=32,
    )
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def _plot_b2_tier_and_bias_summary(payload: Mapping[str, Any], out_path: str, dpi: int = 300) -> Optional[str]:
    try:
        import numpy as np

        from .visualizer import _setup_matplotlib

        plt, _ = _setup_matplotlib("auto")
    except Exception:
        return None

    op_order: List[str] = list(payload["op_order"])
    op_labels: Mapping[str, str] = payload.get("op_labels") or {k: k for k in op_order}
    scorecards: Mapping[str, Any] = payload["scorecards"]
    tier_ids = [tid for tid in BENCH_TIERS if any(tid in scorecards[n]["tiers"] for n in op_order)]
    if not op_order or not tier_ids:
        return None

    palette = ["#2563eb", "#0891b2", "#dc2626", "#f59e0b", "#16a34a", "#7c3aed", "#db2777", "#475569"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), facecolor="#ffffff")

    # Left: grouped bars of Tier score_100
    x = np.arange(len(tier_ids))
    width = 0.78 / max(len(op_order), 1)
    for j, n in enumerate(op_order):
        vals = [float(scorecards[n]["tiers"].get(tid, {}).get("score_100", 0.0)) for tid in tier_ids]
        offset = (j - (len(op_order) - 1) / 2.0) * width
        bars = ax1.bar(x + offset, vals, width=width * 0.92, label=op_labels.get(n, n), color=palette[j % len(palette)], alpha=0.9)
        for b, v in zip(bars, vals):
            if v > 0:
                ax1.text(b.get_x() + b.get_width() / 2.0, v + 1.8, f"{v:.0f}", ha="center", va="bottom", fontsize=7.5)

    ax1.axhline(85.0, color="#16a34a", linestyle="--", linewidth=1.1, label="PASS Gate (85)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([BENCH_TIERS[tid]["en_title"].replace(" ", "\n", 1) for tid in tier_ids], fontsize=8.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("Tier Score (/100)")
    ax1.set_title("5-Tier Precision Regression Scores", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)
    ax1.legend(loc="lower left", fontsize=8, ncol=2, framealpha=0.92)

    # Right: Overall Score (/100) vs Mean |Scale Bias| (%) trade-off scatter (clean, non-squashed visual scale)
    for j, n in enumerate(op_order):
        sc = scorecards[n]
        y_score = float(sc["score_100"])
        bs = min(float(sc["mean_abs_bias_pct"]), 3.0)
        sq = float(sc["mean_sqnr_db"])
        sq_str = ">99dB" if sq >= 99.5 else f"{sq:.1f}dB"
        sz = 130 + y_score * 2.0
        col = palette[j % len(palette)]
        ax2.scatter([bs], [y_score], s=sz, color=col, edgecolor="#0f172a", linewidth=1.1, alpha=0.9, zorder=4)
        dy_off = 8 if (j % 2 == 0) else -18
        ax2.annotate(
            f"{op_labels.get(n, n)}\n({y_score:.0f}/100, {sq_str}, {sc['verdict']})",
            xy=(bs, y_score),
            xytext=(8, dy_off),
            textcoords="offset points",
            fontsize=8.2,
            fontweight="bold",
            color="#0f172a",
        )

    ax2.axhline(85.0, color="#16a34a", linestyle="--", linewidth=1.0, alpha=0.75)
    ax2.axvline(0.5, color="#2563eb", linestyle=":", linewidth=1.0, alpha=0.75)
    ax2.set_ylim(-5, 112)
    ax2.set_xlabel("Mean |Systematic Scale Bias| (%)  [Right = Closer to Zero Bias]")
    ax2.set_ylabel("LLM-Precision-Bench Score (/100)  [Higher is Better]")
    ax2.set_title("Overall Regression Score vs Systematic Bias", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.invert_xaxis()

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", pad_inches=0.2, facecolor="#ffffff")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# CLI Entry Point (`llm-bench` / `scripts/run_precision_bench.py`)
# ---------------------------------------------------------------------------


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Run LLM-Precision-Bench (18-case, 5-tier operator precision regression suite & scorecard)."
    )
    ap.add_argument(
        "--ops",
        nargs="+",
        default=DEFAULT_COMPARE_OPS,
        choices=sorted(BUILTIN_BENCH_OPS.keys()),
        help="Built-in operators to benchmark side-by-side",
    )
    ap.add_argument(
        "--tiers",
        nargs="+",
        default=None,
        choices=list(BENCH_TIERS.keys()),
        help="Optional subset of risk tiers",
    )
    ap.add_argument("--cases", nargs="+", default=None, help="Optional subset of benchmark case IDs")
    ap.add_argument("--list-cases", action="store_true", help="List all 18 standardized benchmark cases and exit")
    ap.add_argument("--list-ops", action="store_true", help="List built-in reference operators and exit")
    ap.add_argument("--profile", default="mxfp8", choices=["mxfp8", "bf16", "strict"], help="Grading threshold contract")
    ap.add_argument("--quick", action="store_true", help="Compact shapes & T=16 drift for fast CI smoke check")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<idx>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="./output/precision_bench", help="Output directory for report, JSON, B1/B2 PNGs & HTML")
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="CI gate: exit with code 1 if any evaluated operator scores below this threshold (0..100)",
    )
    args = ap.parse_args(argv)

    if args.list_cases:
        for c in BENCH_CASES:
            print(f"[{c['tier']:23s}] {c['id']:28s} | {c['kind']:16s} | {c['title']}")
        return

    if args.list_ops:
        for k, v in BUILTIN_BENCH_OPS.items():
            print(f"{k:30s} | {v['label']:20s} | {v['desc']}")
        return

    payload = run_precision_bench(
        args.ops,
        tiers=args.tiers,
        cases=args.cases,
        quick=args.quick,
        profile=args.profile,
        device=args.device,
        seed=args.seed,
        out_dir=args.out_dir,
        dpi=args.dpi,
    )

    print(
        f"[bench] LLM-Precision-Bench completed {payload['num_cases']} cases x {len(payload['op_order'])} ops "
        f"in {payload['elapsed_sec']:.2f}s (profile={payload['profile']})"
    )
    for n in payload["op_order"]:
        sc = payload["scorecards"][n]
        print(
            f"  - {payload['op_labels'][n]:22s} | {sc['verdict']:4s} | score={sc['score_100']:5.1f}/100 | "
            f"P/W/F={sc['pass']:2d}/{sc['warn']:2d}/{sc['fail']:2d} | mean_SQNR={sc['mean_sqnr_db']:5.2f} dB | "
            f"|bias|={sc['mean_abs_bias_pct']:.3f}%"
        )
    if "artifacts" in payload:
        print(f"[bench] Report : {payload['artifacts']['markdown']}")
        print(f"[bench] Gallery: {payload['artifacts']['gallery_html']}")

    if args.fail_under is not None:
        worst = min(float(payload["scorecards"][n]["score_100"]) for n in payload["op_order"])
        if worst < float(args.fail_under):
            raise SystemExit(f"[bench] CI GATE FAILED: lowest operator score {worst:.1f} < --fail-under {args.fail_under:.1f}")


if __name__ == "__main__":
    main()
