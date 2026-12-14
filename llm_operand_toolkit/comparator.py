"""Cross-model operand numerical comparison engine (e.g. DeepSeek V4.1 vs Qwen2.5-3B).

Runs in pure Python (no PyTorch required) directly on any two ``profiles.json`` files:
  - Semantically aligns operators across architectures (DeepSeek MLA + MoE vs Qwen GQA + Dense MLP)
  - Computes per-operator & summary diffs across RMS, AbsMax, Kurtosis, Skewness, Channel/Row
    outlier ratios, Zero-Row ratio, BF16 rounding SQNR, MXFP8 bidirectional SQNR/Crest/Clip/ZeroFlush,
    and quantile-curve Wasserstein-1 distance
  - Emits machine-readable JSON, formal Markdown comparison report, and an offline-ready
    interactive SVG visual HTML comparison dashboard.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEMANTIC_MODULE_RULES: List[Tuple[str, str, Tuple[str, ...]]] = [
    ("attn_q_proj", "Attention Query 投影", ("wq_a", "wq_b", "q_proj", "qkv")),
    ("attn_kv_o_proj", "Attention K/V/O 投影", ("k_proj", "v_proj", "o_proj", "wk", "wv", "wo")),
    ("ffn_gate_up", "FFN 门控/升维投影", ("gate_up_proj", "gate_proj", "up_proj", "w1", "w3")),
    ("ffn_down", "FFN SwiGLU 下投影", ("down_proj", "w2")),
    ("self_attn_core", "Attention 核心计算", ("self_attn",)),
]

CANONICAL_OPERANDS = ("activation", "activation_grad", "weights")


def map_semantic_group(module_name: str) -> Tuple[str, str]:
    """Map raw module name (DeepSeek or Qwen) to a canonical semantic operator group."""
    m = module_name.lower()
    for gid, label, tokens in SEMANTIC_MODULE_RULES:
        if any(tok in m for tok in tokens):
            # Avoid matching 'self_attn.q_proj' into 'self_attn_core' because attn_q_proj comes first
            return gid, label
    return f"other:{module_name}", module_name


def _quantile_w1_norm(p_a: Dict[str, Any], p_b: Dict[str, Any]) -> Optional[float]:
    """Approximate normalized 1D Wasserstein distance directly from stored global_core_quantiles."""
    qa = (p_a.get("generative_model") or {}).get("global_core_quantiles")
    qb = (p_b.get("generative_model") or {}).get("global_core_quantiles")
    pa = (p_a.get("generative_model") or {}).get("q_grid_core")
    pb = (p_b.get("generative_model") or {}).get("q_grid_core")
    if not (qa and qb and pa and pb and len(qa) == len(qb) == len(pa) and len(qa) >= 2):
        return None
    rms_a = max(float(p_a.get("global", {}).get("rms", 0.0)), 1e-12)
    rms_b = max(float(p_b.get("global", {}).get("rms", 0.0)), 1e-12)
    # Compare scale-normalized shapes (x / rms) via trapezoidal integral over probability grid
    area = 0.0
    for i in range(1, len(pa)):
        dp = pa[i] - pa[i - 1]
        d0 = abs(qa[i - 1] / rms_a - qb[i - 1] / rms_b)
        d1 = abs(qa[i] / rms_a - qb[i] / rms_b)
        area += 0.5 * (d0 + d1) * dp
    return round(area, 4)


def _select_model_profiles(
    db: Dict[str, Any],
    precision_filter: Optional[str] = None,
    step_filter: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Select aggregated profiles for one precision/step slice (auto-picking the latest step & highest-precision ref)."""
    agg = db.get("aggregated_profiles") or db.get("per_layer_profiles") or {}
    if not agg:
        return {}

    precs = sorted({v["identity"]["precision"] for v in agg.values()})
    if precision_filter:
        chosen_prec = precision_filter
    else:
        # Prefer high-precision ground truth: fp32 > bf16 > fp16 > mxfp8
        chosen_prec = next((p for p in ("bf16", "fp32", "fp16", "mxfp8") if p in precs), precs[0])

    cand = {k: v for k, v in agg.items() if v["identity"]["precision"] == chosen_prec}
    steps = sorted({int(v["identity"]["step"]) for v in cand.values()})
    if step_filter is not None:
        target_step = int(str(step_filter).replace("step_", ""))
    else:
        target_step = steps[-1] if steps else 0

    selected = {k: v for k, v in cand.items() if int(v["identity"]["step"]) == target_step}
    return selected


def _extract_metrics_row(key: str, prof: Dict[str, Any]) -> Dict[str, Any]:
    g = prof.get("global", {})
    st = prof.get("structure", {})
    bf = prof.get("bf16_metrics", {})
    m1 = prof.get("mxfp8_axis_neg1", {})
    m2 = prof.get("mxfp8_axis_neg2", {})
    c1 = (m1.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
    c2 = (m2.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
    ident = prof.get("identity", {})
    gid, glabel = map_semantic_group(str(ident.get("module", "")))
    return {
        "key": key,
        "module": ident.get("module"),
        "operand": ident.get("operand"),
        "role": ident.get("consumer_role"),
        "precision": ident.get("precision"),
        "step": ident.get("step"),
        "semantic_group": gid,
        "semantic_label": glabel,
        "shape": prof.get("canonical_shape"),
        "rms": float(g.get("rms", 0.0)),
        "absmax": float(g.get("absmax", 0.0)),
        "absmax_over_rms": round(float(g.get("absmax", 0.0)) / max(float(g.get("rms", 0.0)), 1e-12), 2),
        "kurtosis": float(g.get("excess_kurtosis", 0.0)),
        "skewness": float(g.get("skewness", 0.0)),
        "zero_row_ratio": float(g.get("zero_row_ratio", 0.0)),
        "exp_span": g.get("exp_span", [0, 0]),
        "chan_max_med": float(st.get("chan_absmax_max_over_med", 1.0)),
        "row_max_med": float(st.get("row_rms_max_over_med", 1.0)),
        "row0_ratio": float(st.get("row0_scale_ratio", 1.0)),
        "bf16_sqnr_db": float(bf.get("sqnr_db", 0.0)),
        "bf16_subnormal": float(bf.get("subnormal_rate", 0.0)),
        "mxfp8_sqnr1_db": float(m1.get("sqnr_db", 0.0)),
        "mxfp8_sqnr2_db": float(m2.get("sqnr_db", 0.0)),
        "mxfp8_min_sqnr_db": min(float(m1.get("sqnr_db", 0.0)), float(m2.get("sqnr_db", 0.0))),
        "crest1_p99": float(c1),
        "crest2_p99": float(c2),
        "max_crest_p99": max(float(c1), float(c2)),
        "zero_flush_max": max(float(m1.get("zero_flush_rate", 0.0)), float(m2.get("zero_flush_rate", 0.0))),
        "clip_max": max(float(m1.get("clipped_rate", 0.0)), float(m2.get("clipped_rate", 0.0))),
        "fp8_grid_enabled": bool((prof.get("fp8_grid_init") or {}).get("enabled", False)),
        "has_moe": prof.get("moe") is not None,
        "tags": prof.get("distribution_tags", []),
        "_raw_prof": prof,
    }


def _dedup_preferred_roles(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep canonical primary role per (module, operand) to avoid duplicating forward/wgrad identical BF16 records."""
    pref = {"forward": 0, "dgrad_and_wgrad": 0, "dgrad": 1, "wgrad": 2}
    best: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        k = (str(r["module"]), str(r["operand"]))
        if k not in best or pref.get(str(r["role"]), 9) < pref.get(str(best[k]["role"]), 9):
            best[k] = r
    return list(best.values())


def compare_profile_dbs(
    db_a: Dict[str, Any],
    db_b: Dict[str, Any],
    name_a: Optional[str] = None,
    name_b: Optional[str] = None,
    prec_a: Optional[str] = None,
    prec_b: Optional[str] = None,
    step_a: Optional[str] = None,
    step_b: Optional[str] = None,
) -> Dict[str, Any]:
    """Compare two analyzed ``profiles.json`` databases and summarize cross-model differences."""
    model_a = name_a or db_a.get("model_name") or "Model_A"
    model_b = name_b or db_b.get("model_name") or "Model_B"

    sel_a = _select_model_profiles(db_a, prec_a, step_a)
    sel_b = _select_model_profiles(db_b, prec_b, step_b)

    rows_a = _dedup_preferred_roles([_extract_metrics_row(k, v) for k, v in sel_a.items()])
    rows_b = _dedup_preferred_roles([_extract_metrics_row(k, v) for k, v in sel_b.items()])

    # Build aligned semantic pairs across CANONICAL_OPERANDS
    aligned_pairs: List[Dict[str, Any]] = []
    for gid, glabel, _ in SEMANTIC_MODULE_RULES:
        for op in CANONICAL_OPERANDS:
            cand_a = [r for r in rows_a if r["semantic_group"] == gid and r["operand"] == op]
            cand_b = [r for r in rows_b if r["semantic_group"] == gid and r["operand"] == op]
            if not cand_a or not cand_b:
                continue
            for ra in sorted(cand_a, key=lambda x: str(x["module"])):
                for rb in sorted(cand_b, key=lambda x: str(x["module"])):
                    rms_ratio = ra["rms"] / max(rb["rms"], 1e-12)
                    shape_w1 = _quantile_w1_norm(ra["_raw_prof"], rb["_raw_prof"])
                    aligned_pairs.append(
                        {
                            "semantic_group": gid,
                            "semantic_label": glabel,
                            "operand": op,
                            "module_a": ra["module"],
                            "module_b": rb["module"],
                            "a": {k: v for k, v in ra.items() if k != "_raw_prof"},
                            "b": {k: v for k, v in rb.items() if k != "_raw_prof"},
                            "diff": {
                                "rms_ratio_a_over_b": round(rms_ratio, 4),
                                "rms_log10_diff": round(math.log10(max(rms_ratio, 1e-12)), 3),
                                "kurtosis_diff_a_minus_b": round(ra["kurtosis"] - rb["kurtosis"], 2),
                                "skew_diff_a_minus_b": round(ra["skewness"] - rb["skewness"], 3),
                                "chan_outlier_diff": round(ra["chan_max_med"] - rb["chan_max_med"], 2),
                                "row_outlier_diff": round(ra["row_max_med"] - rb["row_max_med"], 2),
                                "zero_row_diff_pct": round((ra["zero_row_ratio"] - rb["zero_row_ratio"]) * 100.0, 2),
                                "mxfp8_min_sqnr_diff_db": round(ra["mxfp8_min_sqnr_db"] - rb["mxfp8_min_sqnr_db"], 2),
                                "max_crest_diff": round(ra["max_crest_p99"] - rb["max_crest_p99"], 2),
                                "shape_w1_norm": shape_w1,
                            },
                        }
                    )

    # Automatic high-level engineering insights
    insights: List[str] = []
    act_pairs = [p for p in aligned_pairs if p["operand"] == "activation"]
    grad_pairs = [p for p in aligned_pairs if p["operand"] == "activation_grad"]
    wt_pairs = [p for p in aligned_pairs if p["operand"] == "weights"]

    if act_pairs:
        worst_kurt = max(act_pairs, key=lambda p: abs(p["diff"]["kurtosis_diff_a_minus_b"]))
        insights.append(
            f"前向激活重尾差异最大点在 `{worst_kurt['module_a']}` vs `{worst_kurt['module_b']}`："
            f"{model_a} 峰度={worst_kurt['a']['kurtosis']:.1f}（偏度={worst_kurt['a']['skewness']:+.2f}）"
            f" vs {model_b} 峰度={worst_kurt['b']['kurtosis']:.1f}（偏度={worst_kurt['b']['skewness']:+.2f}）。"
        )
        worst_sqnr = max(act_pairs, key=lambda p: abs(p["diff"]["mxfp8_min_sqnr_diff_db"]))
        insights.append(
            f"前向激活 MXFP8 敏感度差异最大点在 `{worst_sqnr['module_a']}` vs `{worst_sqnr['module_b']}`："
            f"{model_a} 最低 SQNR={worst_sqnr['a']['mxfp8_min_sqnr_db']:.2f} dB vs "
            f"{model_b} {worst_sqnr['b']['mxfp8_min_sqnr_db']:.2f} dB（差值 {worst_sqnr['diff']['mxfp8_min_sqnr_diff_db']:+.2f} dB）。"
        )

    if grad_pairs:
        min_rms_a = min(p["a"]["rms"] for p in grad_pairs)
        min_rms_b = min(p["b"]["rms"] for p in grad_pairs)
        max_zr_a = max(p["a"]["zero_row_ratio"] for p in grad_pairs) * 100.0
        max_zr_b = max(p["b"]["zero_row_ratio"] for p in grad_pairs) * 100.0
        insights.append(
            f"反向梯度量级与零行对比：{model_a} 最小 RMS={min_rms_a:.2e}（最大零行 {max_zr_a:.1f}%），"
            f"{model_b} 最小 RMS={min_rms_b:.2e}（最大零行 {max_zr_b:.1f}%）。"
        )

    if wt_pairs:
        grid_a = sum(1 for p in wt_pairs if p["a"]["fp8_grid_enabled"])
        grid_b = sum(1 for p in wt_pairs if p["b"]["fp8_grid_enabled"])
        insights.append(
            f"权重网格特征对比：{model_a} 有 {grid_a}/{len(wt_pairs)} 组权重命中 FP8 离散网格，"
            f"{model_b} 有 {grid_b}/{len(wt_pairs)} 组命中（常规 FP32/BF16 连续权重 MXFP8 SQNR 通常位于 ~30.5 dB）。"
        )

    clean_a = [{k: v for k, v in r.items() if k != "_raw_prof"} for r in rows_a]
    clean_b = [{k: v for k, v in r.items() if k != "_raw_prof"} for r in rows_b]
    only_a = [r for r in clean_a if not any(p["module_a"] == r["module"] and p["operand"] == r["operand"] for p in aligned_pairs)]
    only_b = [r for r in clean_b if not any(p["module_b"] == r["module"] and p["operand"] == r["operand"] for p in aligned_pairs)]

    return {
        "schema": "llm_cross_model_comparison_v1",
        "model_a": model_a,
        "model_b": model_b,
        "summary_counts": {
            "model_a_tensors": len(clean_a),
            "model_b_tensors": len(clean_b),
            "aligned_pairs": len(aligned_pairs),
            "model_a_unique_tensors": len(only_a),
            "model_b_unique_tensors": len(only_b),
        },
        "insights": insights,
        "aligned_pairs": aligned_pairs,
        "model_a_all": clean_a,
        "model_b_all": clean_b,
        "model_a_unique": only_a,
        "model_b_unique": only_b,
    }


def _render_comparison_md(comp: Dict[str, Any]) -> str:
    ma, mb = comp["model_a"], comp["model_b"]
    lines = [
        f"# 跨模型数值特征对比报告：{ma} vs {mb}",
        "",
        "## 1. 核心差异总结",
        "",
        f"- 对比规模：`{ma}` `{comp['summary_counts']['model_a_tensors']}` 组张量 vs `{mb}` `{comp['summary_counts']['model_b_tensors']}` 组张量，自动语义对齐 **`{comp['summary_counts']['aligned_pairs']}`** 对核心算子。",
    ]
    for ins in comp["insights"]:
        lines.append(f"- {ins}")

    lines += [
        "",
        "## 2. 语义对齐算子逐项对比（BF16 & MXFP8）",
        "",
        f"| 语义类别 | 操作数 | {ma} 模块 | {mb} 模块 | RMS ({ma} / {mb}) | Kurt ({ma} / {mb}) | Skew ({ma} / {mb}) | ChanMax/Med ({ma} / {mb}) | ZeroRow% ({ma} / {mb}) | MXFP8 最低 SQNR ({ma} / {mb}) | CrestP99 ({ma} / {mb}) | 形态 W1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for p in comp["aligned_pairs"]:
        a, b, d = p["a"], p["b"], p["diff"]
        w1s = f"{d['shape_w1_norm']:.3f}" if d["shape_w1_norm"] is not None else "-"
        lines.append(
            f"| {p['semantic_label']} | `{p['operand']}` | `{p['module_a']}` | `{p['module_b']}` | "
            f"{a['rms']:.2e} / {b['rms']:.2e} | {a['kurtosis']:.1f} / {b['kurtosis']:.1f} | "
            f"{a['skewness']:+.2f} / {b['skewness']:+.2f} | {a['chan_max_med']:.1f} / {b['chan_max_med']:.1f} | "
            f"{a['zero_row_ratio']*100:.1f}% / {b['zero_row_ratio']*100:.1f}% | "
            f"{a['mxfp8_min_sqnr_db']:.2f} / {b['mxfp8_min_sqnr_db']:.2f} dB | "
            f"{a['max_crest_p99']:.2f} / {b['max_crest_p99']:.2f} | {w1s} |"
        )

    for label, uniq in [(f"{ma} 独有张量", comp["model_a_unique"]), (f"{mb} 独有张量", comp["model_b_unique"])]:
        if uniq:
            lines += [
                "",
                f"## {label}（架构或捕获范围差异）",
                "",
                "| Module | Operand | Shape | RMS | AbsMax | Kurt | Skew | ChanMax/Med | MXFP8(-1/-2) | Tags |",
                "|---|---|---|---:|---:|---:|---:|---:|---|---|",
            ]
            for r in sorted(uniq, key=lambda x: (str(x["module"]), str(x["operand"]))):
                tags = ", ".join(r.get("tags", []))
                lines.append(
                    f"| `{r['module']}` | `{r['operand']}` | `{r['shape']}` | {r['rms']:.2e} | {r['absmax']:.2e} | "
                    f"{r['kurtosis']:.1f} | {r['skewness']:+.2f} | {r['chan_max_med']:.1f} | "
                    f"{r['mxfp8_sqnr1_db']:.2f} / {r['mxfp8_sqnr2_db']:.2f} dB | `{tags}` |"
                )
    return "\n".join(lines) + "\n"


def _render_comparison_html(comp: Dict[str, Any]) -> str:
    """Generate a self-contained offline-ready interactive visual HTML report comparing Model A vs Model B."""
    ma = html.escape(comp["model_a"])
    mb = html.escape(comp["model_b"])
    payload_js = json.dumps(comp, ensure_ascii=False)
    insights_html = "".join(f"<li class='text-sm text-muted'>{html.escape(x)}</li>" for x in comp["insights"])
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{ma} vs {mb} 数值特征跨模型对比可视化报告</title>
  <style>
    :root {{
      --bg: #f8fafc; --card: #ffffff; --sub: #f1f5f9; --border: #e2e8f0;
      --fg: #0f172a; --muted: #475569; --c1: #2563eb; --c2: #d97706; --err: #dc2626; --ok: #16a34a;
    }}
    @media (prefers-color-scheme: dark) {{
      :root {{
        --bg: #0b1120; --card: #1e293b; --sub: #111827; --border: #334155;
        --fg: #f8fafc; --muted: #94a3b8; --c1: #60a5fa; --c2: #fbbf24; --err: #f87171; --ok: #22c55e;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 24px 16px; background: var(--bg); color: var(--fg); font-family: system-ui, -apple-system, "PingFang SC", "Microsoft YaHei", sans-serif; }}
    .wrap {{ max-width: 1120px; margin: 0 auto; display: flex; flex-direction: column; gap: 20px; }}
    .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }}
    h1 {{ margin: 0 0 8px; font-size: 22px; }}
    h2 {{ margin: 0 0 12px; font-size: 16px; }}
    .text-muted {{ color: var(--muted); }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    button.tab {{ border: 1px solid var(--border); background: var(--sub); color: var(--fg); padding: 6px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }}
    button.tab.active {{ background: var(--c1); color: #fff; border-color: var(--c1); }}
    .chart-box {{ background: var(--sub); border: 1px solid var(--border); border-radius: 10px; padding: 14px; overflow-x: auto; }}
    .legend {{ display: flex; gap: 18px; font-size: 13px; margin-bottom: 8px; color: var(--muted); }}
    .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 6px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="card">
      <h1>{ma} vs {mb} — 跨模型数值分布特征对比报告</h1>
      <p class="text-muted" style="margin:0 0 10px;font-size:13px;">
        自动语义对齐 {comp['summary_counts']['aligned_pairs']} 对核心算子 · 同时评估 BF16 与 MXFP8 精度特征
      </p>
      <ul style="margin:0;padding-left:18px;display:flex;flex-direction:column;gap:6px;">{insights_html}</ul>
    </div>

    <div class="card">
      <h2>语义对齐算子核心指标对比图</h2>
      <div class="tabs">
        <button class="tab active" onclick="render('mxfp8_min_sqnr_db', this)">MXFP8 最低清晰度 (dB)</button>
        <button class="tab" onclick="render('kurtosis', this)">重尾峰度 (log10)</button>
        <button class="tab" onclick="render('chan_max_med', this)">通道极差 (ChanMax/Med)</button>
        <button class="tab" onclick="render('max_crest_p99', this)">块内尖刺 (CrestP99)</button>
        <button class="tab" onclick="render('rms', this)">量级谱 (log10 RMS)</button>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--c1)"></i>{ma}</span>
        <span><i class="dot" style="background:var(--c2)"></i>{mb}</span>
      </div>
      <div class="chart-box">
        <svg id="cmp-svg" viewBox="0 0 980 420" style="width:100%;min-width:720px;height:auto;display:block;"></svg>
      </div>
    </div>
  </div>

<script>
const COMP = {payload_js};
function svgEl(tag, attrs, text) {{
  const el = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs || {{}})) el.setAttribute(k, String(v));
  if (text !== undefined) el.textContent = text;
  return el;
}}

function render(metric, btn) {{
  document.querySelectorAll('button.tab').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const svg = document.getElementById('cmp-svg');
  svg.innerHTML = '';
  const pairs = COMP.aligned_pairs;
  if (!pairs.length) {{
    svg.appendChild(svgEl('text', {{ x: 490, y: 180, 'text-anchor': 'middle', 'font-size': 14, fill: 'var(--muted)' }}, '未找到可直接对齐的算子对，请检查两份 profiles.json 的模块命名'));
    return;
  }}

  const rowH = 44;
  const H = Math.max(220, 48 + pairs.length * rowH + 34);
  svg.setAttribute('viewBox', `0 0 980 ${{H}}`);
  const pad = {{ l: 290, r: 90, t: 24, b: 32 }};
  const W = 980;

  const transform = v => {{
    if (metric === 'kurtosis') return Math.log10(Math.max(v, 0) + 1);
    if (metric === 'rms') return Math.log10(Math.max(v, 1e-12)) + 8;
    return Math.max(v, 0);
  }};
  const fmt = v => {{
    if (metric === 'rms') return v.toExponential(1);
    if (metric === 'kurtosis') return v >= 1000 ? (v/1000).toFixed(1) + 'K' : v.toFixed(1);
    return v.toFixed(2);
  }};

  const vals = pairs.flatMap(p => [transform(p.a[metric]), transform(p.b[metric])]);
  const maxV = Math.max(...vals, 1e-6) * 1.12;
  const sx = x => pad.l + (x / maxV) * (W - pad.l - pad.r);

  pairs.forEach((p, i) => {{
    const y0 = pad.t + i * rowH;
    const label = `${{p.module_a}} vs ${{p.module_b}} (${{p.operand}})`;
    svg.appendChild(svgEl('text', {{ x: pad.l - 10, y: y0 + 20, 'text-anchor': 'end', 'font-size': 12, fill: 'var(--fg)' }}, label.slice(0, 42)));

    const wa = Math.max(4, sx(transform(p.a[metric])) - pad.l);
    const wb = Math.max(4, sx(transform(p.b[metric])) - pad.l);
    svg.appendChild(svgEl('rect', {{ x: pad.l, y: y0 + 4, width: wa, height: 13, rx: 4, fill: 'var(--c1)', 'fill-opacity': '0.88' }}));
    svg.appendChild(svgEl('text', {{ x: pad.l + wa + 6, y: y0 + 15, 'font-size': 12, 'font-family': 'monospace', fill: 'var(--c1)' }}, fmt(p.a[metric])));

    svg.appendChild(svgEl('rect', {{ x: pad.l, y: y0 + 20, width: wb, height: 13, rx: 4, fill: 'var(--c2)', 'fill-opacity': '0.88' }}));
    svg.appendChild(svgEl('text', {{ x: pad.l + wb + 6, y: y0 + 31, 'font-size': 12, 'font-family': 'monospace', fill: 'var(--c2)' }}, fmt(p.b[metric])));
  }});
}}
render('mxfp8_min_sqnr_db');
</script>
</body>
</html>
"""


def write_comparison_outputs(comp: Dict[str, Any], out_dir: str) -> Dict[str, str]:
    """Write JSON, Markdown, and interactive HTML comparison reports into ``out_dir``."""
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, "cross_model_comparison.json")
    md_path = os.path.join(out_dir, "cross_model_comparison.md")
    html_path = os.path.join(out_dir, "cross_model_comparison.html")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comp, f, indent=2, ensure_ascii=False)
    Path(md_path).write_text(_render_comparison_md(comp), encoding="utf-8")
    Path(html_path).write_text(_render_comparison_html(comp), encoding="utf-8")
    return {"json": json_path, "markdown": md_path, "html": html_path}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Compare numerical distributions across two profiled LLMs (e.g. DeepSeek vs Qwen).")
    ap.add_argument("--profile-a", required=True, help="First profiles.json (e.g. DeepSeek V4.1)")
    ap.add_argument("--profile-b", required=True, help="Second profiles.json (e.g. Qwen2.5-3B)")
    ap.add_argument("--name-a", default=None, help="Display name for Model A")
    ap.add_argument("--name-b", default=None, help="Display name for Model B")
    ap.add_argument("--prec-a", default=None, help="Optional precision filter for Model A (e.g. bf16)")
    ap.add_argument("--prec-b", default=None, help="Optional precision filter for Model B (e.g. fp32)")
    ap.add_argument("--step-a", default=None, help="Optional step filter for Model A (e.g. 30)")
    ap.add_argument("--step-b", default=None, help="Optional step filter for Model B (e.g. 0)")
    ap.add_argument("--out-dir", default="./output/comparison", help="Output directory for JSON/MD/HTML reports")
    args = ap.parse_args(argv)

    with open(args.profile_a, "r", encoding="utf-8") as f:
        db_a = json.load(f)
    with open(args.profile_b, "r", encoding="utf-8") as f:
        db_b = json.load(f)

    comp = compare_profile_dbs(
        db_a,
        db_b,
        name_a=args.name_a,
        name_b=args.name_b,
        prec_a=args.prec_a,
        prec_b=args.prec_b,
        step_a=args.step_a,
        step_b=args.step_b,
    )
    paths = write_comparison_outputs(comp, args.out_dir)
    print(f"[compare] Aligned {comp['summary_counts']['aligned_pairs']} semantic operator pairs between {comp['model_a']} and {comp['model_b']}.")
    for ins in comp["insights"]:
        print(f"  - {ins}")
    print(f"[compare] Wrote:\n  - {paths['markdown']}\n  - {paths['html']}\n  - {paths['json']}")


if __name__ == "__main__":
    main()
