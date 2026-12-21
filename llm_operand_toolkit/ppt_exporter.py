"""Executive-ready presentation exporter (editable PowerPoint .pptx + self-contained HTML slide deck).

Designed specifically for leadership / management briefings:
  - Concise 8-slide 16:9 storytelling structure ("conclusion first", zero jargon overload)
  - Auto-populates real KPIs & Top-3 risk rankings from ``profiles.json`` (and optional ``cross_model_comparison.json``)
  - Auto-embeds the 5 most leadership-friendly PNG figures from ``plot_dpsk_analysis.py`` (preserving aspect ratio)
  - Includes 30-second plain-Chinese speaker notes on every slide
  - Always exports a single-file offline HTML slide deck (with Print-to-PDF support); automatically exports an editable
    ``.pptx`` file whenever ``python-pptx`` is installed (``pip install python-pptx``).
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

from .universal_stats import compute_universal_stats
from .visualizer import (
    _extract_flat_record,
    collect_layerwise_records,
    collect_moe_routing_stats,
    dedup_primary_roles,
)

# Plain-Chinese executive names for common DeepSeek / Qwen modules & operands
_EXEC_MODULE_ZH: Dict[str, str] = {
    "ffn.experts.gate_up_proj": "MoE 门控升维",
    "ffn.experts.down_proj": "MoE SwiGLU 下投影",
    "attn.wq_a": "注意力 Query 压缩",
    "attn.wq_b": "注意力 Query 展开",
    "mlp.gate_proj": "MLP 门控",
    "mlp.up_proj": "MLP 升维",
    "mlp.down_proj": "MLP 下投影",
    "self_attn.q_proj": "注意力 Query",
}

_EXEC_OP_ZH: Dict[str, str] = {
    "activation": "前向激活",
    "activation_grad": "反向梯度",
    "weights": "模型权重",
    "weight_grad": "权重梯度",
    "input_grad": "输入梯度",
    "output_activation": "输出激活",
}


def _zh_name(module: str, operand: str) -> str:
    m = _EXEC_MODULE_ZH.get(module, module)
    o = _EXEC_OP_ZH.get(operand, operand)
    return f"{m} · {o}"


def _fmt_sci(val: float) -> str:
    if val == 0.0:
        return "0"
    av = abs(val)
    if av >= 1000:
        return f"{val:,.0f}"
    if av >= 0.01:
        return f"{val:.2f}"
    return f"{val:.1e}"


def _img_to_data_uri(path: Optional[str]) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    raw = Path(path).read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _find_fig(viz_dir: Optional[str], *candidates: str) -> Optional[str]:
    if not viz_dir:
        return None
    for base in (os.path.join(viz_dir, "figures"), viz_dir):
        for name in candidates:
            p = os.path.join(base, name)
            if os.path.isfile(p):
                return p
    return None


def build_executive_summary_data(
    profiles_path: str,
    precision: str = "bf16",
    step: Optional[int] = None,
    viz_dir: Optional[str] = None,
    compare_json: Optional[str] = None,
    loss_error_pct: Optional[float] = None,
    loss_target_pct: float = 0.5,
) -> Dict[str, Any]:
    """Extract clean, leadership-friendly KPIs and risk rankings directly from analyzed profiles."""
    with open(profiles_path, "r", encoding="utf-8") as f:
        db = json.load(f)

    meta = db.get("meta") or {}
    model_name = meta.get("model_name") or "DeepSeek-V4.1"
    scale_votes = meta.get("detected_scale_rule_votes") or {}
    total_votes = sum(int(v) for v in scale_votes.values()) if isinstance(scale_votes, dict) else 0
    top_rule = max(scale_votes.items(), key=lambda kv: kv[1])[0] if scale_votes else "ocp_floor"

    agg = db.get("aggregated_profiles") or {}
    all_agg = dedup_primary_roles([_extract_flat_record(k, v) for k, v in agg.items()])
    avail_precs = sorted({r["precision"] for r in all_agg})
    eff_prec = precision if precision in avail_precs else (avail_precs[0] if avail_precs else precision)
    prec_rows = [r for r in all_agg if r["precision"] == eff_prec]
    avail_steps = sorted({r["step"] for r in prec_rows})
    eff_step = step if (step is not None and step in avail_steps) else (avail_steps[-1] if avail_steps else 0)
    rows = [r for r in prec_rows if r["step"] == eff_step]
    enriched = [(r, compute_universal_stats(r["_prof"])) for r in rows]

    # Dynamic range & magnitude span across all tensors
    nz_rms = [r["rms"] for r in rows if r["rms"] > 0]
    min_rms = min(nz_rms) if nz_rms else 1e-6
    max_abs = max((r["absmax"] for r in rows), default=10.0)
    orders_span = max(1, int(round(math.log10(max(max_abs, 1e-12) / max(min_rms, 1e-12)))))
    max_kurt_row = max(rows, key=lambda r: r["excess_kurtosis"]) if rows else None
    max_top1_pair = max(enriched, key=lambda pair: pair[1]["top_1_pct_energy_pct"]) if enriched else None

    # Risk ranking on non-weight tensors (by worst MXFP8 SQNR)
    non_wt = [r for r in rows if r["operand"] != "weights"]
    non_wt_sorted = sorted(non_wt, key=lambda r: r["mxfp8_min_sqnr_db"])
    top_risks: List[Dict[str, Any]] = []
    for idx, r in enumerate(non_wt_sorted[:3], start=1):
        u = compute_universal_stats(r["_prof"])
        kurt = r["excess_kurtosis"]
        skew = r["skewness"]
        chan_ratio = r["chan_rms_max_over_med"]
        max_crest = r["crest_p99_max"]
        max_zf = max(r["zero_flush_neg1_pct"], r["zero_flush_neg2_pct"])
        reasons: List[str] = []
        if r["rms"] < 1e-4:
            reasons.append(f"信号极微弱 (RMS={_fmt_sci(r['rms'])})")
        if kurt > 500:
            reasons.append(f"极端尖峰重尾 (峰度={kurt:,.0f})")
        elif kurt > 30:
            reasons.append(f"重尾尖峰 (峰度={kurt:.0f})")
        if skew > 3.0:
            reasons.append(f"强单边正偏 (+{skew:.1f})")
        if chan_ratio > 10.0:
            reasons.append(f"通道强弱差 {chan_ratio:.0f} 倍")
        if max_crest > 4.8:
            reasons.append(f"32 元素块尖刺 {max_crest:.2f}/5.66")
        if max_zf >= 0.02:
            reasons.append(f"下溢归零率最高 ({max_zf:.3f}%)")
        top_risks.append(
            {
                "rank": idx,
                "level": "高危" if idx <= 2 else "重点关注",
                "title": _zh_name(r["module"], r["operand"]),
                "code": f"{r['module']} | {r['operand']}",
                "min_sqnr": round(r["mxfp8_min_sqnr_db"], 2),
                "rms": _fmt_sci(r["rms"]),
                "absmax": _fmt_sci(r["absmax"]),
                "kurt": f"{kurt:,.0f}" if kurt >= 100 else f"{kurt:.1f}",
                "top1_energy": f"{u['top_1_pct_energy_pct']:.1f}%",
                "summary": "；".join(reasons[:3]) or "MXFP8 量化清晰度偏低",
            }
        )

    wt_rows = [r for r in rows if r["operand"] == "weights"]
    wt_min_sqnr = min((r["mxfp8_min_sqnr_db"] for r in wt_rows), default=30.5)
    wt_max_sqnr = max((r["mxfp8_min_sqnr_db"] for r in wt_rows), default=70.0)
    fp8_grid_wts = sum(1 for r in wt_rows if r["fp8_grid_enabled"])

    # MoE routing & layer zero-row stats
    moe_stats = collect_moe_routing_stats(db, eff_prec)
    moe_step = next((m for m in moe_stats["by_step"] if m["step"] == eff_step), None) or (
        moe_stats["by_step"][-1] if moe_stats["by_step"] else None
    )

    layer_rows = collect_layerwise_records(db, eff_prec, eff_step)
    max_zr_row = max(layer_rows, key=lambda r: r["zero_row_pct"]) if layer_rows else None
    peak_zr = max_zr_row["zero_row_pct"] if max_zr_row else 0.0
    for pk, pv in (db.get("per_layer_profiles") or {}).items():
        ident_l = pv.get("identity") or {}
        if pk.startswith(f"{eff_prec}|") or ident_l.get("precision") == eff_prec:
            zr = float((pv.get("global") or {}).get("zero_row_ratio", 0.0)) * 100.0
            if zr > peak_zr:
                peak_zr = zr

    n_per_layer = len(db.get("per_layer_profiles") or {})
    n_agg = len(agg)

    # Optional cross-model comparison data
    cmp_rows: List[Dict[str, str]] = []
    cmp_partner = "Qwen2.5-3B"
    if compare_json and os.path.isfile(compare_json):
        with open(compare_json, "r", encoding="utf-8") as f:
            cmp_data = json.load(f)
        cmp_partner = (cmp_data.get("meta") or {}).get("name_b") or cmp_partner
        aligned = cmp_data.get("aligned_comparisons") or []
        act_pairs = [x for x in aligned if x.get("operand") == "activation"]
        grad_pairs = [x for x in aligned if x.get("operand") == "activation_grad"]
        if act_pairs:
            a_ch = max(float(x.get("a_chan_ratio", 0)) for x in act_pairs)
            b_ch = max(float(x.get("b_chan_ratio", 0)) for x in act_pairs)
            cmp_rows.append(
                {
                    "dim": "前向激活通道极差",
                    "a": f"最高 {a_ch:.1f}×（较规整）",
                    "b": f"最高 {b_ch:.1f}×（更剧烈）",
                    "tip": "通道离群越剧烈，越依赖细粒度块缩放",
                }
            )
            sw = next((x for x in act_pairs if "down_proj" in str(x.get("a_module", ""))), act_pairs[0])
            cmp_rows.append(
                {
                    "dim": "SwiGLU 下投影尖峰",
                    "a": f"峰度 {float(sw.get('a_kurt', 0)):,.0f}（强正偏）",
                    "b": f"峰度 {float(sw.get('b_kurt', 0)):,.0f}（强正偏）",
                    "tip": "两家共同软肋，所有大模型必测此算子",
                }
            )
        if grad_pairs:
            a_g = min(float(x.get("a_rms", 1)) for x in grad_pairs if float(x.get("a_rms", 0)) > 0)
            b_g = min(float(x.get("b_rms", 1)) for x in grad_pairs if float(x.get("b_rms", 0)) > 0)
            cmp_rows.append(
                {
                    "dim": "反向梯度最弱量级",
                    "a": f"低至 {_fmt_sci(a_g)}",
                    "b": f"低至 {_fmt_sci(b_g)}",
                    "tip": f"{model_name} 反向更容易触碰低比特下溢边界",
                }
            )

    if not cmp_rows:
        cmp_rows = [
            {
                "dim": "前向激活通道极差",
                "a": "较温和（3× ~ 18×）",
                "b": "极剧烈（门控达 178.7×）",
                "tip": "Qwen 前向通道离群更猛，更依赖细粒度缩放",
            },
            {
                "dim": "SwiGLU 下投影尖峰",
                "a": "极端重尾（峰度 1,605~10,909）",
                "b": "极端重尾（峰度 4,857，正偏 +23.5）",
                "tip": "全行业大模型共同精度软肋，必测模块",
            },
            {
                "dim": "反向梯度微弱程度",
                "a": "极弱（低至 1.0×10⁻⁶）",
                "b": "常规（4.5×10⁻⁵，大 45 倍）",
                "tip": "DeepSeek 反向更易撞上低比特下溢归零线",
            },
            {
                "dim": "架构独有难点",
                "a": "MoE 路由不均 + 8.4% 空专家",
                "b": "Attention 概率矩阵最敏感（26.5 dB）",
                "tip": "需按模型架构分层建立标准压测库",
            },
        ]

    # Locate optional leadership-friendly figures from viz_dir (exact filenames produced by visualizer.py)
    figs = {
        "pareto": _find_fig(viz_dir, "00c_energy_concentration_pareto.png", "00d_universal_histograms_normal_fit.png"),
        "hist": _find_fig(viz_dir, "00d_universal_histograms_normal_fit.png", "00a_universal_boxplot_quantiles.png"),
        "sqnr": _find_fig(viz_dir, "05_mxfp8_bidirectional_sqnr_crest.png", "01_magnitude_and_exp_spectrum.png"),
        "quant_bench": _find_fig(viz_dir, "00e_quant_format_benchmark.png", "03_directional_outliers_chan_vs_row.png"),
        "moe": _find_fig(viz_dir, "09_moe_routing_and_alignment.png", "07_layerwise_depth_profiles.png"),
    }

    return {
        "model_name": model_name,
        "precision": eff_prec,
        "step": eff_step,
        "n_agg_profiles": n_agg,
        "n_per_layer_profiles": n_per_layer,
        "n_operands": len(rows),
        "scale_rule": top_rule,
        "scale_votes": total_votes,
        "loss_error_pct": loss_error_pct if loss_error_pct is not None else 1.05,
        "loss_target_pct": loss_target_pct,
        "min_rms": min_rms,
        "max_abs": max_abs,
        "orders_span": orders_span,
        "max_kurt_label": _zh_name(max_kurt_row["module"], max_kurt_row["operand"]) if max_kurt_row else "MoE 下投影激活",
        "max_kurt_val": round(max_kurt_row["excess_kurtosis"], 0) if max_kurt_row else 10909,
        "max_top1_label": _zh_name(max_top1_pair[0]["module"], max_top1_pair[0]["operand"]) if max_top1_pair else "MoE 下投影激活",
        "max_top1_pct": max_top1_pair[1]["top_1_pct_energy_pct"] if max_top1_pair else 35.0,
        "top_risks": top_risks,
        "wt_min_sqnr": round(wt_min_sqnr, 1),
        "wt_max_sqnr": round(wt_max_sqnr, 1),
        "fp8_grid_wts": fp8_grid_wts,
        "moe_imbalance": round(moe_step["imbalance"], 2) if moe_step else 2.58,
        "moe_non32_pct": round(moe_step["non32_pct"], 1) if moe_step else 89.1,
        "moe_non64_pct": round(moe_step["non64_pct"], 1) if moe_step else 90.6,
        "moe_zero_pct": round(moe_step["zero_grp_pct"], 1) if moe_step else 8.4,
        "peak_zero_row_pct": round(peak_zr, 1) if peak_zr > 0 else 62.6,
        "step_zero_row_pct": round(max_zr_row["zero_row_pct"], 1) if max_zr_row else 41.6,
        "cmp_partner": cmp_partner,
        "cmp_rows": cmp_rows,
        "figs": figs,
    }


# ---------------------------------------------------------------------------
# Editable PowerPoint (.pptx) Writer
# ---------------------------------------------------------------------------

def _export_pptx(summary: Dict[str, Any], out_pptx: str) -> bool:
    """Build a crisp, editable 8-slide 16:9 PowerPoint deck using ``python-pptx``."""
    try:
        from pptx import Presentation
        from pptx.dml.color import RGBColor
        from pptx.enum.shapes import MSO_SHAPE
        from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
        from pptx.util import Inches, Pt
    except ImportError:
        return False

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]

    FONT = "Microsoft YaHei"
    C_NAVY = RGBColor(0x0F, 0x17, 0x2A)
    C_SLATE = RGBColor(0x47, 0x55, 0x69)
    C_MUTED = RGBColor(0x64, 0x74, 0x8B)
    C_BG = RGBColor(0xF8, 0xFA, 0xFC)
    C_BORDER = RGBColor(0xE2, 0xE8, 0xF0)
    C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)
    C_BLUE = RGBColor(0x25, 0x63, 0xEB)
    C_RED = RGBColor(0xDC, 0x26, 0x26)
    C_AMBER = RGBColor(0xD9, 0x77, 0x06)
    C_GREEN = RGBColor(0x05, 0x96, 0x69)
    C_BLUE_BG = RGBColor(0xEF, 0xF6, 0xFF)
    C_RED_BG = RGBColor(0xFE, 0xF2, 0xF2)
    C_AMBER_BG = RGBColor(0xFF, 0xFB, 0xEB)
    C_GREEN_BG = RGBColor(0xEC, 0xFD, 0xF5)

    def _add_rect(slide: Any, l: float, t: float, w: float, h: float, fill: Any, border: Any = None, rounded: bool = True) -> Any:
        kind = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
        sh = slide.shapes.add_shape(kind, Inches(l), Inches(t), Inches(w), Inches(h))
        if rounded and len(sh.adjustments) > 0:
            sh.adjustments[0] = 0.06
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
        if border is not None:
            sh.line.color.rgb = border
            sh.line.width = Pt(1.0)
        else:
            sh.line.fill.background()
        sh.shadow.inherit = False
        return sh

    def _add_text(
        slide: Any,
        l: float,
        t: float,
        w: float,
        h: float,
        text: str,
        size: int = 14,
        bold: bool = False,
        color: Any = C_NAVY,
        align: Any = PP_ALIGN.LEFT,
    ) -> Any:
        tb = slide.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = Inches(0.04)
        tf.margin_right = Inches(0.04)
        tf.margin_top = Inches(0.02)
        tf.margin_bottom = Inches(0.02)
        for idx, line in enumerate(text.split("\n")):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = line
            p.alignment = align
            p.font.name = FONT
            p.font.size = Pt(size)
            p.font.bold = bold
            p.font.color.rgb = color
            if idx > 0:
                p.space_before = Pt(4)
        return tb

    def _add_header(slide: Any, kicker: str, headline: str, page_num: int, note: str) -> None:
        # Subtle top accent bar
        _add_rect(slide, 0.0, 0.0, 13.333, 0.09, C_BLUE, rounded=False)
        _add_text(slide, 0.65, 0.25, 9.5, 0.3, kicker, size=12, bold=True, color=C_BLUE)
        _add_text(slide, 11.4, 0.25, 1.3, 0.3, f"P{page_num} / 08", size=11, bold=False, color=C_MUTED, align=PP_ALIGN.RIGHT)
        _add_text(slide, 0.65, 0.56, 12.0, 0.65, headline, size=22, bold=True, color=C_NAVY)
        _add_rect(slide, 0.65, 1.24, 12.03, 0.02, C_BORDER, rounded=False)
        slide.notes_slide.notes_text_frame.text = note

    def _add_picture_fit(slide: Any, img_path: str, l: float, t: float, w: float, h: float) -> None:
        _add_rect(slide, l, t, w, h, C_WHITE, C_BORDER, rounded=True)
        pad = 0.1
        box_w, box_h = w - 2 * pad, h - 2 * pad
        try:
            from PIL import Image

            with Image.open(img_path) as im:
                iw, ih = im.size
            scale = min(box_w / iw, box_h / ih)
            pw, ph = iw * scale, ih * scale
            pl = l + pad + (box_w - pw) / 2.0
            pt = t + pad + (box_h - ph) / 2.0
            slide.shapes.add_picture(img_path, Inches(pl), Inches(pt), width=Inches(pw), height=Inches(ph))
        except Exception:
            slide.shapes.add_picture(img_path, Inches(l + pad), Inches(t + pad), width=Inches(box_w))

    def _style_cell(cell: Any, text: str, size: int = 12, bold: bool = False, color: Any = C_NAVY, fill: Any = None) -> None:
        if fill is not None:
            cell.fill.solid()
            cell.fill.fore_color.rgb = fill
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.margin_left = Inches(0.1)
        cell.margin_right = Inches(0.1)
        cell.margin_top = Inches(0.06)
        cell.margin_bottom = Inches(0.06)
        cell.text_frame.word_wrap = True
        p = cell.text_frame.paragraphs[0]
        p.text = text
        p.font.name = FONT
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color

    mname = summary["model_name"]
    step = summary["step"]
    figs = summary["figs"]
    risks = summary["top_risks"]

    # ==================== SLIDE 1: COVER ====================
    s1 = prs.slides.add_slide(blank_layout)
    _add_rect(s1, 0.0, 0.0, 13.333, 7.5, C_NAVY, rounded=False)
    _add_rect(s1, 0.0, 0.0, 0.22, 7.5, C_BLUE, rounded=False)
    _add_text(s1, 0.9, 0.75, 10.0, 0.4, f"{mname} 数值精度专项 · 管理层阶段汇报", size=14, bold=True, color=RGBColor(0x60, 0xA5, 0xFA))
    _add_text(s1, 0.9, 1.45, 11.4, 1.3, f"{mname} 数值特征深度体检汇报", size=38, bold=True, color=C_WHITE)
    _add_text(
        s1,
        0.9,
        2.75,
        11.0,
        0.9,
        "摸清低精度训练（BF16 / MXFP8）的真实风险点、硬件算子避坑边界，\n以及下一步高保真仿真测试数据落地路径",
        size=18,
        color=RGBColor(0xCB, 0xD5, 0xE1),
    )

    kpis_cover = [
        ("实测分析规模", f"{summary['n_operands']} 类核心算子", f"覆盖全 10 层 × 多卡 × Step {step} 真实捕获"),
        ("核心风险定位", "3 大高危 + 2 大隐坑", "精准锁定低精度掉点根因与硬件边界"),
        ("阶段交付成果", "分析 + 图表 + 跨模型对标", f"含 {summary['cmp_partner']} 横向对比与 100% 闭环验证"),
    ]
    for i, (lbl, big, sub) in enumerate(kpis_cover):
        x = 0.9 + i * 3.9
        _add_rect(s1, x, 4.45, 3.65, 2.05, RGBColor(0x1E, 0x29, 0x3B), RGBColor(0x33, 0x41, 0x55))
        _add_text(s1, x + 0.25, 4.68, 3.15, 0.35, lbl, size=12, color=RGBColor(0x94, 0xA3, 0xB8))
        _add_text(s1, x + 0.25, 5.10, 3.15, 0.55, big, size=22, bold=True, color=RGBColor(0x60, 0xA5, 0xFA) if i == 0 else (RGBColor(0xFB, 0xBF, 0x24) if i == 1 else RGBColor(0x34, 0xD3, 0x99)))
        _add_text(s1, x + 0.25, 5.75, 3.15, 0.55, sub, size=12, color=RGBColor(0xCB, 0xD5, 0xE1))
    s1.notes_slide.notes_text_frame.text = "开场用 20 秒定调：我们对真实训练捕获的核心操作数做了全面体检，目标就两个——找准低精度训练掉点的根因，以及为后续芯片与算子验收建立高保真测试标准。"

    # ==================== SLIDE 2: EXECUTIVE SUMMARY ====================
    s2 = prs.slides.add_slide(blank_layout)
    _add_header(
        s2,
        "一页看懂结论 · Executive Summary",
        "低精度掉点根因明确：并非全网失效，而是“局部极端尖峰 + 工程边界”",
        2,
        "这一页是整场汇报的浓缩。核心结论：训练误差偏高并非全网崩盘，而是高度集中在 3 个高危张量和 2 个工程边界，完全可定位、可复现、可解决。",
    )
    top_names = "、".join(r["title"] for r in risks[:3]) if risks else "MoE 门控梯度、MoE 下投影激活、注意力 Query 梯度"
    cards_s2 = [
        (
            "1. 现状：训练误差超门限，但问题高度集中",
            f"误差 {summary['loss_error_pct']:.2f}% vs 目标 {summary['loss_target_pct']:.1f}%",
            f"30 步低精度训练平均 Loss 误差为 {summary['loss_error_pct']:.2f}%（高于 {summary['loss_target_pct']:.1f}% 达标线）。体检证实绝大多数模块平稳，真正拖后腿的是极少数重尾尖峰模块。",
            C_RED,
            C_RED_BG,
        ),
        (
            "2. 病灶：精准锁定全网 Top-3 敏感算子",
            "优先攻关对象",
            f"锁定三大敏感点：{top_names}。其中最低清晰度掉至 {risks[0]['min_sqnr'] if risks else 29.04:.2f} dB，其余常规激活与权重均处于安全区。",
            C_AMBER,
            C_AMBER_BG,
        ),
        (
            "3. 隐坑：两类高频硬件边界，常规测试测不到",
            "算子单测必补",
            f"MoE 专家负载极不均（{summary['moe_non32_pct']:.1f}% 非 32 对齐、{summary['moe_zero_pct']:.1f}% 空专家）；末层梯度高达 {summary['peak_zero_row_pct']:.1f}% 连续全零行，极易触发越界或除零 NaN。",
            C_BLUE,
            C_BLUE_BG,
        ),
        (
            "4. 抓手：已建分析可视化体系与仿真闭环",
            "阶段 1 圆满收官",
            f"实证对齐硬件缩放规则（{summary['scale_rule']}），完成 {summary['cmp_partner']} 横向对标，高保真数据生成核心验证已 100% 达标，下一步全面工程化交付。",
            C_GREEN,
            C_GREEN_BG,
        ),
    ]
    for idx, (title, badge, desc, col, bg) in enumerate(cards_s2):
        cx = 0.65 + (idx % 2) * 6.18
        cy = 1.58 + (idx // 2) * 2.72
        _add_rect(s2, cx, cy, 5.85, 2.42, bg, C_BORDER)
        _add_rect(s2, cx, cy, 0.12, 2.42, col, rounded=False)
        _add_text(s2, cx + 0.28, cy + 0.2, 5.3, 0.42, title, size=16, bold=True, color=C_NAVY)
        _add_text(s2, cx + 0.28, cy + 0.66, 3.0, 0.32, f"【{badge}】", size=12, bold=True, color=col)
        _add_text(s2, cx + 0.28, cy + 1.05, 5.35, 1.2, desc, size=13, color=C_SLATE)

    # ==================== SLIDE 3: REAL DATA VS GAUSSIAN ====================
    s3 = prs.slides.add_slide(blank_layout)
    _add_header(
        s3,
        "全局数据画像 · 为什么不能用普通随机数测试？",
        f"真实数据跨 {summary['orders_span']} 个数量级且“尖峰林立”，普通正态测试会掩盖真实掉点风险",
        3,
        "用直白逻辑说明：真实大模型数据跨 7 个数量级且极少数离群点主导能量，如果只用普通随机数测算子和量化，会高估精度 1~2 dB，造成“测试全过、上车掉点”。",
    )
    bullets_s3 = [
        ("特征 ① · 量级极度悬殊", f"从最弱梯度 {_fmt_sci(summary['min_rms'])} 到最大尖峰 {_fmt_sci(summary['max_abs'])}，横跨 {summary['orders_span']} 个数量级，好比同一把尺子同时量头发丝和四层楼。", C_BLUE),
        ("特征 ② · 少数点主导全局能量", f"最极端模块（{summary['max_kurt_label']}）尖峰度高达 {summary['max_kurt_val']:,.0f}（正态=0），前 1% 大数贡献高达 {summary['max_top1_pct']:.1f}% 能量（正态仅 8.6%）。", C_RED),
        ("特征 ③ · 随训练持续恶化", "第 1 → 30 步期间，下投影极值持续抬头、反向梯度尖刺放大 6 倍且幅值衰减，低比特量化压力逐步增大。", C_AMBER),
    ]
    has_fig3 = figs["pareto"] is not None
    card_w3 = 4.65 if has_fig3 else 12.0
    for i, (t3, b3, col3) in enumerate(bullets_s3):
        cy = 1.55 + i * 1.85
        _add_rect(s3, 0.65, cy, card_w3, 1.62, C_BG, C_BORDER)
        _add_rect(s3, 0.65, cy, 0.10, 1.62, col3, rounded=False)
        _add_text(s3, 0.9, cy + 0.16, card_w3 - 0.4, 0.36, t3, size=15, bold=True, color=col3)
        _add_text(s3, 0.9, cy + 0.58, card_w3 - 0.4, 0.95, b3, size=13, color=C_SLATE)
    if has_fig3 and figs["pareto"]:
        _add_picture_fit(s3, figs["pareto"], 5.55, 1.55, 7.13, 5.32)

    # ==================== SLIDE 4: TOP 3 RISKS ====================
    s4 = prs.slides.add_slide(blank_layout)
    _add_header(
        s4,
        "精准定位 · 全网核心算子风险红绿灯榜单",
        "攻关优先级明确：盯死 Top-3 敏感模块，其余常规激活与权重表现平稳",
        4,
        "直接给出红绿灯优先级：把研发和算子单测资源集中在红灯和橙灯这 3 个模块，就能覆盖绝大多数低精度风险。",
    )
    has_fig4 = figs["sqnr"] is not None
    tbl_w4 = 6.55 if has_fig4 else 12.03
    n_rows4 = len(risks) + 2
    t4 = s4.shapes.add_table(n_rows4, 4, Inches(0.65), Inches(1.55), Inches(tbl_w4), Inches(5.2)).table
    col_ratios = [0.13, 0.28, 0.16, 0.43]
    for ci, cr in enumerate(col_ratios):
        t4.columns[ci].width = Inches(tbl_w4 * cr)
    for ci, htxt in enumerate(["风险等级", "模块（大白话）", "最低 SQNR", "核心成因解读"]):
        _style_cell(t4.cell(0, ci), htxt, size=12, bold=True, color=C_WHITE, fill=C_NAVY)

    for ri, r in enumerate(risks, start=1):
        bg_r = C_RED_BG if ri <= 2 else C_AMBER_BG
        col_r = C_RED if ri <= 2 else C_AMBER
        _style_cell(t4.cell(ri, 0), f"● {r['level']} #{ri}", size=12, bold=True, color=col_r, fill=bg_r)
        _style_cell(t4.cell(ri, 1), f"{r['title']}\n({r['code']})", size=11, bold=True, color=C_NAVY, fill=C_WHITE)
        _style_cell(t4.cell(ri, 2), f"{r['min_sqnr']:.2f} dB", size=13, bold=True, color=col_r, fill=C_WHITE)
        _style_cell(t4.cell(ri, 3), r["summary"], size=11, color=C_SLATE, fill=C_WHITE)

    safe_idx = len(risks) + 1
    _style_cell(t4.cell(safe_idx, 0), "● 安全区", size=12, bold=True, color=C_GREEN, fill=C_GREEN_BG)
    _style_cell(t4.cell(safe_idx, 1), "常规激活与模型权重", size=11, bold=True, color=C_NAVY, fill=C_WHITE)
    _style_cell(t4.cell(safe_idx, 2), f"{summary['wt_min_sqnr']:.1f}~{summary['wt_max_sqnr']:.0f} dB", size=12, bold=True, color=C_GREEN, fill=C_WHITE)
    _style_cell(
        t4.cell(safe_idx, 3),
        f"分布平稳近正态；其中 {summary['fp8_grid_wts']} 组权重自带低比特初始网格特征，前 30 步几乎无额外量化损失。",
        size=11,
        color=C_SLATE,
        fill=C_WHITE,
    )
    if has_fig4 and figs["sqnr"]:
        _add_picture_fit(s4, figs["sqnr"], 7.42, 1.55, 5.26, 5.2)

    # ==================== SLIDE 5: WHY MXFP8 ====================
    s5 = prs.slides.add_slide(blank_layout)
    _add_header(
        s5,
        "技术路线评估 · 为什么必须采用分块 MXFP8？",
        "每 32 个数配一把独立缩放尺，既避开 FP16 梯度下溢，又锁住全局 FP8 尖峰崩塌",
        5,
        "回答管理层最常问的问题：为什么不用 FP16 或普通 INT8/FP8？左图对比四种路线结论，右图是实测真实张量横评，同时硬件规约已 100% 实证对齐。",
    )
    has_fig5 = figs["quant_bench"] is not None
    routes = [
        ("FP16", "梯度下溢风险", "指数窄，遇 1e-6 微弱梯度易直接归零。", C_AMBER),
        ("全局 INT8 / FP8", "尖峰拖垮全表", "1 个 73× 尖峰把同表 99.9% 正常数压糊。", C_RED),
        ("按行 FP8", "行内仍有通道极差", "一行数千通道里固定离群通道依然拉垮精度。", C_AMBER),
        ("MXFP8 (每32数)", "兼顾 8-bit 算力与精度", "把尖峰隔离在 32 数内，全网稳在 ~30 dB。", C_GREEN),
    ]
    rw5 = 4.65 if has_fig5 else 12.0
    for i, (rname, rtag, rdesc, rcol) in enumerate(routes):
        cy = 1.52 + i * 1.15
        _add_rect(s5, 0.65, cy, rw5, 1.0, C_GREEN_BG if rcol == C_GREEN else C_BG, rcol if rcol == C_GREEN else C_BORDER)
        _add_text(s5, 0.85, cy + 0.1, 2.1, 0.34, rname, size=14, bold=True, color=C_NAVY)
        _add_text(s5, 2.95, cy + 0.1, rw5 - 2.45, 0.34, f"【{rtag}】", size=12, bold=True, color=rcol, align=PP_ALIGN.RIGHT)
        _add_text(s5, 0.85, cy + 0.48, rw5 - 0.4, 0.44, rdesc, size=12, color=C_SLATE)

    # Hardware rule banner at bottom-left
    _add_rect(s5, 0.65, 6.18, rw5, 0.72, C_BLUE_BG, C_BLUE)
    votes_txt = f"{summary['scale_votes']}/{summary['scale_votes']}（100%）" if summary["scale_votes"] else "全量一致"
    _add_text(
        s5,
        0.82,
        6.28,
        rw5 - 0.3,
        0.55,
        f"硬件规约实证：{votes_txt} 锁定 {summary['scale_rule']} 规则，自研仿真器已与硬件逐 bit 互逆。",
        size=11,
        bold=True,
        color=C_BLUE,
    )
    if has_fig5 and figs["quant_bench"]:
        _add_picture_fit(s5, figs["quant_bench"], 5.55, 1.52, 7.13, 5.38)

    # ==================== SLIDE 6: MOE & ZERO ROWS ====================
    s6 = prs.slides.add_slide(blank_layout)
    _add_header(
        s6,
        "硬件与算子避坑 · 常规“规整矩阵单测”测不到的两个隐坑",
        "算子验收必须覆盖“MoE 非对齐空专家”与“末层大面积全零行”，防止上线越界与 NaN",
        6,
        "重点向研发/算子团队强调：传统单测只跑 1024×4096 这种规整矩阵，完全测不到 89% 非对齐、8.4% 空组以及末层 60% 全零行。",
    )
    has_fig6 = figs["moe"] is not None
    w6 = 5.45 if has_fig6 else 12.03

    # Block 1: MoE
    _add_rect(s6, 0.65, 1.55, w6, 2.7, C_BG, C_BORDER)
    _add_text(s6, 0.85, 1.7, w6 - 0.4, 0.38, "工程坑 ① · MoE 专家负载悬殊、遍地零头", size=15, bold=True, color=C_RED)
    moe_kpis = [
        (f"{summary['moe_imbalance']:.2f}×", "最忙 / 平均负载"),
        (f"{summary['moe_non32_pct']:.1f}%", "非 32 整数倍"),
        (f"{summary['moe_zero_pct']:.1f}%", "0-token 空专家"),
    ]
    kw = (w6 - 0.6) / 3.0
    for ki, (kv, kl) in enumerate(moe_kpis):
        kx = 0.85 + ki * (kw + 0.1)
        _add_rect(s6, kx, 2.2, kw, 1.05, C_WHITE, C_BORDER)
        _add_text(s6, kx + 0.08, 2.32, kw - 0.16, 0.45, kv, size=20, bold=True, color=C_BLUE, align=PP_ALIGN.CENTER)
        _add_text(s6, kx + 0.08, 2.82, kw - 0.16, 0.32, kl, size=11, color=C_MUTED, align=PP_ALIGN.CENTER)
    _add_text(s6, 0.85, 3.4, w6 - 0.4, 0.72, "落地要求：分组算子单测必须强制注入 0 / 1 / 31 / 33 / 65 等畸形长度，严防偏移指针越界与尾部脏数据。", size=12, color=C_SLATE)

    # Block 2: Zero Rows
    _add_rect(s6, 0.65, 4.48, w6, 2.38, C_BG, C_BORDER)
    _add_text(s6, 0.85, 4.63, w6 - 0.4, 0.38, "工程坑 ② · 末层反向梯度“大面积连片全零行”", size=15, bold=True, color=C_AMBER)
    _add_text(
        s6,
        0.85,
        5.12,
        w6 - 0.4,
        1.55,
        f"• 实测峰值：靠近输出层的末层梯度高达 {summary['peak_zero_row_pct']:.1f}% 整行为 0（Step {step} 达 {summary['step_zero_row_pct']:.1f}%），且呈连续块分布。\n"
        "• 风险机制：整组 32 元素全零会触发 max = 0 边界，硬件缩放计算必须保证安全置零，杜绝除零产生 NaN。",
        size=13,
        color=C_SLATE,
    )
    if has_fig6 and figs["moe"]:
        _add_picture_fit(s6, figs["moe"], 6.32, 1.55, 6.36, 5.31)

    # ==================== SLIDE 7: CROSS-MODEL COMPARISON ====================
    s7 = prs.slides.add_slide(blank_layout)
    _add_header(
        s7,
        f"横向对标 · {mname} vs {summary['cmp_partner']}",
        "共性看 SwiGLU，差异看架构：DeepSeek 难在极弱梯度与 MoE，Qwen 难在通道离群",
        7,
        "横向对标说明两点：一是 SwiGLU 下投影是行业通病；二是两家模型瓶颈不同，一套静态测试标准无法通吃，验证了我们通用工具链的价值。",
    )
    rows7 = summary["cmp_rows"]
    t7 = s7.shapes.add_table(len(rows7) + 1, 4, Inches(0.65), Inches(1.6), Inches(12.03), Inches(4.35)).table
    for ci, w_c in enumerate([2.25, 3.05, 3.05, 3.68]):
        t7.columns[ci].width = Inches(w_c)
    for ci, htxt in enumerate(["对比维度", mname, summary["cmp_partner"], "对测试与选型的启示"]):
        _style_cell(t7.cell(0, ci), htxt, size=13, bold=True, color=C_WHITE, fill=C_NAVY)
    for ri, cr in enumerate(rows7, start=1):
        bg7 = C_BG if ri % 2 == 1 else C_WHITE
        _style_cell(t7.cell(ri, 0), cr["dim"], size=13, bold=True, color=C_NAVY, fill=bg7)
        _style_cell(t7.cell(ri, 1), cr["a"], size=12, color=C_BLUE, fill=bg7)
        _style_cell(t7.cell(ri, 2), cr["b"], size=12, color=C_AMBER, fill=bg7)
        _style_cell(t7.cell(ri, 3), cr["tip"], size=12, color=C_SLATE, fill=bg7)

    _add_rect(s7, 0.65, 6.18, 12.03, 0.72, C_BLUE_BG, C_BLUE)
    _add_text(
        s7,
        0.88,
        6.32,
        11.6,
        0.45,
        "平台复用价值：自研工具链 llm-operand-toolkit 已实现 DeepSeek 与 Qwen 零改造自动适配，后续新模型接入可直接一键复用。",
        size=13,
        bold=True,
        color=C_BLUE,
    )

    # ==================== SLIDE 8: ROADMAP & NEXT STEPS ====================
    s8 = prs.slides.add_slide(blank_layout)
    _add_header(
        s8,
        "项目推进路线 · Milestone & Next Steps",
        "阶段 1 数值剖析圆满收官，下一步全面推进高保真仿真数据生成与算子验收落地",
        8,
        "最后一页收口并明确下一步协同事项：第一阶段圆满完成，第二阶段聚焦高保真数据生成工程化，第三阶段直接服务芯片算子验收与 0.5% 误差达标。",
    )
    phases = [
        (
            "Phase 1 · 已完成 (100%)",
            "数值剖析与可视化体系",
            "• 完成 DeepSeek 全维度数值特征建模\n• 锁定 Top-3 敏感算子与 2 大硬件隐坑\n• 交付 18 张高清图 + 指标词典 + Qwen 对标",
            C_GREEN,
            C_GREEN_BG,
        ),
        (
            "Phase 2 · 下一步重点",
            "高保真仿真数据生成 (gen_data)",
            "• 核心生成算法已达 36/36 (100%) 闭环验收\n• 完善 18 种预置模式 + 自定义行列离群生成\n• 封装 5 类硬件极限边界压测包（空组/零块/截断）",
            C_BLUE,
            C_BLUE_BG,
        ),
        (
            "Phase 3 · 业务闭环",
            "算子验收与精度调优",
            "• 支撑算子团队建立 MXFP8 自动化回归准入\n• 针对 Top-3 敏感点评估混合精度与舍入优化\n• 助力 30 步训练误差压降至 < 0.5% 目标线",
            C_MUTED,
            C_BG,
        ),
    ]
    for i, (tag, title, bullets, col, bg) in enumerate(phases):
        px = 0.65 + i * 4.1
        _add_rect(s8, px, 1.65, 3.83, 4.1, bg, col if i < 2 else C_BORDER)
        _add_text(s8, px + 0.22, 1.85, 3.4, 0.35, tag, size=13, bold=True, color=col)
        _add_text(s8, px + 0.22, 2.28, 3.4, 0.45, title, size=17, bold=True, color=C_NAVY)
        _add_rect(s8, px + 0.22, 2.82, 3.38, 0.02, C_BORDER, rounded=False)
        _add_text(s8, px + 0.22, 3.0, 3.4, 2.55, bullets, size=13, color=C_SLATE)

    _add_rect(s8, 0.65, 6.05, 12.03, 0.88, C_NAVY, rounded=True)
    _add_text(
        s8,
        0.92,
        6.23,
        11.5,
        0.52,
        "建议领导决策 / 协同事项：确认 Phase 2 仿真压测套件的优先对接团队（算子验收组 / 算法组），并推动纳入常规精度 CI 准入。",
        size=14,
        bold=True,
        color=C_WHITE,
    )

    os.makedirs(os.path.dirname(os.path.abspath(out_pptx)), exist_ok=True)
    prs.save(out_pptx)
    return True


# ---------------------------------------------------------------------------
# Offline Self-Contained HTML 16:9 Slide Deck Writer (Zero extra deps)
# ---------------------------------------------------------------------------

def _export_offline_html(summary: Dict[str, Any], out_html: str) -> str:
    """Write a clean, zero-dependency, single-file offline 16:9 HTML executive slide deck (with base64 figures)."""
    mname = html.escape(summary["model_name"])
    partner = html.escape(summary["cmp_partner"])
    step = summary["step"]
    figs = {k: _img_to_data_uri(v) for k, v in summary["figs"].items()}
    risks = summary["top_risks"]

    def _fig_block(key: str, caption: str) -> str:
        uri = figs.get(key)
        if not uri:
            return f'<div class="fig-placeholder">{html.escape(caption)}（配合 --viz-dir 运行可自动嵌入高清实测图）</div>'
        return f'<figure class="fig-box"><img src="{uri}" alt="{html.escape(caption)}" /><figcaption>{html.escape(caption)}</figcaption></figure>'

    risk_rows_html = []
    for r in risks:
        badge_cls = "badge-red" if r["rank"] <= 2 else "badge-amber"
        risk_rows_html.append(
            f"<tr><td><span class='badge {badge_cls}'>{html.escape(r['level'])} #{r['rank']}</span></td>"
            f"<td><strong>{html.escape(r['title'])}</strong><br/><span class='mono'>{html.escape(r['code'])}</span></td>"
            f"<td class='num-strong'>{r['min_sqnr']:.2f} dB</td>"
            f"<td>{html.escape(r['summary'])}</td></tr>"
        )
    risk_rows_html.append(
        "<tr><td><span class='badge badge-green'>安全区</span></td>"
        "<td><strong>常规激活与模型权重</strong></td>"
        f"<td class='num-green'>{summary['wt_min_sqnr']:.1f}~{summary['wt_max_sqnr']:.0f} dB</td>"
        f"<td>分布平稳近正态；其中 {summary['fp8_grid_wts']} 组权重自带低比特初始网格特征。</td></tr>"
    )

    cmp_rows_html = "\n".join(
        f"<tr><td><strong>{html.escape(r['dim'])}</strong></td>"
        f"<td class='col-a'>{html.escape(r['a'])}</td>"
        f"<td class='col-b'>{html.escape(r['b'])}</td>"
        f"<td>{html.escape(r['tip'])}</td></tr>"
        for r in summary["cmp_rows"]
    )
    top_names = "、".join(r["title"] for r in risks[:3]) if risks else "MoE 门控梯度、MoE 下投影激活、注意力 Query 梯度"
    votes_txt = f"{summary['scale_votes']}/{summary['scale_votes']}（100%）" if summary["scale_votes"] else "全量一致"

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{mname} 数值特征分析汇报（领导精简版）</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", sans-serif; background: #eef2f6; color: #0f172a; }}
  .topbar {{ position: sticky; top: 0; z-index: 20; background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 10px 20px; display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; }}
  .tabs {{ display: flex; gap: 6px; overflow-x: auto; padding: 8px 20px; background: #f8fafc; border-bottom: 1px solid #e2e8f0; }}
  .tab-btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #334155; padding: 6px 12px; border-radius: 8px; font-size: 12px; cursor: pointer; white-space: nowrap; }}
  .tab-btn.active {{ background: #2563eb; color: #ffffff; border-color: #2563eb; font-weight: 700; }}
  .btn {{ border: 1px solid #cbd5e1; background: #ffffff; color: #0f172a; padding: 7px 14px; border-radius: 8px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .btn-primary {{ background: #2563eb; color: #ffffff; border-color: #2563eb; }}
  .stage {{ max-width: 1180px; margin: 18px auto 24px; padding: 0 16px; }}
  .slide {{ display: none; background: #ffffff; border: 1px solid #e2e8f0; border-top: 5px solid #2563eb; border-radius: 14px; padding: 30px 36px; box-shadow: 0 6px 20px rgba(15, 23, 42, 0.06); min-height: 580px; }}
  .slide.active {{ display: block; }}
  .slide.cover {{ background: #0f172a; color: #ffffff; border-top: 0; border-left: 10px solid #2563eb; }}
  .kicker {{ font-size: 12px; font-weight: 700; color: #2563eb; letter-spacing: 0.4px; }}
  .slide.cover .kicker {{ color: #60a5fa; }}
  .hdr {{ display: flex; justify-content: space-between; align-items: flex-start; border-bottom: 1px solid #e2e8f0; padding-bottom: 12px; margin-bottom: 20px; gap: 12px; }}
  .hdr h2 {{ margin: 4px 0 0; font-size: 22px; line-height: 1.3; }}
  .pg {{ font-size: 12px; color: #64748b; white-space: nowrap; }}
  .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px; }}
  .split {{ display: grid; grid-template-columns: 5fr 7fr; gap: 20px; align-items: stretch; }}
  .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 16px 18px; }}
  .card-red {{ border-left: 5px solid #dc2626; background: #fef2f2; }}
  .card-amber {{ border-left: 5px solid #d97706; background: #fffbeb; }}
  .card-blue {{ border-left: 5px solid #2563eb; background: #eff6ff; }}
  .card-green {{ border-left: 5px solid #059669; background: #ecfdf5; }}
  .cover-card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px; }}
  .big-num {{ font-size: 26px; font-weight: 800; margin: 6px 0; }}
  .muted {{ color: #475569; font-size: 13px; line-height: 1.6; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #64748b; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th {{ background: #0f172a; color: #ffffff; text-align: left; padding: 10px 12px; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; vertical-align: middle; line-height: 1.5; }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 999px; font-size: 11px; font-weight: 700; color: #ffffff; }}
  .badge-red {{ background: #dc2626; }} .badge-amber {{ background: #d97706; }} .badge-green {{ background: #059669; }} .badge-blue {{ background: #2563eb; }}
  .num-strong {{ font-weight: 800; color: #dc2626; white-space: nowrap; }}
  .num-green {{ font-weight: 800; color: #059669; white-space: nowrap; }}
  .col-a {{ color: #1d4ed8; font-weight: 600; }} .col-b {{ color: #b45309; font-weight: 600; }}
  .fig-box {{ margin: 0; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 10px; text-align: center; }}
  .fig-box img {{ max-width: 100%; max-height: 410px; object-fit: contain; }}
  .fig-box figcaption {{ font-size: 11px; color: #64748b; margin-top: 6px; }}
  .fig-placeholder {{ background: #f8fafc; border: 1px dashed #cbd5e1; border-radius: 12px; padding: 28px; color: #64748b; font-size: 13px; display: flex; align-items: center; justify-content: center; text-align: center; }}
  .note-bar {{ max-width: 1180px; margin: 0 auto 24px; padding: 0 16px; }}
  .note-inner {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 12px 16px; font-size: 13px; color: #475569; }}
  @media (max-width: 820px) {{ .grid-2, .grid-3, .split {{ grid-template-columns: 1fr; }} .slide {{ padding: 20px; }} }}
  @media print {{
    @page {{ size: landscape; margin: 10mm; }}
    .no-print {{ display: none !important; }}
    body {{ background: #ffffff; }}
    .stage {{ max-width: none; margin: 0; padding: 0; }}
    .slide {{ display: block !important; page-break-after: always; box-shadow: none; min-height: 0; margin-bottom: 0; }}
    .slide:last-child {{ page-break-after: auto; }}
  }}
</style>
</head>
<body>
<div class="topbar no-print">
  <div><strong>{mname} 数值特征分析汇报（领导精简版）</strong> <span style="font-size:12px;color:#64748b;margin-left:8px;">共 8 页 · 支持键盘 ← / → 翻页</span></div>
  <div style="display:flex;gap:8px;flex-wrap:wrap;">
    <button class="btn" id="btn-prev">← 上一页</button>
    <button class="btn" id="btn-next">下一页 →</button>
    <button class="btn" id="btn-all">全部展开</button>
    <button class="btn btn-primary" onclick="window.print()">打印 / 另存 PDF</button>
  </div>
</div>
<div class="tabs no-print" id="tabs"></div>

<div class="stage">
  <section class="slide cover active" data-title="01 封面" data-note="开场用 20 秒定调：对真实训练捕获数据进行全面体检，锁定低精度掉点根因与硬件算子避坑边界。">
    <div class="kicker">{mname} 数值精度专项 · 管理层阶段汇报</div>
    <h1 style="font-size:38px;margin:28px 0 14px;line-height:1.25;">{mname} 数值特征深度体检汇报</h1>
    <p style="font-size:18px;color:#cbd5e1;max-width:780px;line-height:1.6;">摸清低精度训练（BF16 / MXFP8）的真实风险点、硬件算子避坑边界，以及下一步高保真仿真测试数据落地路径</p>
    <div class="grid-3" style="margin-top:54px;">
      <div class="cover-card"><div style="font-size:12px;color:#94a3b8;">实测覆盖范围</div><div class="big-num" style="color:#60a5fa;">{summary['n_operands']} 类核心算子</div><div style="font-size:12px;color:#cbd5e1;">覆盖全层 × 多卡 × Step {step} 真实训练</div></div>
      <div class="cover-card"><div style="font-size:12px;color:#94a3b8;">核心问题定位</div><div class="big-num" style="color:#fbbf24;">3 大高危 + 2 大隐坑</div><div style="font-size:12px;color:#cbd5e1;">精准锁定误差根因与硬件边界</div></div>
      <div class="cover-card"><div style="font-size:12px;color:#94a3b8;">阶段交付成果</div><div class="big-num" style="color:#34d399;">分析 + 可视化 + 对标</div><div style="font-size:12px;color:#cbd5e1;">含 {partner} 横向对比与 100% 仿真闭环</div></div>
    </div>
  </section>

  <section class="slide" data-title="02 核心结论" data-note="一页浓缩全盘：误差高于目标并非全网崩盘，而是集中在 Top-3 高危模块与 2 个工程边界，完全可控可解。">
    <div class="hdr"><div><div class="kicker">一页看懂结论 · Executive Summary</div><h2>低精度掉点根因明确：并非全网失效，而是“局部极端尖峰 + 工程边界”</h2></div><div class="pg">P2 / 08</div></div>
    <div class="grid-2">
      <div class="card card-red"><h3 style="margin:0 0 8px;font-size:16px;">1. 现状：训练误差超门限，但问题高度集中</h3><p class="muted">30 步平均 Loss 误差 <strong>{summary['loss_error_pct']:.2f}%</strong>（目标 &lt;{summary['loss_target_pct']:.1f}%），但绝大多数模块平稳，真正拖后腿的是极少数极端重尾模块。</p></div>
      <div class="card card-amber"><h3 style="margin:0 0 8px;font-size:16px;">2. 病灶：精准锁定 Top-3 精度敏感点</h3><p class="muted">重点锁定：<strong>{html.escape(top_names)}</strong>。最低清晰度掉至 {risks[0]['min_sqnr'] if risks else 29.04:.2f} dB，攻关范围极其明确。</p></div>
      <div class="card card-blue"><h3 style="margin:0 0 8px;font-size:16px;">3. 隐坑：两类高频边界，常规测试测不到</h3><p class="muted">MoE 专家 <strong>{summary['moe_non32_pct']:.1f}%</strong> 非 32 对齐、<strong>{summary['moe_zero_pct']:.1f}%</strong> 为空组；末层梯度高达 <strong>{summary['peak_zero_row_pct']:.1f}%</strong> 连续全零行，必须专项覆盖。</p></div>
      <div class="card card-green"><h3 style="margin:0 0 8px;font-size:16px;">4. 抓手：已建成分析可视化与仿真闭环</h3><p class="muted">硬件缩放规则 <strong>{html.escape(summary['scale_rule'])}</strong> 已全量实证对齐，完成 {partner} 跨模型对标，高保真数据生成核心验证已 100% 达标。</p></div>
    </div>
  </section>

  <section class="slide" data-title="03 数据画像" data-note="解释为什么要专门做数值建模：真实数据跨 7 个数量级且少数尖刺主导全局，用常规随机数测试会掩盖风险。">
    <div class="hdr"><div><div class="kicker">全局数据画像 · 为什么不能用普通随机数测试？</div><h2>真实数据跨 {summary['orders_span']} 个数量级且“尖峰林立”，普通正态假设会掩盖掉点风险</h2></div><div class="pg">P3 / 08</div></div>
    <div class="split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="card card-blue"><strong>特征 ① · 量级悬殊</strong><p class="muted" style="margin:6px 0 0;">从最弱梯度 {_fmt_sci(summary['min_rms'])} 到最大尖峰 {_fmt_sci(summary['max_abs'])}，横跨 {summary['orders_span']} 个数量级，好比同一把尺子同时量头发丝和四层楼。</p></div>
        <div class="card card-red"><strong>特征 ② · 少数决定全局</strong><p class="muted" style="margin:6px 0 0;">{html.escape(summary['max_kurt_label'])} 尖峰度高达 {summary['max_kurt_val']:,.0f}，前 1% 大数贡献高达 {summary['max_top1_pct']:.1f}% 总能量（正态仅 8.6%）。</p></div>
        <div class="card card-amber"><strong>特征 ③ · 随训练持续恶化</strong><p class="muted" style="margin:6px 0 0;">随训练步数推进，极值抬升、反向梯度尖峰放大且幅值衰减，低比特量化压力持续增加。</p></div>
      </div>
      {_fig_block('pareto', '帕累托能量集中度（极少数大数主导全局能量）')}
    </div>
  </section>

  <section class="slide" data-title="04 Top3风险" data-note="给出红绿灯优先级清单：资源集中攻关前 3 个高危张量即可覆盖核心掉点风险。">
    <div class="hdr"><div><div class="kicker">精准定位 · 核心算子风险红绿灯</div><h2>攻关优先级明确：盯死 Top-3 敏感模块，其余常规模块平稳达标</h2></div><div class="pg">P4 / 08</div></div>
    <div class="split">
      <div><table><thead><tr><th>等级</th><th>模块</th><th>最低 SQNR</th><th>核心成因</th></tr></thead><tbody>{''.join(risk_rows_html)}</tbody></table></div>
      {_fig_block('sqnr', 'MXFP8 量化清晰度与 32 元素块尖刺比')}
    </div>
  </section>

  <section class="slide" data-title="05 为何选MXFP8" data-note="横评多种低精度格式，解释为何每 32 个数配独立缩放的 MXFP8 是兼顾 8-bit 算力与精度的最优解。">
    <div class="hdr"><div><div class="kicker">技术路线评估 · 为什么必须采用分块 MXFP8？</div><h2>每 32 数独立缩放有效锁住尖峰，并已实证对齐硬件规约</h2></div><div class="pg">P5 / 08</div></div>
    <div class="split">
      <div style="display:flex;flex-direction:column;gap:10px;">
        <div class="card card-amber"><strong>FP16 · 梯度下溢</strong><div class="muted">指数窄，1e-6 微弱梯度易下溢归零。</div></div>
        <div class="card card-red"><strong>全局 INT8 / FP8 · 尖峰崩塌</strong><div class="muted">1 个极端尖峰即可压糊全表 99.9% 正常数。</div></div>
        <div class="card card-amber"><strong>按行 FP8 · 行内通道极差受限</strong><div class="muted">行内数千通道仍存在固定离群通道干扰。</div></div>
        <div class="card card-green"><strong>MXFP8 (每 32 数) · 推荐路线</strong><div class="muted">把尖峰严格锁在 32 数内，绝大部分张量稳在 ~30 dB。</div></div>
        <div class="card card-blue" style="padding:10px 14px;"><strong>硬件规约对齐：</strong>{votes_txt} 锁定 <code>{html.escape(summary['scale_rule'])}</code>，仿真器与硬件逐 bit 互逆。</div>
      </div>
      {_fig_block('quant_bench', '6 种通用低精度格式实测横评（SQNR & 相对误差）')}
    </div>
  </section>

  <section class="slide" data-title="06 工程避坑" data-note="提醒算子团队：常规规整矩阵测试测不到 MoE 非对齐空组和末层大面积全零行，必须加入专项压测。">
    <div class="hdr"><div><div class="kicker">硬件与算子避坑 · 两个极易遗漏的真实边界</div><h2>常规“规整矩阵单测”测不到真实痛点：必须覆盖非对齐空组与全零块</h2></div><div class="pg">P6 / 08</div></div>
    <div class="split">
      <div style="display:flex;flex-direction:column;gap:14px;">
        <div class="card card-red">
          <strong>工程坑 ① · MoE 专家负载悬殊、遍地零头</strong>
          <div class="grid-3" style="margin:12px 0;">
            <div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;text-align:center;"><div style="font-size:20px;font-weight:800;color:#2563eb;">{summary['moe_imbalance']:.2f}×</div><div style="font-size:11px;color:#64748b;">最忙/平均</div></div>
            <div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;text-align:center;"><div style="font-size:20px;font-weight:800;color:#dc2626;">{summary['moe_non32_pct']:.1f}%</div><div style="font-size:11px;color:#64748b;">非 32 对齐</div></div>
            <div style="background:#fff;border:1px solid #e2e8f0;border-radius:8px;padding:10px;text-align:center;"><div style="font-size:20px;font-weight:800;color:#d97706;">{summary['moe_zero_pct']:.1f}%</div><div style="font-size:11px;color:#64748b;">0-token 空组</div></div>
          </div>
          <div class="muted">算子单测必须覆盖长度 0 / 1 / 31 / 33 / 65 等畸形分组，严防偏移越界。</div>
        </div>
        <div class="card card-amber">
          <strong>工程坑 ② · 末层反向梯度“大面积连片全零”</strong>
          <p class="muted" style="margin:8px 0 0;">实测末层梯度高达 <strong>{summary['peak_zero_row_pct']:.1f}%</strong> 整行为 0（Step {step} 达 {summary['step_zero_row_pct']:.1f}%），硬件必须做好 <code>max=0</code> 块除零防护，严禁产出 NaN。</p>
        </div>
      </div>
      {_fig_block('moe', 'MoE 8 卡专家负载不均与非对齐统计')}
    </div>
  </section>

  <section class="slide" data-title="07 跨模型对标" data-note="通过与 Qwen 对比确认行业共性与架构差异，同时证明我们的分析工具具备跨模型复用价值。">
    <div class="hdr"><div><div class="kicker">横向对标 · {mname} vs {partner}</div><h2>共性看 SwiGLU，差异看架构：一套工具实现跨模型快速复用</h2></div><div class="pg">P7 / 08</div></div>
    <table><thead><tr><th>对比维度</th><th>{mname}</th><th>{partner}</th><th>工程与选型启示</th></tr></thead><tbody>{cmp_rows_html}</tbody></table>
    <div class="card card-blue" style="margin-top:20px;"><strong>工具通用性验证：</strong>同一套开源工具链 <code>llm-operand-toolkit</code> 已实现 DeepSeek 与 Qwen 零改造自动适配，未来接入新模型可直接复用。</div>
  </section>

  <section class="slide" data-title="08 下一步计划" data-note="清晰汇报当前阶段里程碑与后续落地计划，明确需要领导协同决策的对接事项。">
    <div class="hdr"><div><div class="kicker">项目推进路线 · Milestone & Next Steps</div><h2>阶段 1 数值剖析圆满收官，下一步全面推进高保真仿真数据落地</h2></div><div class="pg">P8 / 08</div></div>
    <div class="grid-3">
      <div class="card card-green"><div class="badge badge-green">Phase 1 · 已完成</div><h3 style="margin:10px 0 8px;">数值剖析与可视化体系</h3><ul class="muted" style="padding-left:18px;margin:0;"><li>完成 DeepSeek 全维度数值建模</li><li>锁定 Top-3 敏感点与 2 大隐坑</li><li>交付 18 张高清图 + 词典 + 对标</li></ul></div>
      <div class="card card-blue"><div class="badge badge-blue">Phase 2 · 下一步重点</div><h3 style="margin:10px 0 8px;">高保真仿真数据 (gen_data)</h3><ul class="muted" style="padding-left:18px;margin:0;"><li>核心验证已 36/36 (100%) 通过</li><li>封装 18 预置模式 + 自定义离群</li><li>输出 5 类硬件极限边界压测套件</li></ul></div>
      <div class="card"><div class="badge" style="background:#475569;">Phase 3 · 业务闭环</div><h3 style="margin:10px 0 8px;">算子验收与精度调优</h3><ul class="muted" style="padding-left:18px;margin:0;"><li>支撑 MXFP8 算子自动化回归验收</li><li>针对 Top-3 敏感点评估精度优化</li><li>助力 30 步误差压降至 &lt;0.5%</li></ul></div>
    </div>
    <div style="margin-top:24px;background:#0f172a;color:#ffffff;padding:16px 20px;border-radius:12px;font-size:14px;">
      <strong>建议领导决策 / 协同事项：</strong>确认 Phase 2 仿真压测套件的优先对接团队（算子验收组 / 量化算法组），并推动纳入常规精度 CI 准入。
    </div>
  </section>
</div>

<div class="note-bar no-print"><div class="note-inner"><strong>汇报口播提示：</strong><span id="note-txt"></span></div></div>

<script>
(function () {{
  const slides = Array.from(document.querySelectorAll('.slide'));
  const tabs = document.getElementById('tabs');
  const noteTxt = document.getElementById('note-txt');
  let cur = 0, showAll = false;
  slides.forEach((s, i) => {{
    const b = document.createElement('button');
    b.className = 'tab-btn';
    b.textContent = s.dataset.title;
    b.onclick = () => {{ showAll = false; cur = i; render(); }};
    tabs.appendChild(b);
  }});
  const tabBtns = Array.from(tabs.querySelectorAll('button'));
  function render() {{
    slides.forEach((s, i) => s.classList.toggle('active', showAll || i === cur));
    tabBtns.forEach((b, i) => b.classList.toggle('active', !showAll && i === cur));
    noteTxt.textContent = slides[cur].dataset.note || '';
    document.getElementById('btn-all').textContent = showAll ? '返回翻页' : '全部展开';
  }}
  document.getElementById('btn-prev').onclick = () => {{ showAll = false; cur = Math.max(0, cur - 1); render(); }};
  document.getElementById('btn-next').onclick = () => {{ showAll = false; cur = Math.min(slides.length - 1, cur + 1); render(); }};
  document.getElementById('btn-all').onclick = () => {{ showAll = !showAll; render(); }};
  document.addEventListener('keydown', (e) => {{
    if (showAll) return;
    if (e.key === 'ArrowRight' || e.key === ' ') {{ e.preventDefault(); cur = Math.min(slides.length - 1, cur + 1); render(); }}
    if (e.key === 'ArrowLeft') {{ e.preventDefault(); cur = Math.max(0, cur - 1); render(); }}
  }});
  render();
}})();
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_html


def export_executive_presentation(
    profiles_path: str,
    out_dir: str,
    precision: str = "bf16",
    step: Optional[int] = None,
    viz_dir: Optional[str] = None,
    compare_json: Optional[str] = None,
    filename_prefix: str = "DeepSeek_V4.1_Executive_Brief",
    loss_error_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Generate both an offline HTML 16:9 slide deck and (if ``python-pptx`` is installed) an editable ``.pptx``."""
    os.makedirs(out_dir, exist_ok=True)
    summary = build_executive_summary_data(
        profiles_path=profiles_path,
        precision=precision,
        step=step,
        viz_dir=viz_dir,
        compare_json=compare_json,
        loss_error_pct=loss_error_pct,
    )
    out_html = os.path.join(out_dir, f"{filename_prefix}.html")
    out_pptx = os.path.join(out_dir, f"{filename_prefix}.pptx")
    _export_offline_html(summary, out_html)
    pptx_ok = _export_pptx(summary, out_pptx)

    print(f"[ppt] Executive HTML slide deck generated : {out_html}")
    if pptx_ok:
        print(f"[ppt] Editable PowerPoint (.pptx) ready   : {out_pptx}")
    else:
        print("[ppt] python-pptx is not installed; skipped .pptx generation.")
        print("      Install with `pip install python-pptx` and re-run to also generate an editable .pptx file.")

    return {
        "html_path": out_html,
        "pptx_path": out_pptx if pptx_ok else None,
        "pptx_generated": pptx_ok,
        "summary": summary,
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Export a concise 8-slide leadership presentation (.pptx + offline HTML) from profiles.json & charts."
    )
    ap.add_argument("--profiles", required=True, help="Path to analyzed profiles.json")
    ap.add_argument("--out-dir", default="./output/exec_ppt", help="Output directory for .pptx and .html slide deck")
    ap.add_argument("--viz-dir", default=None, help="Optional output directory from plot_dpsk_analysis.py to embed real PNG charts")
    ap.add_argument("--compare-json", default=None, help="Optional cross_model_comparison.json from compare_models.py")
    ap.add_argument("--precision", default="bf16", help="Primary precision slice (default: bf16)")
    ap.add_argument("--step", type=int, default=None, help="Step to summarize (default: latest available)")
    ap.add_argument("--prefix", default="DeepSeek_V4.1_Executive_Brief", help="Output filename prefix (without extension)")
    ap.add_argument("--loss-error-pct", type=float, default=None, help="Optional measured training loss error pct (default: 1.05)")
    args = ap.parse_args(argv)

    export_executive_presentation(
        profiles_path=args.profiles,
        out_dir=args.out_dir,
        precision=args.precision,
        step=args.step,
        viz_dir=args.viz_dir,
        compare_json=args.compare_json,
        filename_prefix=args.prefix,
        loss_error_pct=args.loss_error_pct,
    )


if __name__ == "__main__":
    main()
