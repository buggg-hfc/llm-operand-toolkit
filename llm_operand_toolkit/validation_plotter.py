"""Visual validation suite comparing Real LLM dumps vs Synthetic (`gen_data`) vs Naive Gaussian.

Generates 4 presentation-ready 300-DPI PNG figures + machine-readable JSON + offline HTML gallery:
  - ``V1_distribution_and_tail_fit.png``: Overlaid Log-PDF & Log-Log CCDF heavy-tail alignment (Real vs Syn vs Gaussian)
  - ``V2_2d_spatial_heatmap_fit.png``: Side-by-side 2D Max-Abs pooled heatmaps on shared color scale (Real vs Syn vs Gaussian)
  - ``V3_quant_and_block32_fit.png``: Bidirectional MXFP8 SQNR diagonal scatter, Block-32 CrestP99 bars, and E8M0 scale histograms
  - ``V4_three_matmul_e2e_fit.png``: End-to-end 3-MatMul (``Fwd`` / ``dgrad`` / ``wgrad``) MXFP8 output SQNR & Rel-L2 comparison
  - ``validation_fit_summary.json`` & ``validation_gallery.html``

Supports all 3 dump formats: DeepSeek-V4.1 (``dsv41``), Qwen2.5-3B (``ctlab_manifest``), and Kimi-K3 (``kimi_gmm``).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .visualizer import _save_fig, _setup_matplotlib, _txt, short_label

# ---------------------------------------------------------------------------
# Pure-Python record selection & summary helpers (testable without torch/mpl)
# ---------------------------------------------------------------------------


def _infer_model_name(db: Dict[str, Any], keys: Sequence[str], profiles_path: str = "") -> str:
    """Infer a clean display model name even for legacy profiles.json files missing top-level ``model_name``."""
    raw = str(db.get("model_name") or (db.get("meta") or {}).get("model_name") or "").strip()
    if raw and raw.upper() != "LLM":
        return raw
    probe = (" ".join(str(k) for k in list(keys)[:24]) + " " + str(profiles_path)).lower()
    if "attn.wq_a" in probe or "dsv41" in probe or "deepseek" in probe:
        return "DeepSeek-V4.1"
    if "kimi" in probe:
        return "Kimi-K3"
    if "qwen" in probe or "self_attn.q_proj" in probe:
        return "Qwen2.5"
    return raw or "LLM"


def select_validation_heroes(records: Sequence[Dict[str, Any]], max_n: int = 4) -> List[Dict[str, Any]]:
    """Select up to ``max_n`` diverse representative tensors (deduplicated by module+operand) for V1/V2 panels."""
    if not records:
        return []
    # Deduplicate (module, operand), preferring canonical forward / dgrad_and_wgrad / dgrad roles
    role_rank = {"forward": 0, "dgrad_and_wgrad": 0, "dgrad": 1, "wgrad": 2}
    best_by_pair: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records:
        pair = (str(rec["module"]), str(rec["operand"]))
        rk = role_rank.get(str(rec.get("role", "")), 9)
        if pair not in best_by_pair or rk < role_rank.get(str(best_by_pair[pair].get("role", "")), 9):
            best_by_pair[pair] = rec
    dedup = list(best_by_pair.values())
    if len(dedup) <= max_n:
        return dedup

    picked: List[Dict[str, Any]] = []
    used: set[Tuple[str, str]] = set()

    def _add(cand: Optional[Dict[str, Any]]) -> None:
        if cand is None or len(picked) >= max_n:
            return
        pair = (str(cand["module"]), str(cand["operand"]))
        if pair not in used:
            used.add(pair)
            picked.append(cand)

    acts = [r for r in dedup if r["operand"] == "activation"]
    grads = [r for r in dedup if r["operand"] == "activation_grad"]
    wts = [r for r in dedup if r["operand"] == "weights"]

    # 1. Hardest forward activation (lowest MXFP8 SQNR)
    if acts:
        _add(min(acts, key=lambda r: min(r["sqnr_r1"], r["sqnr_r2"])))
    # 2. Hardest backward gradient (lowest ax=-2 SQNR)
    if grads:
        _add(min(grads, key=lambda r: r["sqnr_r2"]))
    # 3. Second distinct forward activation (highest chan ratio or second hardest)
    if len(acts) >= 2:
        rem_acts = [r for r in acts if (r["module"], r["operand"]) not in used]
        if rem_acts:
            _add(max(rem_acts, key=lambda r: r.get("chan_r", 1.0)))
    # 4. Representative weight tensor
    if wts:
        _add(wts[0])
    # Fill remaining slots by lowest MXFP8 SQNR
    for r in sorted(dedup, key=lambda item: min(item["sqnr_r1"], item["sqnr_r2"])):
        _add(r)
        if len(picked) >= max_n:
            break
    return picked


def summarize_validation_fit(
    records: Sequence[Dict[str, Any]],
    matmul_records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute overall fidelity KPI summary from per-tensor and 3-MatMul validation records."""
    n = len(records)
    if n == 0:
        return {
            "num_tensors": 0,
            "pass_count": 0,
            "pass_rate_pct": 0.0,
            "mean_w1_rms": 0.0,
            "mean_dsqnr_neg1_db": 0.0,
            "mean_dsqnr_neg2_db": 0.0,
            "gauss_mean_dsqnr_neg1_db": 0.0,
            "gauss_mean_dsqnr_neg2_db": 0.0,
            "pattern_match_rate_pct": 0.0,
            "num_matmul_modules": len(matmul_records),
        }
    pass_cnt = sum(1 for r in records if r["status"] == "PASS")
    pat_match = sum(1 for r in records if r["pattern_r"] == r["pattern_s"])
    out: Dict[str, Any] = {
        "num_tensors": n,
        "pass_count": pass_cnt,
        "pass_rate_pct": round(pass_cnt / n * 100.0, 1),
        "mean_w1_rms": round(sum(r["w1_norm"] for r in records) / n, 4),
        "mean_dsqnr_neg1_db": round(sum(r["d_sqnr1"] for r in records) / n, 3),
        "mean_dsqnr_neg2_db": round(sum(r["d_sqnr2"] for r in records) / n, 3),
        "gauss_mean_dsqnr_neg1_db": round(sum(abs(r["sqnr_r1"] - r["sqnr_g1"]) for r in records) / n, 3),
        "gauss_mean_dsqnr_neg2_db": round(sum(abs(r["sqnr_r2"] - r["sqnr_g2"]) for r in records) / n, 3),
        "pattern_match_rate_pct": round(pat_match / n * 100.0, 1),
        "num_matmul_modules": len(matmul_records),
    }
    if matmul_records:
        nm = len(matmul_records)
        out["matmul_pass_count"] = sum(1 for m in matmul_records if m["status"] == "PASS")
        out["matmul_mean_dsqnr_fwd_db"] = round(sum(m["d_fwd"] for m in matmul_records) / nm, 3)
        out["matmul_mean_dsqnr_dgrad_db"] = round(sum(m["d_dgrad"] for m in matmul_records) / nm, 3)
        out["matmul_mean_dsqnr_wgrad_db"] = round(sum(m["d_wgrad"] for m in matmul_records) / nm, 3)
    return out


# ---------------------------------------------------------------------------
# PyTorch tensor curve & 2D tile extractors
# ---------------------------------------------------------------------------


def _sample_normalized_1d(x: Any, rms: float, max_n: int = 400_000) -> Any:
    """Return a 1D numpy float32 sample of ``x / rms`` (active finite elements) for fast PDF/CCDF plotting."""
    import numpy as np
    import torch

    flat = x.detach().float().reshape(-1)
    flat = flat[torch.isfinite(flat)]
    if flat.numel() > max_n:
        stride = max(1, flat.numel() // max_n)
        flat = flat[::stride]
    arr = flat.cpu().numpy().astype(np.float32)
    return arr / max(float(rms), 1e-12)


def _pool_2d_relative(x: Any, ref_med: Optional[float] = None, target_h: int = 64, target_w: int = 192) -> Tuple[Any, float]:
    """Max-Abs 2D pool ``x`` and compute ``log10(pooled / ref_med)`` (NaN where pooled==0)."""
    import numpy as np

    xf = x.detach().float()
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    elif xf.ndim >= 3:
        xf = xf[0] if xf.shape[0] <= 16 else xf.reshape(-1, xf.shape[-1])
    R, C = int(xf.shape[0]), int(xf.shape[1])
    abs_x = xf.abs()
    bh = max(1, R // target_h)
    bw = max(1, C // target_w)
    nh = max(1, R // bh)
    nw = max(1, C // bw)
    pooled = abs_x[: nh * bh, : nw * bw].reshape(nh, bh, nw, bw).amax(dim=(1, 3)).cpu().numpy().astype(np.float32)
    if ref_med is None:
        nz = pooled[pooled > 0]
        ref_med = float(np.median(nz)) if nz.size > 0 else 1e-12
    rel_log = np.full_like(pooled, np.nan, dtype=np.float32)
    pos = pooled > 0
    rel_log[pos] = np.log10(np.maximum(pooled[pos] / max(ref_med, 1e-12), 1e-4))
    return rel_log, ref_med


def _compute_log_pdf(vals: Any, lo: float, hi: float, bins: int = 90) -> Tuple[Any, Any]:
    import numpy as np

    clipped = vals[(vals >= lo) & (vals <= hi)]
    if clipped.size < 16:
        clipped = vals
    hist, edges = np.histogram(clipped, bins=bins, range=(lo, hi), density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, hist


def _compute_ccdf(abs_vals: Any, t_grid: Any) -> Any:
    import numpy as np

    s = np.sort(abs_vals)
    n = max(s.size, 1)
    idx = np.searchsorted(s, t_grid, side="right")
    return np.maximum((n - idx) / float(n), 1e-7)


# ---------------------------------------------------------------------------
# 4 High-DPI Figure Renderers
# ---------------------------------------------------------------------------


def _plot_v1_distribution_and_tail(
    heroes: Sequence[Dict[str, Any]],
    model_name: str,
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not heroes:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    n_rows = len(heroes)
    fig_h = max(4.4, 3.1 * n_rows + 1.35)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13.2, fig_h), squeeze=False)

    top_in = 0.98
    top_frac = 1.0 - (top_in / fig_h)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.07, top=top_frac, hspace=0.42, wspace=0.22)

    title_str = _txt(
        lang,
        f"{model_name} 生成拟合度（一）：1D 数值分布与极端长尾曲线（真实 vs 生成 vs 高斯基线）",
        f"{model_name} Fidelity (1/4): 1D Distribution & Extreme-Tail CCDF (Real vs Synthetic vs Gaussian)",
    )
    fig.suptitle(title_str, fontsize=13.5, fontweight="bold", y=1.0 - 0.28 / fig_h, color="#0f172a")

    c_real, c_syn, c_gau = "#1d4ed8", "#ef4444", "#64748b"
    for r_idx, h in enumerate(heroes):
        ax_pdf = axes[r_idx, 0]
        ax_ccdf = axes[r_idx, 1]
        vr, vs, vg = h["samp_r"], h["samp_s"], h["samp_g"]
        lbl = short_label(h["module"], h["operand"])

        # Symmetric / skewed plotting range covering 99.8% of real data (clamped cleanly)
        q_lo = float(np.percentile(vr, 0.1)) if vr.size else -5.0
        q_hi = float(np.percentile(vr, 99.9)) if vr.size else 5.0
        lo = max(min(q_lo, -3.5), -12.0)
        hi = min(max(q_hi, 3.5), 12.0)
        if hi - lo < 2.0:
            lo, hi = -4.0, 4.0

        cx_r, pdf_r = _compute_log_pdf(vr, lo, hi)
        cx_s, pdf_s = _compute_log_pdf(vs, lo, hi)
        cx_g, pdf_g = _compute_log_pdf(vg, lo, hi)

        ax_pdf.fill_between(cx_r, np.maximum(pdf_r, 1e-6), 1e-6, color=c_real, alpha=0.14)
        ax_pdf.plot(cx_r, np.maximum(pdf_r, 1e-6), color=c_real, lw=2.1, label=_txt(lang, "真实数据 (Real)", "Real"))
        ax_pdf.plot(cx_s, np.maximum(pdf_s, 1e-6), color=c_syn, lw=2.0, ls="--", label=_txt(lang, "生成数据 (gen_data)", "Synthetic"))
        ax_pdf.plot(cx_g, np.maximum(pdf_g, 1e-6), color=c_gau, lw=1.35, ls=":", label=_txt(lang, "朴素高斯基线", "Naive Gaussian"))
        ax_pdf.set_yscale("log")
        ax_pdf.set_ylim(bottom=1e-4)
        ax_pdf.grid(True, which="both", ls=":", alpha=0.35)
        ax_pdf.set_title(
            f"{lbl}  |  " + _txt(lang, "对数概率密度 (x / RMS)", "Log-PDF (x / RMS)"),
            fontsize=10.5,
            fontweight="bold",
            color="#1e293b",
            pad=5,
        )
        if r_idx == n_rows - 1:
            ax_pdf.set_xlabel(_txt(lang, "归一化幅值 (x / RMS)", "Normalized Value (x / RMS)"), fontsize=9.5)
        ax_pdf.set_ylabel(_txt(lang, "密度 (对数)", "Density (log)"), fontsize=9.0)

        badge = f"W1/RMS = {h['w1_norm']:.4f}\nKurt: {h['kurt_r']:.1f} vs {h['kurt_s']:.1f}"
        ax_pdf.text(
            0.98,
            0.95,
            badge,
            transform=ax_pdf.transAxes,
            ha="right",
            va="top",
            fontsize=8.3,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )

        # Right panel: Log-Log CCDF P(|x|/RMS > t)
        ar, as_, ag = np.abs(vr), np.abs(vs), np.abs(vg)
        tmax = max(float(np.percentile(ar, 99.99)) if ar.size else 8.0, 5.0)
        tmax = min(tmax, 120.0)
        t_grid = np.geomspace(0.5, tmax, 120)
        cc_r = _compute_ccdf(ar, t_grid)
        cc_s = _compute_ccdf(as_, t_grid)
        cc_g = _compute_ccdf(ag, t_grid)

        ax_ccdf.plot(t_grid, cc_r, color=c_real, lw=2.2)
        ax_ccdf.plot(t_grid, cc_s, color=c_syn, lw=2.0, ls="--")
        ax_ccdf.plot(t_grid, cc_g, color=c_gau, lw=1.4, ls=":")
        ax_ccdf.set_xscale("log")
        ax_ccdf.set_yscale("log")
        ax_ccdf.set_ylim(1e-6, 1.2)
        ax_ccdf.grid(True, which="both", ls=":", alpha=0.35)
        ax_ccdf.set_title(
            f"{lbl}  |  " + _txt(lang, "极端长尾 CCDF: P(|x|/RMS > t)", "Tail CCDF: P(|x|/RMS > t)"),
            fontsize=10.5,
            fontweight="bold",
            color="#1e293b",
            pad=5,
        )
        if r_idx == n_rows - 1:
            ax_ccdf.set_xlabel(_txt(lang, "离群倍数阈值 t = |x| / RMS (对数)", "Threshold t = |x| / RMS (log)"), fontsize=9.5)
        ax_ccdf.set_ylabel("P(|x|/RMS > t)", fontsize=9.0)

        sq_badge = (
            f"MXFP8(-1): R={h['sqnr_r1']:.1f} / G={h['sqnr_s1']:.1f} / N={h['sqnr_g1']:.1f} dB\n"
            f"MXFP8(-2): R={h['sqnr_r2']:.1f} / G={h['sqnr_s2']:.1f} / N={h['sqnr_g2']:.1f} dB"
        )
        ax_ccdf.text(
            0.03,
            0.06,
            sq_badge,
            transform=ax_ccdf.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0 - 0.62 / fig_h),
        ncol=3,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.5,
    )
    return _save_fig(fig, out_path, dpi)


def _plot_v2_2d_spatial_heatmaps(
    heroes: Sequence[Dict[str, Any]],
    model_name: str,
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not heroes:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    n_rows = len(heroes)
    fig_h = max(4.2, 2.75 * n_rows + 1.30)
    fig, axes = plt.subplots(n_rows, 3, figsize=(14.4, fig_h), squeeze=False)

    top_in = 0.95
    top_frac = 1.0 - (top_in / fig_h)
    fig.subplots_adjust(left=0.06, right=0.93, bottom=0.05, top=top_frac, hspace=0.45, wspace=0.14)

    title_str = _txt(
        lang,
        f"{model_name} 生成拟合度（二）：2D 矩阵空间结构肉眼对比（同色标 log10(|x|/中位)，灰=全零行）",
        f"{model_name} Fidelity (2/4): 2D Spatial Structure Heatmaps (Shared log10(|x|/med) Scale, Gray=Zero)",
    )
    fig.suptitle(title_str, fontsize=13.2, fontweight="bold", y=1.0 - 0.30 / fig_h, color="#0f172a")

    cmap = plt.get_cmap("magma").copy()
    cmap.set_bad("#cbd5e1")
    col_headers = [
        _txt(lang, "真实数据 (Real)", "Real Tensor"),
        _txt(lang, "生成数据 (gen_data)", "Synthetic (gen_data)"),
        _txt(lang, "朴素高斯基线 (Gaussian)", "Naive Gaussian Baseline"),
    ]
    pat_zh = {"col": "列离群", "row": "行离群", "dual": "行列双离群", "isolated": "零散单点", "uniform": "分布均匀"}

    last_im = None
    for r_idx, h in enumerate(heroes):
        lbl = short_label(h["module"], h["operand"])
        hr, hs, hg = h["tile_r"], h["tile_s"], h["tile_g"]
        fin = hr[np.isfinite(hr)]
        vmax = max(float(np.percentile(fin, 99.5)) if fin.size else 1.5, 0.8)
        vmax = min(vmax, 3.0)

        tiles = [
            (hr, h["pattern_r"], h["chan_r"], h["row0_r"], h["zrow_r"], h["col_pct_r"], h["row_pct_r"], h["iso_pct_r"]),
            (hs, h["pattern_s"], h["chan_s"], h["row0_s"], h["zrow_s"], h["col_pct_s"], h["row_pct_s"], h["iso_pct_s"]),
            (hg, "uniform", h["chan_g"], 1.0, 0.0, 0.0, 0.0, 0.0),
        ]
        for c_idx, (mat, pat, ch_r, r0_r, zr_r, cp, rp, ip) in enumerate(tiles):
            ax = axes[r_idx, c_idx]
            last_im = ax.imshow(mat, aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if r_idx == 0:
                ax.text(
                    0.5,
                    1.22,
                    col_headers[c_idx],
                    transform=ax.transAxes,
                    ha="center",
                    va="bottom",
                    fontsize=11.0,
                    fontweight="bold",
                    color="#0f172a",
                )
            p_txt = pat_zh.get(pat, pat) if lang == "zh" else pat
            if c_idx == 2:
                sub = _txt(lang, f"[{p_txt}] 列{ch_r:.1f}× | 无方向结构", f"[{p_txt}] Col {ch_r:.1f}x | Flat noise")
            else:
                if lang == "zh":
                    sub = f"[{p_txt}] 列{ch_r:.1f}× | 首行{r0_r:.1f}× | 零行{zr_r:.1f}% | 列{cp:.0f}%/行{rp:.0f}%/点{ip:.0f}%"
                else:
                    sub = f"[{p_txt}] Col {ch_r:.1f}x | R0 {r0_r:.1f}x | Zero {zr_r:.1f}% | C{cp:.0f}/R{rp:.0f}/I{ip:.0f}%"
            ax.set_title(sub, fontsize=8.0, color="#334155", pad=4)
            if c_idx == 0:
                ax.set_ylabel(lbl, fontsize=9.8, fontweight="bold", color="#0f172a", labelpad=6)

    if last_im is not None:
        cax = fig.add_axes([0.945, 0.12, 0.014, 0.72])
        cbar = fig.colorbar(last_im, cax=cax)
        cbar.set_label(_txt(lang, "相对倍增 log10(|x| / 中位)", "Relative log10(|x| / med)"), fontsize=9.0)
    return _save_fig(fig, out_path, dpi)


def _plot_v3_quant_and_block32(
    records: Sequence[Dict[str, Any]],
    heroes: Sequence[Dict[str, Any]],
    model_name: str,
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not records:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.6))
    fig.subplots_adjust(left=0.07, right=0.97, bottom=0.09, top=0.89, hspace=0.36, wspace=0.24)
    fig.suptitle(
        _txt(
            lang,
            f"{model_name} 生成拟合度（三）：双向 MXFP8 量化、Block-32 峰值比与 E8M0 共享指数对齐",
            f"{model_name} Fidelity (3/4): Bidirectional MXFP8 SQNR, Block-32 CrestP99 & E8M0 Scale Alignment",
        ),
        fontsize=13.5,
        fontweight="bold",
        y=0.965,
        color="#0f172a",
    )

    c_syn, c_gau, c_real = "#2563eb", "#94a3b8", "#0f172a"

    # Panel A & B: Diagonal parity plots for ax=-1 and ax=-2 MXFP8 SQNR
    for ax, k_r, k_s, k_g, tol, ptitle in (
        (
            axes[0, 0],
            "sqnr_r1",
            "sqnr_s1",
            "sqnr_g1",
            1.2,
            _txt(lang, "A. 横切 (ax=-1) MXFP8 SQNR 拟合对角线", "A. Row-wise (ax=-1) MXFP8 SQNR Parity"),
        ),
        (
            axes[0, 1],
            "sqnr_r2",
            "sqnr_s2",
            "sqnr_g2",
            1.5,
            _txt(lang, "B. 竖切 (ax=-2 / wgrad) MXFP8 SQNR 拟合对角线", "B. Token-wise (ax=-2 / wgrad) MXFP8 SQNR Parity"),
        ),
    ):
        xr = np.array([r[k_r] for r in records], dtype=float)
        ys = np.array([r[k_s] for r in records], dtype=float)
        yg = np.array([r[k_g] for r in records], dtype=float)

        lo = max(25.0, float(min(xr.min(), ys.min(), yg.min())) - 1.2)
        hi = min(80.0, float(max(xr.max(), ys.max(), yg.max())) + 1.5)
        grid = np.linspace(lo, hi, 50)
        ax.fill_between(grid, grid - tol, grid + tol, color="#dcfce7", alpha=0.7, label=f"±{tol:.1f} dB " + _txt(lang, "合格带", "Pass Band"))
        ax.plot(grid, grid, color="#16a34a", lw=1.6, ls="--", label="y = x")
        ax.scatter(xr, yg, marker="^", s=46, facecolors="none", edgecolors=c_gau, lw=1.4, label=_txt(lang, "朴素高斯", "Gaussian"))
        ax.scatter(xr, ys, marker="o", s=54, color=c_syn, edgecolors="#ffffff", lw=0.7, zorder=4, label=_txt(lang, "生成数据 (gen_data)", "Synthetic"))
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.grid(True, ls=":", alpha=0.4)
        ax.set_title(ptitle, fontsize=10.8, fontweight="bold", color="#1e293b", pad=6)
        ax.set_xlabel(_txt(lang, "真实数据 SQNR (dB)", "Real SQNR (dB)"), fontsize=9.5)
        ax.set_ylabel(_txt(lang, "对比数据 SQNR (dB)", "Generated SQNR (dB)"), fontsize=9.5)
        mae_s = float(np.mean(np.abs(xr - ys)))
        mae_g = float(np.mean(np.abs(xr - yg)))
        ax.text(
            0.03,
            0.95,
            _txt(lang, f"生成平均误差: {mae_s:.2f} dB\n高斯平均误差: {mae_g:.2f} dB", f"Syn MAE: {mae_s:.2f} dB\nGauss MAE: {mae_g:.2f} dB"),
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.6,
            bbox={"boxstyle": "round,pad=0.3", "facecolor": "#ffffff", "edgecolor": "#cbd5e1", "alpha": 0.92},
        )
        ax.legend(loc="lower right", fontsize=8.2, frameon=True)

    # Panel C: Block-32 CrestP99 comparison across deduplicated components (max of ax=-1 & ax=-2)
    ax_c = axes[1, 0]
    seen_lbls: List[Dict[str, Any]] = []
    seen_set: set[str] = set()
    for r in records:
        lb = short_label(r["module"], r["operand"])
        if lb not in seen_set:
            seen_set.add(lb)
            seen_lbls.append(r)
    if len(seen_lbls) > 12:
        seen_lbls = sorted(seen_lbls, key=lambda r: max(r["crest_r1"], r["crest_r2"]), reverse=True)[:12]
    x_pos = np.arange(len(seen_lbls))
    w = 0.27
    cr_r = [max(r["crest_r1"], r["crest_r2"]) for r in seen_lbls]
    cr_s = [max(r["crest_s1"], r["crest_s2"]) for r in seen_lbls]
    cr_g = [max(r["crest_g1"], r["crest_g2"]) for r in seen_lbls]
    ax_c.bar(x_pos - w, cr_r, width=w, color=c_real, alpha=0.88, label=_txt(lang, "真实", "Real"))
    ax_c.bar(x_pos, cr_s, width=w, color="#ef4444", alpha=0.88, label=_txt(lang, "生成", "Synthetic"))
    ax_c.bar(x_pos + w, cr_g, width=w, color=c_gau, alpha=0.65, label=_txt(lang, "高斯", "Gaussian"))
    ax_c.axhline(math.sqrt(32.0), color="#dc2626", ls="--", lw=1.3, label="√32 = 5.66")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels([short_label(r["module"], r["operand"]) for r in seen_lbls], rotation=32, ha="right", fontsize=8.0)
    ax_c.set_ylim(0, 6.3)
    ax_c.grid(True, axis="y", ls=":", alpha=0.4)
    ax_c.set_title(_txt(lang, "C. Block-32 块内峰值比 CrestP99 拟合", "C. Block-32 CrestP99 Fit (Max Axis)"), fontsize=10.8, fontweight="bold", color="#1e293b", pad=6)
    ax_c.set_ylabel("CrestP99 (absmax / rms)", fontsize=9.2)
    ax_c.legend(loc="upper right", ncol=2, fontsize=8.0)

    # Panel D: E8M0 shared-exponent histogram overlay for top 2 heroes (activation + grad)
    ax_d = axes[1, 1]
    e8_picks = heroes[:2] if heroes else list(records[:2])
    colors_pair = [("#1d4ed8", "#60a5fa"), ("#dc2626", "#fb923c")]
    for idx, h in enumerate(e8_picks):
        hr_map = h.get("e8m0_r1") or {}
        hs_map = h.get("e8m0_s1") or {}
        all_codes = sorted(set(map(int, hr_map.keys())) | set(map(int, hs_map.keys())))
        if not all_codes:
            continue
        yr = [float(hr_map.get(c, hr_map.get(str(c), 0.0))) * 100.0 for c in all_codes]
        ys = [float(hs_map.get(c, hs_map.get(str(c), 0.0))) * 100.0 for c in all_codes]
        c1, c2 = colors_pair[idx % len(colors_pair)]
        lb = short_label(h["module"], h["operand"])
        ax_d.plot(all_codes, yr, color=c1, lw=2.2, drawstyle="steps-mid", label=f"{lb} Real")
        ax_d.plot(all_codes, ys, color=c2, lw=1.9, ls="--", drawstyle="steps-mid", label=f"{lb} Syn (L1={h['e8_l1_1']:.2f})")
    ax_d.grid(True, ls=":", alpha=0.4)
    ax_d.set_title(_txt(lang, "D. MXFP8 E8M0 共享指数档位分布对齐", "D. MXFP8 E8M0 Shared-Exponent Histogram Alignment"), fontsize=10.8, fontweight="bold", color="#1e293b", pad=6)
    ax_d.set_xlabel(_txt(lang, "E8M0 编码值 (127 对应 2^0)", "E8M0 Code (127 = 2^0)"), fontsize=9.5)
    ax_d.set_ylabel(_txt(lang, "占比 (%)", "Share (%)"), fontsize=9.2)
    ax_d.legend(loc="upper left", fontsize=8.0, frameon=True)

    return _save_fig(fig, out_path, dpi)


def _plot_v4_three_matmul_e2e(
    matmul_records: Sequence[Dict[str, Any]],
    model_name: str,
    out_path: str,
    lang: str,
    dpi: int,
) -> Optional[str]:
    if not matmul_records:
        return None
    import numpy as np

    plt, _ = _setup_matplotlib(lang)
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.2), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.98, bottom=0.22, top=0.80, wspace=0.14)
    fig.suptitle(
        _txt(
            lang,
            f"{model_name} 生成拟合度（四）：端到端 3 次矩阵乘 MXFP8 输出精度对齐（真实 vs 成套生成 vs 高斯）",
            f"{model_name} Fidelity (4/4): End-to-End 3-MatMul MXFP8 Output SQNR Alignment (Real vs Triplet Syn vs Gaussian)",
        ),
        fontsize=12.8,
        fontweight="bold",
        y=0.94,
        color="#0f172a",
    )

    labels = [m["short_label"] for m in matmul_records]
    x_pos = np.arange(len(labels))
    w = 0.26

    panels = [
        ("fwd", _txt(lang, "前向 Fwd (Y = X · W)", "Fwd (Y = X · W)")),
        ("dgrad", _txt(lang, "反向 dgrad (dX = dY · W^T)", "dgrad (dX = dY · W^T)")),
        ("wgrad", _txt(lang, "反向 wgrad (dW = X^T · dY)", "wgrad (dW = X^T · dY)")),
    ]
    all_vals: List[float] = []
    for ax, (mm_k, ptitle) in zip(axes, panels):
        vr = [m[f"{mm_k}_r"] for m in matmul_records]
        vs = [m[f"{mm_k}_s"] for m in matmul_records]
        vg = [m[f"{mm_k}_g"] for m in matmul_records]
        all_vals.extend(vr + vs + vg)

        ax.bar(x_pos - w, vr, width=w, color="#1d4ed8", alpha=0.90, label=_txt(lang, "真实数据 (Real)", "Real"))
        ax.bar(x_pos, vs, width=w, color="#ef4444", alpha=0.90, label=_txt(lang, "成套生成 (gen_matmul_data)", "Triplet Synthetic"))
        ax.bar(x_pos + w, vg, width=w, color="#94a3b8", alpha=0.72, label=_txt(lang, "朴素高斯 (Gaussian)", "Naive Gaussian"))
        for i, (r_v, s_v) in enumerate(zip(vr, vs)):
            diff = abs(r_v - s_v)
            ax.text(
                x_pos[i],
                max(r_v, s_v) + 0.35,
                f"Δ{diff:.2f}dB",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
                color="#15803d" if diff <= 1.5 else "#b45309",
            )
        ax.set_title(ptitle, fontsize=10.8, fontweight="bold", color="#1e293b", pad=8)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(labels, rotation=26, ha="right", fontsize=8.5)
        ax.grid(True, axis="y", ls=":", alpha=0.4)

    lo_y = max(18.0, min(all_vals) - 2.5) if all_vals else 20.0
    hi_y = max(all_vals) + 2.8 if all_vals else 35.0
    axes[0].set_ylim(lo_y, hi_y)
    axes[0].set_ylabel(_txt(lang, "矩阵乘输出 MXFP8 SQNR (dB)", "MatMul Output MXFP8 SQNR (dB)"), fontsize=9.8)

    handles, leg_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        leg_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.875),
        ncol=3,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        fontsize=9.3,
    )
    return _save_fig(fig, out_path, dpi)


def _write_validation_gallery_html(
    out_dir: str,
    model_name: str,
    summary: Dict[str, Any],
    figures: Sequence[Tuple[str, str, str]],
) -> str:
    cards = []
    for title, fname, desc in figures:
        cards.append(
            f"""<section class="card">
  <h2>{html.escape(title)}</h2>
  <p>{html.escape(desc)}</p>
  <img src="{html.escape(fname)}" alt="{html.escape(title)}"/>
</section>"""
        )
    mm_kpi = ""
    if summary.get("num_matmul_modules", 0) > 0:
        mm_kpi = (
            f"<div class='kpi'><div class='val'>{summary.get('matmul_mean_dsqnr_fwd_db', 0):.2f} / "
            f"{summary.get('matmul_mean_dsqnr_dgrad_db', 0):.2f} / {summary.get('matmul_mean_dsqnr_wgrad_db', 0):.2f} dB</div>"
            f"<div class='lbl'>3-MatMul 端到端 ΔSQNR (Fwd/dgrad/wgrad)</div></div>"
        )
    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"/>
<title>{html.escape(model_name)} 生成数据拟合度可视化验收报告</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; margin: 0; background: #f8fafc; color: #0f172a; }}
  .wrap {{ max-width: 1380px; margin: 0 auto; padding: 24px 28px 48px; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; }}
  .sub {{ color: #475569; margin: 0 0 18px; font-size: 14px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 22px; }}
  .kpi {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 14px 16px; }}
  .kpi .val {{ font-size: 20px; font-weight: 700; color: #1d4ed8; }}
  .kpi .lbl {{ font-size: 12px; color: #64748b; margin-top: 4px; }}
  .card {{ background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 18px 20px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 17px; }}
  .card p {{ margin: 0 0 14px; color: #475569; font-size: 13.5px; }}
  .card img {{ width: 100%; height: auto; border-radius: 8px; border: 1px solid #e2e8f0; }}
</style>
</head>
<body><div class="wrap">
  <h1>{html.escape(model_name)} 生成数据拟合度可视化验收报告</h1>
  <p class="sub">Real（真实 dump）vs Synthetic（gen_data / gen_matmul_data）vs Naive Gaussian（同均值方差正态基线）</p>
  <div class="kpis">
    <div class="kpi"><div class="val">{summary['pass_count']} / {summary['num_tensors']} ({summary['pass_rate_pct']:.1f}%)</div><div class="lbl">单张量闭环 PASS 率</div></div>
    <div class="kpi"><div class="val">{summary['mean_w1_rms']:.4f}</div><div class="lbl">平均分布距离 W1 / RMS（越小越贴合）</div></div>
    <div class="kpi"><div class="val">{summary['mean_dsqnr_neg1_db']:.2f} / {summary['mean_dsqnr_neg2_db']:.2f} dB</div><div class="lbl">生成平均 ΔSQNR (横切 / 竖切)</div></div>
    <div class="kpi"><div class="val">{summary['gauss_mean_dsqnr_neg1_db']:.2f} / {summary['gauss_mean_dsqnr_neg2_db']:.2f} dB</div><div class="lbl">高斯基线平均 ΔSQNR (横切 / 竖切)</div></div>
    <div class="kpi"><div class="val">{summary['pattern_match_rate_pct']:.1f}%</div><div class="lbl">2D 离群模式分类一致率</div></div>
    {mm_kpi}
  </div>
  {"".join(cards)}
</div></body></html>
"""
    html_path = os.path.join(out_dir, "validation_gallery.html")
    Path(html_path).write_text(doc, encoding="utf-8")
    return html_path


# ---------------------------------------------------------------------------
# End-to-End Runner
# ---------------------------------------------------------------------------


def generate_validation_plots(
    profiles_path: str,
    out_dir: str,
    key_filter: str = "",
    entry_snapshot: Optional[str] = None,
    use_aggregated: bool = False,
    use_layer_rank_all: bool = False,
    no_preserve_fp8_grid: bool = False,
    validate_matmul: bool = True,
    auto_spectral_coupling: bool = False,
    max_heroes: int = 4,
    device: str = "cpu",
    seed: int = 42,
    lang: str = "auto",
    dpi: int = 300,
) -> Dict[str, Any]:
    """Run 4-level Real vs Synthetic vs Gaussian validation and export V1-V4 300-DPI PNG figures + HTML gallery."""
    import torch

    from .adapters import load_dsv41_reader
    from .generator import OperandGenerator
    from .matmul_sim import eval_three_matmul_precision, quick_spatial_metrics
    from .metrics import eval_mxfp8_axis_metrics, normalize_device, safe_rms, wasserstein_1d
    from .validator import (
        _align_weight_to_in_out,
        _hist_l1,
        _infer_entry_snapshot,
        _load_real_tensor_for_profile,
        _resolve_gen_key,
    )

    device = normalize_device(device)
    os.makedirs(out_dir, exist_ok=True)
    gen = OperandGenerator(profiles_path)
    keys = [k for k in sorted(gen.per_layer.keys()) if key_filter in k]
    if not keys:
        raise ValueError(f"No per_layer_profiles matched filter '{key_filter}' in {profiles_path}")
    model_name = _infer_model_name(gen.db, keys, profiles_path)

    needs_dsv41 = any(
        gen.per_layer[k].get("identity", {}).get("source_format", "dsv41") == "dsv41"
        and not gen.per_layer[k].get("identity", {}).get("source_file", "").endswith(".npy")
        and Path(gen.per_layer[k].get("identity", {}).get("source_file", "")).name != "index.json"
        for k in keys
    )
    read_operands = restore = None
    if needs_dsv41:
        snap = entry_snapshot or _infer_entry_snapshot(gen, keys)
        if not snap or not os.path.isdir(snap):
            raise FileNotFoundError("Could not locate entry_snapshot directory. Pass --entry-snapshot explicitly.")
        read_operands, restore = load_dsv41_reader(snap)

    kimi_cache: Dict[str, Dict[Tuple[int, str, str, str], Tuple[torch.Tensor, Optional[List[int]]]]] = {}
    records: List[Dict[str, Any]] = []
    module_groups: Dict[Tuple[str, int, int, int, str], Dict[str, List[Tuple[str, Dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )

    def _kurt(t: torch.Tensor) -> float:
        f = t.float().reshape(-1)
        f = f[torch.isfinite(f)]
        if f.numel() < 4:
            return 0.0
        s = float(f.abs().max().item())
        if s <= 0.0:
            return 0.0
        fn = f / s
        diff = fn - fn.mean()
        sd = diff.pow(2).mean().sqrt()
        if float(sd.item()) < 1e-12:
            return 0.0
        z = diff / sd
        zm = float(z.abs().max().item())
        if zm <= 0.0:
            return 0.0
        k_val = float((z / zm).pow(4).mean().item()) * (zm ** 4) - 3.0
        return round(k_val, 2) if math.isfinite(k_val) else 0.0

    for k in keys:
        prof = gen.per_layer[k]
        ident = prof["identity"]
        scale_rule = prof.get("sim_scale_rule", gen.default_scale_rule)
        real_x, real_ends = _load_real_tensor_for_profile(prof, device, read_operands, restore, kimi_cache)

        mod_sig = (
            str(ident.get("precision", "")),
            int(ident.get("step", 0)),
            int(ident.get("layer", 0)),
            int(ident.get("rank", 0)),
            str(ident.get("module", "")),
        )
        op_name = str(ident.get("operand", ""))
        if op_name in ("activation", "weights", "activation_grad"):
            module_groups[mod_sig][op_name].append((k, prof))

        gen_key = _resolve_gen_key(gen, k, use_layer_rank_all, use_aggregated)
        syn_dt = "bfloat16" if ident["precision"] == "bf16" else "float32"
        syn_x = gen.generate(
            key=gen_key,
            shape=tuple(real_x.shape),
            dtype=syn_dt,
            seed=seed,
            device=device,
            mode="realistic",
            preserve_fp8_grid=False if no_preserve_fp8_grid else None,
            with_moe_groups=False,
        )["tensor"].float()

        g0 = torch.Generator(device=device).manual_seed(seed + 7)
        gauss_x = torch.randn(real_x.shape, generator=g0, device=device) * real_x.std() + real_x.mean()

        real_rms = float(safe_rms(real_x).item()) + 1e-12
        w1_norm = wasserstein_1d(real_x, syn_x) / real_rms

        ge = real_ends if (real_x.ndim == 2 and real_ends is not None) else None
        m_r1 = eval_mxfp8_axis_metrics(real_x, axis=-1, scale_rule=scale_rule, group_ends=None)
        m_s1 = eval_mxfp8_axis_metrics(syn_x, axis=-1, scale_rule=scale_rule, group_ends=None)
        m_g1 = eval_mxfp8_axis_metrics(gauss_x, axis=-1, scale_rule=scale_rule, group_ends=None)

        ax2 = -2 if real_x.ndim >= 2 else 0
        m_r2 = eval_mxfp8_axis_metrics(real_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)
        m_s2 = eval_mxfp8_axis_metrics(syn_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)
        m_g2 = eval_mxfp8_axis_metrics(gauss_x, axis=ax2, scale_rule=scale_rule, group_ends=ge)

        sp_r = quick_spatial_metrics(real_x, group_ends=ge)
        sp_s = quick_spatial_metrics(syn_x, group_ends=ge)
        sp_g = quick_spatial_metrics(gauss_x, group_ends=ge)

        d_sqnr1 = abs(m_r1["sqnr_db"] - m_s1["sqnr_db"])
        d_sqnr2 = abs(m_r2["sqnr_db"] - m_s2["sqnr_db"])
        tol1 = 3.0 if m_r1["sqnr_db"] > 50.0 else 1.2
        tol2 = 3.0 if m_r2["sqnr_db"] > 50.0 else 1.5
        status = (
            "PASS"
            if (d_sqnr1 <= tol1 and d_sqnr2 <= tol2 and w1_norm <= 0.15)
            else ("WARN" if (d_sqnr1 <= tol1 * 2.0 and d_sqnr2 <= tol2 * 2.0) else "CHECK")
        )

        records.append(
            {
                "key": k,
                "module": str(ident.get("module", "")),
                "operand": op_name,
                "role": str(ident.get("consumer_role", "")),
                "shape": list(real_x.shape),
                "w1_norm": round(w1_norm, 4),
                "kurt_r": _kurt(real_x),
                "kurt_s": _kurt(syn_x),
                "sqnr_r1": m_r1["sqnr_db"],
                "sqnr_s1": m_s1["sqnr_db"],
                "sqnr_g1": m_g1["sqnr_db"],
                "sqnr_r2": m_r2["sqnr_db"],
                "sqnr_s2": m_s2["sqnr_db"],
                "sqnr_g2": m_g2["sqnr_db"],
                "d_sqnr1": round(d_sqnr1, 3),
                "d_sqnr2": round(d_sqnr2, 3),
                "crest_r1": m_r1["crest_p50_p90_p99_max"][2],
                "crest_s1": m_s1["crest_p50_p90_p99_max"][2],
                "crest_g1": m_g1["crest_p50_p90_p99_max"][2],
                "crest_r2": m_r2["crest_p50_p90_p99_max"][2],
                "crest_s2": m_s2["crest_p50_p90_p99_max"][2],
                "crest_g2": m_g2["crest_p50_p90_p99_max"][2],
                "e8m0_r1": m_r1["e8m0_hist"],
                "e8m0_s1": m_s1["e8m0_hist"],
                "e8_l1_1": round(_hist_l1(m_r1["e8m0_hist"], m_s1["e8m0_hist"]), 3),
                "pattern_r": sp_r["outlier_pattern"],
                "pattern_s": sp_s["outlier_pattern"],
                "chan_r": sp_r["chan_max_over_med"],
                "chan_s": sp_s["chan_max_over_med"],
                "chan_g": sp_g["chan_max_over_med"],
                "row0_r": sp_r["row0_ratio"],
                "row0_s": sp_s["row0_ratio"],
                "zrow_r": sp_r["zero_row_pct"],
                "zrow_s": sp_s["zero_row_pct"],
                "col_pct_r": sp_r["col_driven_pct"],
                "col_pct_s": sp_s["col_driven_pct"],
                "row_pct_r": sp_r["row_driven_pct"],
                "row_pct_s": sp_s["row_driven_pct"],
                "iso_pct_r": sp_r["isolated_point_pct"],
                "iso_pct_s": sp_s["isolated_point_pct"],
                "status": status,
                "_gen_key": gen_key,
                "_syn_dt": syn_dt,
            }
        )
        del real_x, syn_x, gauss_x
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Load compact 1D samples & 2D pooled tiles only for the selected hero tensors (keeps RAM minimal!)
    heroes = select_validation_heroes(records, max_n=max_heroes)
    for h in heroes:
        prof = gen.per_layer[h["key"]]
        real_x, _ = _load_real_tensor_for_profile(prof, device, read_operands, restore, kimi_cache)
        syn_x = gen.generate(
            key=h["_gen_key"],
            shape=tuple(real_x.shape),
            dtype=h["_syn_dt"],
            seed=seed,
            device=device,
            mode="realistic",
            preserve_fp8_grid=False if no_preserve_fp8_grid else None,
            with_moe_groups=False,
        )["tensor"].float()
        g0 = torch.Generator(device=device).manual_seed(seed + 7)
        gauss_x = torch.randn(real_x.shape, generator=g0, device=device) * real_x.std() + real_x.mean()

        rms_r = float(safe_rms(real_x).item()) + 1e-12
        h["samp_r"] = _sample_normalized_1d(real_x, rms_r)
        h["samp_s"] = _sample_normalized_1d(syn_x, float(safe_rms(syn_x).item()) + 1e-12)
        h["samp_g"] = _sample_normalized_1d(gauss_x, float(safe_rms(gauss_x).item()) + 1e-12)

        tile_r, med_r = _pool_2d_relative(real_x, ref_med=None)
        tile_s, _ = _pool_2d_relative(syn_x, ref_med=med_r)
        tile_g, _ = _pool_2d_relative(gauss_x, ref_med=med_r)
        h["tile_r"], h["tile_s"], h["tile_g"] = tile_r, tile_s, tile_g
        del real_x, syn_x, gauss_x
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    # Level-4 End-to-End 3-MatMul Precision Alignment
    matmul_records: List[Dict[str, Any]] = []
    if validate_matmul:
        def _pick(cands: List[Tuple[str, Dict[str, Any]]], pref: Tuple[str, ...]) -> Optional[Tuple[str, Dict[str, Any]]]:
            for r in pref:
                for k_c, p_c in cands:
                    if str(p_c["identity"].get("consumer_role", "")) == r:
                        return k_c, p_c
            return cands[0] if cands else None

        for mod_sig, buckets in sorted(module_groups.items()):
            px = _pick(buckets["activation"], ("forward", "wgrad"))
            pw = _pick(buckets["weights"], ("forward", "dgrad"))
            pdy = _pick(buckets["activation_grad"], ("dgrad_and_wgrad", "dgrad", "wgrad"))
            if not (px and pw and pdy):
                continue
            kx, prof_x = px
            kw, prof_w = pw
            kdy, prof_dy = pdy
            X_r, ends_x = _load_real_tensor_for_profile(prof_x, device, read_operands, restore, kimi_cache)
            W_r_raw, _ = _load_real_tensor_for_profile(prof_w, device, read_operands, restore, kimi_cache)
            dY_r, ends_dy = _load_real_tensor_for_profile(prof_dy, device, read_operands, restore, kimi_cache)
            if X_r.ndim != 2 or dY_r.ndim != 2 or X_r.shape[0] != dY_r.shape[0]:
                continue
            M_r, C_in_r, C_out_r = int(X_r.shape[0]), int(X_r.shape[1]), int(dY_r.shape[1])
            W_r = _align_weight_to_in_out(W_r_raw, C_in_r, C_out_r)
            if W_r is None:
                continue

            ge_r = ends_x if ends_x is not None else ends_dy
            scale_rule = prof_x.get("sim_scale_rule", gen.default_scale_rule)
            syn_dt = "bfloat16" if mod_sig[0] == "bf16" else "float32"
            is_moe = W_r.ndim == 3

            syn_trip = gen.generate_matmul_triplet(
                M=M_r,
                C_in=C_in_r,
                C_out=C_out_r,
                num_experts=int(W_r.shape[0]) if is_moe else 0,
                weight_layout="in_out",
                dtype=syn_dt,
                seed=seed,
                device=device,
                x_spec={"mode": "profile", "key": _resolve_gen_key(gen, kx, use_layer_rank_all, use_aggregated)},
                w_spec={
                    "mode": "profile",
                    "key": _resolve_gen_key(gen, kw, use_layer_rank_all, use_aggregated),
                    "preserve_fp8_grid": False if no_preserve_fp8_grid else None,
                },
                dy_spec={"mode": "profile", "key": _resolve_gen_key(gen, kdy, use_layer_rank_all, use_aggregated)},
                group_ends=ge_r if is_moe else None,
                spectral_coupling="auto" if auto_spectral_coupling else 0.0,
            )
            X_s, W_s, dY_s = syn_trip["X"].float(), syn_trip["W"].float(), syn_trip["dY"].float()

            gg = torch.Generator(device=device).manual_seed(seed + 19)
            X_g = torch.randn(X_r.shape, generator=gg, device=device) * X_r.std() + X_r.mean()
            W_g = torch.randn(W_r.shape, generator=gg, device=device) * W_r.std() + W_r.mean()
            dY_g = torch.randn(dY_r.shape, generator=gg, device=device) * dY_r.std() + dY_r.mean()

            res_r = eval_three_matmul_precision(X_r, W_r, dY_r, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)
            res_s = eval_three_matmul_precision(X_s, W_s, dY_s, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)
            res_g = eval_three_matmul_precision(X_g, W_g, dY_g, group_ends=ge_r, scale_rule=scale_rule, eval_bf16=False)

            d_fwd = abs(res_r["fwd"]["mxfp8_sqnr_db"] - res_s["fwd"]["mxfp8_sqnr_db"])
            d_dg = abs(res_r["dgrad"]["mxfp8_sqnr_db"] - res_s["dgrad"]["mxfp8_sqnr_db"])
            d_wg = abs(res_r["wgrad"]["mxfp8_sqnr_db"] - res_s["wgrad"]["mxfp8_sqnr_db"])
            st_mm = "PASS" if (d_fwd <= 2.0 and d_dg <= 2.0 and d_wg <= 2.5) else ("WARN" if max(d_fwd, d_dg, d_wg) <= 4.0 else "CHECK")

            short_mod = short_label(mod_sig[4], "activation").split(" | ")[0]
            matmul_records.append(
                {
                    "module": mod_sig[4],
                    "layer": mod_sig[2],
                    "short_label": f"L{mod_sig[2]:02d} {short_mod}",
                    "shape": [M_r, C_in_r, C_out_r],
                    "is_moe": is_moe,
                    "fwd_r": res_r["fwd"]["mxfp8_sqnr_db"],
                    "fwd_s": res_s["fwd"]["mxfp8_sqnr_db"],
                    "fwd_g": res_g["fwd"]["mxfp8_sqnr_db"],
                    "dgrad_r": res_r["dgrad"]["mxfp8_sqnr_db"],
                    "dgrad_s": res_s["dgrad"]["mxfp8_sqnr_db"],
                    "dgrad_g": res_g["dgrad"]["mxfp8_sqnr_db"],
                    "wgrad_r": res_r["wgrad"]["mxfp8_sqnr_db"],
                    "wgrad_s": res_s["wgrad"]["mxfp8_sqnr_db"],
                    "wgrad_g": res_g["wgrad"]["mxfp8_sqnr_db"],
                    "d_fwd": round(d_fwd, 3),
                    "d_dgrad": round(d_dg, 3),
                    "d_wgrad": round(d_wg, 3),
                    "fwd_spectral_gain_r": res_r["fwd"].get("spectral_gain", 1.0),
                    "fwd_spectral_gain_s": res_s["fwd"].get("spectral_gain", 1.0),
                    "dgrad_spectral_gain_r": res_r["dgrad"].get("spectral_gain", 1.0),
                    "dgrad_spectral_gain_s": res_s["dgrad"].get("spectral_gain", 1.0),
                    "fwd_scale_bias_r_pct": res_r["fwd"].get("mxfp8_scale_bias_pct", 0.0),
                    "fwd_scale_bias_s_pct": res_s["fwd"].get("mxfp8_scale_bias_pct", 0.0),
                    "status": st_mm,
                }
            )
            del X_r, W_r_raw, W_r, dY_r, X_s, W_s, dY_s, X_g, W_g, dY_g
            if device.startswith("cuda"):
                torch.cuda.empty_cache()

    figures_meta: List[Tuple[str, str, str]] = []
    f1 = _plot_v1_distribution_and_tail(heroes, model_name, os.path.join(out_dir, "V1_distribution_and_tail_fit.png"), lang, dpi)
    if f1:
        figures_meta.append(("V1 · 1D 数值分布与极端长尾拟合", "V1_distribution_and_tail_fit.png", "左：归一化对数密度分布（偏度/峰度）；右：极端值互补累积分布 CCDF（验证 10⁻⁵ 极尾贴合度）。"))
    f2 = _plot_v2_2d_spatial_heatmaps(heroes, model_name, os.path.join(out_dir, "V2_2d_spatial_heatmap_fit.png"), lang, dpi)
    if f2:
        figures_meta.append(("V2 · 2D 矩阵空间结构肉眼对比", "V2_2d_spatial_heatmap_fit.png", "同色标对比真实矩阵、gen_data 生成矩阵与高斯基线的固定列、爆发行、第 0 行、零行与零散单点形态。"))
    f3 = _plot_v3_quant_and_block32(records, heroes, model_name, os.path.join(out_dir, "V3_quant_and_block32_fit.png"), lang, dpi)
    if f3:
        figures_meta.append(("V3 · 双向 MXFP8 量化、Block-32 峰值比与 E8M0 对齐", "V3_quant_and_block32_fit.png", "上：横切/竖切 MXFP8 SQNR 对角线散点拟合；下：Block-32 CrestP99 与 E8M0 共享指数分布叠加。"))
    f4 = _plot_v4_three_matmul_e2e(matmul_records, model_name, os.path.join(out_dir, "V4_three_matmul_e2e_fit.png"), lang, dpi)
    if f4:
        figures_meta.append(("V4 · 端到端 3 次矩阵乘 (Fwd / dgrad / wgrad) 精度拟合", "V4_three_matmul_e2e_fit.png", "直接将真实/生成/高斯三元组送入 Fwd/dgrad/wgrad 跑 Ascend MXFP8 仿真，验证算子输出误差一致。"))

    summary = summarize_validation_fit(records, matmul_records)
    clean_records = [
        {k: v for k, v in r.items() if not k.startswith("_") and k not in ("samp_r", "samp_s", "samp_g", "tile_r", "tile_s", "tile_g", "e8m0_r1", "e8m0_s1")}
        for r in records
    ]
    payload = {
        "model_name": model_name,
        "filter": key_filter,
        "summary": summary,
        "tensors": clean_records,
        "matmul_triplets": matmul_records,
        "figures": [fn for _, fn, _ in figures_meta],
    }
    json_path = os.path.join(out_dir, "validation_fit_summary.json")
    Path(json_path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    html_path = _write_validation_gallery_html(out_dir, model_name, summary, figures_meta)

    print(
        f"[plot-validate] {model_name}: {summary['pass_count']}/{summary['num_tensors']} PASS "
        f"| mean W1/RMS={summary['mean_w1_rms']:.4f} "
        f"| mean ΔSQNR(-1/-2)={summary['mean_dsqnr_neg1_db']:.2f}/{summary['mean_dsqnr_neg2_db']:.2f} dB "
        f"(vs Gaussian {summary['gauss_mean_dsqnr_neg1_db']:.2f}/{summary['gauss_mean_dsqnr_neg2_db']:.2f} dB)"
    )
    if matmul_records:
        mm_pass = sum(1 for m in matmul_records if m["status"] == "PASS")
        mean_df = sum(m["d_fwd"] for m in matmul_records) / len(matmul_records)
        mean_dd = sum(m["d_dgrad"] for m in matmul_records) / len(matmul_records)
        mean_dw = sum(m["d_wgrad"] for m in matmul_records) / len(matmul_records)
        print(
            f"[plot-validate] Level-4 3-MatMul ({mm_pass}/{len(matmul_records)} PASS, "
            f"auto_coupling={auto_spectral_coupling}): "
            f"mean ΔFwd={mean_df:.2f} dB | Δdgrad={mean_dd:.2f} dB | Δwgrad={mean_dw:.2f} dB"
        )
        for m in matmul_records:
            print(
                f"  - {m['short_label']:32s} γ_fwd(R/S)={m['fwd_spectral_gain_r']:.2f}/{m['fwd_spectral_gain_s']:.2f} "
                f"γ_dg(R/S)={m['dgrad_spectral_gain_r']:.2f}/{m['dgrad_spectral_gain_s']:.2f} "
                f"ΔFwd={m['d_fwd']:.2f} Δdg={m['d_dgrad']:.2f} Δwg={m['d_wgrad']:.2f} dB -> {m['status']}"
            )
    print(f"[plot-validate] Saved {len(figures_meta)} PNGs + gallery: {html_path}")
    return payload


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Plot 4-level Real vs Synthetic (gen_data) vs Gaussian fidelity figures (V1-V4 PNGs + HTML gallery)."
    )
    ap.add_argument("--profiles", required=True, help="Path to profiles.json (DeepSeek / Qwen / Kimi)")
    ap.add_argument("--filter", default="", help="Substring filter on per_layer_profiles keys (e.g. 'bf16|step_0030|layer_00|')")
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Optional path to entry_snapshot dir")
    ap.add_argument("--out-dir", default="./output/validation_plots", help="Output directory for V1-V4 PNGs & gallery")
    ap.add_argument("--use-aggregated", action="store_true", help="Generate from layer_all aggregated profile")
    ap.add_argument("--use-layer-rank-all", action="store_true", help="Generate from layer_XX|rank_all profile")
    ap.add_argument("--no-preserve-fp8-grid", action="store_true", help="Disable FP8-grid checkpoint synthesis")
    ap.add_argument("--no-validate-matmul", action="store_true", help="Skip V4 end-to-end 3-MatMul plot")
    ap.add_argument(
        "--auto-spectral-coupling",
        action="store_true",
        help="Auto-align synthetic W subspace to recorded module_coupling (gamma_fwd/gamma_dgrad) in profiles.json",
    )
    ap.add_argument("--max-heroes", type=int, default=4, help="Max representative tensors in V1/V2 (default: 4)")
    ap.add_argument("--device", default="cpu", help="cpu, cuda, or cuda:<idx>")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    generate_validation_plots(
        profiles_path=args.profiles,
        out_dir=args.out_dir,
        key_filter=args.filter,
        entry_snapshot=args.entry_snapshot,
        use_aggregated=args.use_aggregated,
        use_layer_rank_all=args.use_layer_rank_all,
        no_preserve_fp8_grid=args.no_preserve_fp8_grid,
        validate_matmul=not args.no_validate_matmul,
        auto_spectral_coupling=args.auto_spectral_coupling,
        max_heroes=args.max_heroes,
        device=args.device,
        seed=args.seed,
        lang=args.lang,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
