"""Compact, PPT-ready 2D real-tensor outlier overview plots (1 single PNG per model covering all components).

Designed specifically to sit alongside an executive PPT comparison table:
  - Loads REAL model tensors via unified adapters (DeepSeek-V4.1, Qwen2.5-3B, Kimi-K3, or generic dirs)
  - Computes Max-Abs 2D pooled heatmaps (never blurs 1-pixel outlier columns or Row-0 bursts)
  - Uses a unified relative color scale ``log10(pooled / median_pooled)`` across every tile so
    uniform weights stay calm while column/row/scattered outliers pop out unmistakably
  - Classifies every component into 5 strictly unified plain-Chinese categories:
      1. ``列离群`` (Blue, vertical stripes)
      2. ``行离群`` (Red, horizontal stripes)
      3. ``行列双离群`` (Purple, cross-hatch grid)
      4. ``零散单点离群`` (Orange, scattered bright dots)
      5. ``分布均匀`` (Green, smooth background)
  - Emits ONE compact 300-DPI PNG per model containing all captured components + a concise summary CSV.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import detect_adapter
from .visualizer import _setup_matplotlib, _txt

# ---------------------------------------------------------------------------
# Strict unified 5-category taxonomy (shared across text, colors, borders)
# ---------------------------------------------------------------------------

OUTLIER_TYPES: Dict[str, Dict[str, str]] = {
    "col": {
        "zh": "列离群",
        "en": "Col Outlier",
        "color": "#2563eb",
        "bg": "#eff6ff",
    },
    "row": {
        "zh": "行离群",
        "en": "Row Outlier",
        "color": "#dc2626",
        "bg": "#fef2f2",
    },
    "both": {
        "zh": "行列双离群",
        "en": "Row+Col Outlier",
        "color": "#7c3aed",
        "bg": "#f5f3ff",
    },
    "scatter": {
        "zh": "零散单点离群",
        "en": "Scattered Spikes",
        "color": "#ea580c",
        "bg": "#fff7ed",
    },
    "uniform": {
        "zh": "分布均匀",
        "en": "Uniform",
        "color": "#059669",
        "bg": "#ecfdf5",
    },
}

MODULE_COMPACT: Dict[str, str] = {
    "attn.wq_a": "attn.wq_a",
    "attn.wq_b": "attn.wq_b",
    "ffn.experts.gate_up_proj": "moe.gate_up",
    "ffn.experts.down_proj": "moe.down",
    "self_attn.q_proj": "q_proj",
    "self_attn.k_proj": "k_proj",
    "self_attn.v_proj": "v_proj",
    "self_attn.o_proj": "o_proj",
    "mlp.gate_proj": "mlp.gate",
    "mlp.up_proj": "mlp.up",
    "mlp.down_proj": "mlp.down",
}

OPERAND_COMPACT_ZH: Dict[str, str] = {
    "activation": "前向激活",
    "output_activation": "输出激活",
    "activation_grad": "反向梯度",
    "input_grad": "输入梯度",
    "weight_grad": "权重梯度",
    "weights": "模型权重",
}

OPERAND_COMPACT_EN: Dict[str, str] = {
    "activation": "Forward Act",
    "output_activation": "Output Act",
    "activation_grad": "Backward Grad",
    "input_grad": "Input Grad",
    "weight_grad": "Weight Grad",
    "weights": "Weights",
}


def classify_outlier_pattern(
    chan_ratio: float,
    row_ratio: float,
    row0_ratio: float,
    excess_kurtosis: float,
    col_pct: float,
    row_pct: float,
) -> str:
    """Classify a 2D tensor into one of 5 unified categories: ``col``, ``row``, ``both``, ``scatter``, ``uniform``."""
    if (
        excess_kurtosis < 2.5
        and chan_ratio < 5.5
        and row_ratio < 5.0
        and row0_ratio < 2.5
        and col_pct < 30.0
        and row_pct < 30.0
    ):
        return "uniform"

    has_col = (col_pct >= 25.0) or (chan_ratio >= 15.0) or (chan_ratio >= 8.5 and col_pct >= 18.0)
    has_row = (row_pct >= 25.0) or (row0_ratio >= 3.0) or (row_ratio >= 8.0 and row_pct >= 15.0)

    if has_col and has_row:
        return "both"
    if has_col:
        return "col"
    if has_row:
        return "row"
    return "scatter"


def format_compact_metrics_line(
    stats: Dict[str, Any],
    pattern: str,
    lang: str = "zh",
) -> str:
    """Build one ultra-compact metric callout line for a PPT subplot header."""
    cr = float(stats["chan_ratio"])
    rr = float(stats["row_ratio"])
    r0 = float(stats["row0_ratio"])
    zr = float(stats["zero_row_pct"])
    iso = float(stats["isolated_pct"])

    def _fmt_x(v: float) -> str:
        if v >= 1000.0:
            return f"{v:.0e}×" if lang == "zh" else f"{v:.0e}x"
        if v >= 100.0:
            return f"{v:.0f}×" if lang == "zh" else f"{v:.0f}x"
        return f"{v:.1f}×" if lang == "zh" else f"{v:.1f}x"

    if lang == "zh":
        if pattern == "col":
            return f"列{_fmt_x(cr)} | 固定列{stats['col_pct']:.0f}%"
        if pattern == "row":
            if r0 >= 2.5:
                extra = f" | 零行{zr:.0f}%" if zr >= 5.0 else f" | 爆发行{stats['row_pct']:.0f}%"
                return f"首行{_fmt_x(r0)}{extra}"
            return f"行{_fmt_x(rr)} | 爆发行{stats['row_pct']:.0f}%"
        if pattern == "both":
            if r0 >= 2.5:
                return f"列{_fmt_x(cr)} | 首行{_fmt_x(r0)}"
            return f"列{_fmt_x(cr)} | 行{_fmt_x(rr)}"
        if pattern == "scatter":
            return f"单点{iso:.0f}% | 列{_fmt_x(cr)}"
        return f"列{_fmt_x(cr)} | 行{_fmt_x(rr)}"

    if pattern == "col":
        return f"Col {_fmt_x(cr)} | {stats['col_pct']:.0f}% col"
    if pattern == "row":
        if r0 >= 2.5:
            return f"Row0 {_fmt_x(r0)} | {stats['row_pct']:.0f}% row"
        return f"Row {_fmt_x(rr)} | {stats['row_pct']:.0f}% row"
    if pattern == "both":
        return f"Col {_fmt_x(cr)} | Row {_fmt_x(rr)}"
    if pattern == "scatter":
        return f"Iso {iso:.0f}% | Col {_fmt_x(cr)}"
    return f"Col {_fmt_x(cr)} | Row {_fmt_x(rr)}"


def plan_compact_grid(
    fmt_name: str,
    available_keys: Sequence[Tuple[str, str]],
    include_wgrad: bool = True,
) -> Tuple[List[List[Optional[Tuple[str, str]]]], List[str], List[str]]:
    """Plan a compact ``(grid_cells, row_titles_keys, col_titles_keys)`` layout tailored to the model format."""
    avail = set(available_keys)

    if fmt_name == "dsv41":
        cols = [
            m
            for m in ("attn.wq_a", "attn.wq_b", "ffn.experts.gate_up_proj", "ffn.experts.down_proj")
            if any(k[0] == m for k in avail)
        ]
        rows = [
            op for op in ("activation", "activation_grad", "weights") if any(k[1] == op for k in avail)
        ]
        grid = [[(m, op) if (m, op) in avail else None for m in cols] for op in rows]
        return grid, rows, cols

    if fmt_name == "ctlab_manifest":
        mod_order = (
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        )
        cols = [m for m in mod_order if any(k[0] == m for k in avail)]
        if not cols:
            cols = sorted({k[0] for k in avail})
        op_order = ("activation", "activation_grad", "weight_grad", "weights") if include_wgrad else ("activation", "activation_grad", "weights")
        rows = [op for op in op_order if any(k[1] == op for k in avail)]
        grid = [[(m, op) if (m, op) in avail else None for m in cols] for op in rows]
        return grid, rows, cols

    if fmt_name == "kimi_gmm":
        mod = next((k[0] for k in available_keys), "ffn.experts.down_proj")
        top_ops = [op for op in ("activation", "output_activation", "weights") if (mod, op) in avail]
        bot_ops = [op for op in ("activation_grad", "input_grad", "weight_grad") if (mod, op) in avail]
        ncols = max(len(top_ops), len(bot_ops), 1)
        grid: List[List[Optional[Tuple[str, str]]]] = []
        row_labels: List[str] = []
        if top_ops:
            grid.append([(mod, op) for op in top_ops] + [None] * (ncols - len(top_ops)))
            row_labels.append("forward_and_weights")
        if bot_ops:
            grid.append([(mod, op) for op in bot_ops] + [None] * (ncols - len(bot_ops)))
            row_labels.append("backward_grads")
        col_labels = [f"{MODULE_COMPACT.get(mod, mod)}" for _ in range(ncols)]
        return grid, row_labels, col_labels

    # Generic fallback: wrap available items into compact rows of at most 4 columns
    ordered = sorted(avail)
    ncols = min(4, max(len(ordered), 1))
    nrows = math.ceil(len(ordered) / ncols)
    grid = []
    for r in range(nrows):
        chunk = ordered[r * ncols : (r + 1) * ncols]
        grid.append(list(chunk) + [None] * (ncols - len(chunk)))
    return grid, [f"row_{i}" for i in range(nrows)], [f"col_{j}" for j in range(ncols)]


# ---------------------------------------------------------------------------
# GPU-accelerated real-tensor stats & Max-Abs 2D pooling
# ---------------------------------------------------------------------------


def _compute_real_tensor_tile(
    ten: Any,
    target_h: int = 64,
    target_w: int = 256,
) -> Dict[str, Any]:
    """Compute exact 2D spatial outlier stats and a compact Max-Abs pooled relative heatmap from a real tensor."""
    import numpy as np
    import torch

    x = ten.float()
    if x.ndim == 3:
        x = x[0]
    if x.ndim != 2 or x.numel() == 0:
        raise ValueError(f"Expected non-empty 2D/3D tensor, got shape {tuple(ten.shape)}")

    R, C = int(x.shape[0]), int(x.shape[1])
    abs_x = x.abs()

    # Exact moments (safe on huge tensors)
    mean_v = float(x.mean().item())
    xc = x - mean_v
    var_v = float(xc.pow(2).mean().item())
    if var_v > 1e-24:
        m4 = float(xc.pow(4).mean().item())
        kurt = max(m4 / (var_v * var_v) - 3.0, -3.0)
    else:
        kurt = 0.0

    # Per-column AbsMax & RMS, Per-row RMS & zero rows
    col_absmax = abs_x.amax(dim=0)
    col_rms = x.pow(2).mean(dim=0).sqrt()
    row_rms = x.pow(2).mean(dim=1).sqrt()

    col_nz = col_absmax[col_absmax > 0]
    col_med = float(col_nz.median().item()) if col_nz.numel() > 0 else 1e-12
    chan_ratio = float(col_absmax.max().item()) / max(col_med, 1e-12)

    row_nz = row_rms[row_rms > 0]
    row_med = float(row_nz.median().item()) if row_nz.numel() > 0 else 1e-12
    row_ratio = float(row_rms.max().item()) / max(row_med, 1e-12)
    row0_ratio = float(row_rms[0].item()) / max(row_med, 1e-12) if R > 0 else 1.0
    zero_row_pct = float((row_rms == 0).float().mean().item()) * 100.0

    # Top-0.1% 2D attribution (top-1% cols by col_rms vs top-1% rows by row_rms)
    flat_abs = abs_x.reshape(-1)
    n_tot = int(flat_abs.numel())
    stride = max(1, n_tot // 2_000_000)
    samp = flat_abs[::stride]
    thr = float(torch.quantile(samp, 0.999).item()) if samp.numel() > 16 else float(samp.max().item())

    k_col = max(1, int(math.ceil(C * 0.01)))
    k_row = max(1, int(math.ceil(R * 0.01)))
    top_col_mask = torch.zeros((C,), dtype=torch.bool, device=x.device)
    top_row_mask = torch.zeros((R,), dtype=torch.bool, device=x.device)
    top_col_mask[torch.topk(col_rms, k=k_col).indices] = True
    top_row_mask[torch.topk(row_rms, k=k_row).indices] = True

    if thr > 0:
        out_mask = abs_x >= thr
        n_out = int(out_mask.sum().item())
    else:
        out_mask = torch.zeros_like(abs_x, dtype=torch.bool)
        n_out = 0

    if n_out > 0:
        in_col = out_mask & top_col_mask.unsqueeze(0)
        in_row = out_mask & top_row_mask.unsqueeze(1)
        col_pct = float(in_col.sum().item()) / n_out * 100.0
        row_pct = float(in_row.sum().item()) / n_out * 100.0
        iso_pct = float((out_mask & (~top_col_mask.unsqueeze(0)) & (~top_row_mask.unsqueeze(1))).sum().item()) / n_out * 100.0
    else:
        col_pct, row_pct, iso_pct = 0.0, 0.0, 0.0

    # Max-Abs 2D pooling on device (preserves 1-px outlier cols, Row-0 burst, and RoPE 128-stride periodicity!)
    bh = max(1, R // target_h)
    bw = max(1, C // target_w)
    nh = max(1, R // bh)
    nw = max(1, C // bw)
    trimmed = abs_x[: nh * bh, : nw * bw]
    pooled_t = trimmed.reshape(nh, bh, nw, bw).amax(dim=(1, 3))
    pooled_np = pooled_t.detach().cpu().numpy().astype(np.float32)

    nz_p = pooled_np[pooled_np > 0]
    pool_med = float(np.median(nz_p)) if nz_p.size > 0 else 1e-12
    rel_log = np.full_like(pooled_np, np.nan, dtype=np.float32)
    mask_pos = pooled_np > 0
    rel_log[mask_pos] = np.log10(np.maximum(pooled_np[mask_pos] / max(pool_med, 1e-12), 1e-4))

    pattern = classify_outlier_pattern(
        chan_ratio=chan_ratio,
        row_ratio=row_ratio,
        row0_ratio=row0_ratio,
        excess_kurtosis=kurt,
        col_pct=col_pct,
        row_pct=row_pct,
    )

    return {
        "shape": [R, C],
        "pattern": pattern,
        "chan_ratio": round(chan_ratio, 2),
        "row_ratio": round(row_ratio, 2),
        "row0_ratio": round(row0_ratio, 2),
        "zero_row_pct": round(zero_row_pct, 2),
        "kurtosis": round(kurt, 1),
        "col_pct": round(col_pct, 1),
        "row_pct": round(row_pct, 1),
        "isolated_pct": round(iso_pct, 1),
        "rel_log": rel_log,
    }


def _load_all_components_for_slice(
    root: str,
    fmt: str,
    precision: str,
    step: str,
    rank: str,
    layer: str,
    entry_snapshot: Optional[str],
    device: str,
    include_wgrad: bool,
) -> Tuple[str, str, Dict[Tuple[str, str], Dict[str, Any]]]:
    """Load all 2D/3D component tensors from one clean slice of a model dump."""
    import torch

    from .metrics import normalize_device

    dev = normalize_device(device)
    if dev.startswith("cuda") and not torch.cuda.is_available():
        dev = "cpu"

    adapter = detect_adapter(
        root=root,
        fmt=fmt,
        entry_snapshot=entry_snapshot,
        precisions=[precision] if precision else None,
        steps=[step] if step else None,
        ranks=[rank] if rank else None,
        layers=[layer] if layer else None,
        include_extra_linear=include_wgrad,
        include_attention=False,
    )
    units = adapter.discover_units()
    if not units and layer:
        # Retry without layer filter (e.g. if user left default layer_00 on Kimi-K3 which has layer_01/46/92)
        adapter = detect_adapter(
            root=root,
            fmt=fmt,
            entry_snapshot=entry_snapshot,
            precisions=[precision] if precision else None,
            steps=[step] if step else None,
            ranks=[rank] if rank else None,
            include_extra_linear=include_wgrad,
            include_attention=False,
        )
        units = adapter.discover_units()
    if not units:
        raise FileNotFoundError(
            f"No tensor units found under '{root}' (format={adapter.format_name}, step={step}, layer={layer})."
        )

    role_pref = {"forward": 0, "dgrad_and_wgrad": 0, "dgrad": 1, "wgrad": 2}
    wanted_ops = {"activation", "activation_grad", "weights"}
    if include_wgrad:
        wanted_ops.add("weight_grad")
    if adapter.format_name == "kimi_gmm":
        wanted_ops.update({"output_activation", "input_grad", "weight_grad"})

    chosen_role: Dict[Tuple[str, str], int] = {}
    tiles: Dict[Tuple[str, str], Dict[str, Any]] = {}

    for u in units:
        for item in adapter.iter_unit_tensors(u, device=dev):
            t = item.tensor
            if t.ndim < 2 or t.numel() == 0:
                continue
            ident = item.identity
            mod = str(ident.get("module", "unknown"))
            op = str(ident.get("operand", "unknown"))
            if op not in wanted_ops:
                continue
            role = str(ident.get("consumer_role", "forward"))
            prio = role_pref.get(role, 9)
            key = (mod, op)
            if key in chosen_role and prio >= chosen_role[key]:
                continue
            chosen_role[key] = prio
            tile = _compute_real_tensor_tile(t)
            tile["module"] = mod
            tile["operand"] = op
            tile["step"] = ident.get("step")
            tile["layer"] = ident.get("layer")
            tiles[key] = tile
            del item
        if dev.startswith("cuda"):
            torch.cuda.empty_cache()

    return adapter.model_name(), adapter.format_name, tiles


# ---------------------------------------------------------------------------
# Compact 1-PNG-per-model renderer
# ---------------------------------------------------------------------------


def generate_compact_outlier_figure(
    root: str,
    out_png: str,
    fmt: str = "auto",
    model_name_override: Optional[str] = None,
    precision: str = "bf16",
    step: str = "step_0030",
    rank: str = "rank_0",
    layer: str = "layer_00",
    entry_snapshot: Optional[str] = None,
    device: str = "cuda",
    include_wgrad: bool = True,
    lang: str = "auto",
    dpi: int = 300,
) -> Dict[str, Any]:
    """Generate ONE compact, PPT-ready 300-DPI PNG containing all real components of one model."""
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt
    import numpy as np

    _, eff_lang = _setup_matplotlib(lang=lang)
    detected_name, fmt_name, tiles = _load_all_components_for_slice(
        root=root,
        fmt=fmt,
        precision=precision,
        step=step,
        rank=rank,
        layer=layer,
        entry_snapshot=entry_snapshot,
        device=device,
        include_wgrad=include_wgrad,
    )
    model_name = model_name_override or detected_name
    if not tiles:
        raise RuntimeError(f"No 2D/3D component tiles extracted from {root}")

    grid, row_keys, col_keys = plan_compact_grid(fmt_name, list(tiles.keys()), include_wgrad=include_wgrad)
    nrows = len(grid)
    ncols = len(grid[0]) if nrows else 1

    # Compact, PPT-friendly figure dimensions with exact inch-based header budget (prevents legend overlap on 2-row figures)
    tile_w = 2.15 if ncols >= 6 else (2.75 if ncols >= 4 else 3.05)
    tile_h = 1.72 if nrows >= 4 else (1.92 if nrows == 3 else 2.15)
    top_in = 1.42  # Guaranteed space for suptitle + 5-item legend + 2-line Row-0 subplot titles
    bot_in = 0.24
    fig_w = max(8.2, ncols * tile_w + 1.15)
    fig_h = max(5.2, nrows * tile_h + top_in + bot_in)

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(fig_w, fig_h),
        squeeze=False,
    )

    cmap = plt.get_cmap("inferno").copy()
    cmap.set_bad("#0b1120")  # Distinct pure dark slate for exact-zero rows

    vmin, vmax = -0.15, 1.35  # Unified relative scale: 0.7x -> 22x+ over median block peak
    im_ref = None

    sample_tile = next(iter(tiles.values()))
    actual_step = sample_tile.get("step", step)
    actual_layer = sample_tile.get("layer", layer)

    op_label_map = OPERAND_COMPACT_ZH if eff_lang == "zh" else OPERAND_COMPACT_EN

    for r in range(nrows):
        for c in range(ncols):
            ax = axes[r][c]
            cell = grid[r][c]
            if cell is None or cell not in tiles:
                ax.axis("off")
                continue

            tile = tiles[cell]
            mod, op = cell
            pat = tile["pattern"]
            t_spec = OUTLIER_TYPES[pat]
            pat_lbl = t_spec["zh"] if eff_lang == "zh" else t_spec["en"]

            masked = np.ma.masked_invalid(tile["rel_log"])
            im_ref = ax.imshow(
                masked,
                aspect="auto",
                cmap=cmap,
                interpolation="nearest",
                vmin=vmin,
                vmax=vmax,
            )

            # Remove clutter ticks; keep ultra-clean colored frame indicating unified outlier category
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_edgecolor(t_spec["color"])
                spine.set_linewidth(2.0)

            # Compact tile title: unified badge + 1-line essential metric
            metric_line = format_compact_metrics_line(tile, pat, lang=eff_lang)
            if fmt_name == "kimi_gmm":
                # Single-module 2x3 layout: put operand name + unified type on line 1, metric on line 2
                op_disp = op_label_map.get(op, op)
                ax.set_title(
                    f"{op_disp} · [{pat_lbl}]\n{metric_line}",
                    fontsize=8.6,
                    fontweight="bold",
                    color=t_spec["color"],
                    pad=4.0,
                )
            else:
                # Matrix layout (rows = operands, cols = modules): column module name on top row, compact badge on every tile
                col_prefix = f"{MODULE_COMPACT.get(mod, mod)}\n" if r == 0 else ""
                ax.set_title(
                    f"{col_prefix}[{pat_lbl}] {metric_line}",
                    fontsize=7.9 if ncols >= 6 else 8.4,
                    fontweight="bold" if r == 0 else "semibold",
                    color=t_spec["color"],
                    pad=3.5,
                )

            # Row label on far-left column only
            if c == 0:
                if fmt_name == "kimi_gmm":
                    rlbl = (
                        _txt(eff_lang, "前向与权重\n(行=词, 列=通道)", "Forward & Weights\n(Row=Tok, Col=Ch)")
                        if row_keys[r] == "forward_and_weights"
                        else _txt(eff_lang, "反向梯度\n(行=词, 列=通道)", "Backward Grads\n(Row=Tok, Col=Ch)")
                    )
                else:
                    rlbl = op_label_map.get(row_keys[r], row_keys[r])
                ax.set_ylabel(rlbl, fontsize=9.2, fontweight="bold", color="#0f172a", labelpad=6)

    top_frac = 1.0 - (top_in / fig_h)
    bot_frac = bot_in / fig_h
    suptitle_y = 1.0 - (0.14 / fig_h)
    legend_y = 1.0 - (0.50 / fig_h)

    # Top title + unified 5-category color legend strip
    fig.suptitle(
        _txt(
            eff_lang,
            f"{model_name} 全组件行/列离群特征实测图谱（Step {actual_step} · Layer {actual_layer} · 行=词维度，列=通道维度）",
            f"{model_name} Real-Tensor Row/Col Outlier Overview (Step {actual_step} · Layer {actual_layer} · Row=Token, Col=Channel)",
        ),
        fontsize=12.2 if ncols <= 3 else 12.5,
        fontweight="bold",
        y=suptitle_y,
        color="#0f172a",
    )

    legend_handles = [
        mpatches.Patch(
            facecolor=OUTLIER_TYPES[k]["bg"],
            edgecolor=OUTLIER_TYPES[k]["color"],
            linewidth=2.0,
            label=OUTLIER_TYPES[k]["zh"] if eff_lang == "zh" else OUTLIER_TYPES[k]["en"],
        )
        for k in ("col", "row", "both", "scatter", "uniform")
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.48, legend_y),
        ncol=5,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#e2e8f0",
        fontsize=8.5,
        handlelength=1.4,
        columnspacing=1.15,
    )

    # Tight layout leaving exact inch-verified breathing room for top legend & right shared colorbar
    hspace = 0.38 if fmt_name == "kimi_gmm" else (0.34 if ncols >= 6 else 0.28)
    fig.subplots_adjust(left=0.068, right=0.915, top=top_frac, bottom=bot_frac, wspace=0.14, hspace=hspace)

    if im_ref is not None:
        span_h = top_frac - bot_frac
        cax = fig.add_axes([0.93, bot_frac + span_h * 0.06, 0.015, span_h * 0.88])
        cbar = fig.colorbar(im_ref, cax=cax)
        cbar.set_ticks([0.0, 0.477, 1.0, 1.35])
        cbar.set_ticklabels(["1×", "3×", "10×", "22×+"])
        cbar.ax.tick_params(labelsize=8.0)
        cbar.set_label(
            _txt(eff_lang, "相对中位块峰值放大倍数（黑=全零）", "Rel. Magnitude vs Median Block (Black=Zero)"),
            fontsize=8.5,
            color="#334155",
            labelpad=6,
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight", pad_inches=0.16, facecolor="#ffffff")
    plt.close(fig)

    # Write concise matching CSV right beside the PNG for PPT table cross-checking
    csv_path = os.path.splitext(out_png)[0] + "_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "module",
                "operand",
                "shape",
                "outlier_type",
                "chan_ratio",
                "row_ratio",
                "row0_ratio",
                "col_pct",
                "row_pct",
                "isolated_pct",
                "zero_row_pct",
                "kurtosis",
            ],
        )
        w.writeheader()
        for (mod, op), tile in sorted(tiles.items()):
            w.writerow(
                {
                    "model": model_name,
                    "module": mod,
                    "operand": op,
                    "shape": str(tile["shape"]),
                    "outlier_type": OUTLIER_TYPES[tile["pattern"]]["zh"],
                    "chan_ratio": tile["chan_ratio"],
                    "row_ratio": tile["row_ratio"],
                    "row0_ratio": tile["row0_ratio"],
                    "col_pct": tile["col_pct"],
                    "row_pct": tile["row_pct"],
                    "isolated_pct": tile["isolated_pct"],
                    "zero_row_pct": tile["zero_row_pct"],
                    "kurtosis": tile["kurtosis"],
                }
            )

    print(f"[compact-plot] {model_name}: {len(tiles)} components -> {out_png} (+ {os.path.basename(csv_path)})")
    return {"png": out_png, "csv": csv_path, "model_name": model_name, "num_components": len(tiles)}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Generate ONE compact PPT-ready 300-DPI PNG per model showing real row/col outlier heatmaps across all components."
    )
    ap.add_argument("--root", required=True, help="Model dump root directory (DeepSeek, Qwen ctlab, Kimi-K3 GMM, or generic)")
    ap.add_argument("--out", required=True, help="Output PNG path (e.g. ./dpsk_compact_outliers.png)")
    ap.add_argument("--format", default="auto", choices=["auto", "dsv41", "ctlab_manifest", "kimi_gmm", "generic"])
    ap.add_argument("--model-name", default=None, help="Optional display title override")
    ap.add_argument("--precision", default="bf16", help="Precision slice (bf16 / fp32 / mxfp8)")
    ap.add_argument("--step", default="step_0030", help="Step slice (e.g. step_0030, step_0000, step_0185)")
    ap.add_argument("--rank", default="rank_0", help="Rank slice (default: rank_0)")
    ap.add_argument("--layer", default="layer_00", help="Layer slice (e.g. layer_00, layer_01)")
    ap.add_argument("--entry-snapshot", default=None, help="[dsv41] Optional entry_snapshot path")
    ap.add_argument("--device", default="cuda", help="Compute device (cuda / cpu)")
    ap.add_argument("--no-wgrad", action="store_true", help="Omit weight_grad row on Qwen (3x7 instead of 4x7)")
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args(argv)

    generate_compact_outlier_figure(
        root=args.root,
        out_png=args.out,
        fmt=args.format,
        model_name_override=args.model_name,
        precision=args.precision,
        step=args.step,
        rank=args.rank,
        layer=args.layer,
        entry_snapshot=args.entry_snapshot,
        device=args.device,
        include_wgrad=not args.no_wgrad,
        lang=args.lang,
        dpi=args.dpi,
    )


if __name__ == "__main__":
    main()
