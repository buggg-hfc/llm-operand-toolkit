"""3D bar-histogram & 3D surface magnitude landscape generator for real LLM dump tensors.

Uses **Max-Abs 2D pooling** (never mean pooling!) so single outlier channels (e.g., ``ch#3909``),
Token-0 backward bursts (``row 0``), and isolated SwiGLU spikes remain razor-sharp in 3D:
  - ``X axis`` = Channel / Feature dimension (e.g., 5120, 32768)
  - ``Y axis`` = Token dimension (e.g., 481, 2435)
  - ``Z axis`` = Max absolute value ``|X|`` inside each pooled cell

Outputs:
  1. ``3d_bar_4panel_comparison.png``       — 4-panel 300-DPI 3D bar histogram (``ax.bar3d``)
  2. ``3d_surface_4panel_comparison.png``   — 4-panel 300-DPI high-res 3D surface landscape (``ax.plot_surface``)
  3. ``individual/3d_bar_<name>.png``       — Full-size 300-DPI 3D bar histogram per key tensor
  4. ``3d_interactive_real_tensors.html``   — Self-contained offline HTML5 3D rotatable viewer holding the real pooled data
"""

from __future__ import annotations

import argparse
import html
import json
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adapters import detect_adapter
from .visualizer import _save_fig, _setup_matplotlib, _txt, short_label

# Plain-Chinese friendly titles for common modules & operands (zero jargon)
_PLAIN_TITLE_MAP: Dict[Tuple[str, str], str] = {
    ("attn.wq_a", "activation"): "前向激活 wq_a（固定特征列竖墙）",
    ("attn.wq_b", "activation"): "前向激活 wq_b（固定特征列竖墙）",
    ("ffn.experts.down_proj", "activation"): "MoE 下投影激活（零散尖峰型）",
    ("ffn.experts.gate_up_proj", "activation"): "MoE 门控升维激活（较平稳型）",
    ("attn.wq_a", "activation_grad"): "反向梯度 wq_a（第 0 行与整行横墙）",
    ("attn.wq_b", "activation_grad"): "反向梯度 wq_b（行爆发 + 周期特征列）",
    ("ffn.experts.gate_up_proj", "activation_grad"): "反向梯度 gate_up（整行横墙型）",
    ("ffn.experts.down_proj", "activation_grad"): "反向梯度 moe.down（整行横墙型）",
    ("attn.wq_a", "weights"): "模型权重 wq_a（平整对照）",
    ("attn.wq_b", "weights"): "模型权重 wq_b（周期起伏对照）",
    ("ffn.experts.down_proj", "weights"): "模型权重 moe.down（平整对照）",
    ("ffn.experts.down_proj", "output_activation"): "MoE 下投影输出激活",
    ("ffn.experts.down_proj", "input_grad"): "MoE 下投影输入梯度 (dX)",
    ("ffn.experts.down_proj", "weight_grad"): "MoE 下投影权重梯度 (dW)",
    ("ffn.experts.gate_up_proj", "weights"): "模型权重 gate_up（平整对照）",
}


def _plain_title(module: str, operand: str) -> str:
    if (module, operand) in _PLAIN_TITLE_MAP:
        return _PLAIN_TITLE_MAP[(module, operand)]
    return short_label(module, operand)


def _safe_slug(module: str, operand: str) -> str:
    s = f"{module}_{operand}".replace(".", "_").replace("/", "_").replace(" ", "_")
    return "".join(ch for ch in s if ch.isalnum() or ch in ("_", "-"))


def max_abs_pool_2d_torch(
    tensor: Any,
    target_h: int = 26,
    target_w: int = 38,
    group_ends: Optional[List[int]] = None,
) -> Tuple[List[List[float]], Tuple[int, int], float, float, float]:
    """Compute exact Max-Abs 2D pooling on a PyTorch tensor so single outlier rows/columns never blur out.

    Returns ``(grid_h_by_w, (orig_M, orig_C), absmax, rms, median_abs)``.
    """
    import torch

    xf = tensor.detach().float()
    if xf.ndim == 1:
        xf = xf.unsqueeze(0)
    elif xf.ndim >= 3:
        # For 3D MoE weights [E, R, C], inspect Expert 0 to keep true 2D structure readable
        xf = xf[0] if xf.shape[0] <= 16 else xf.reshape(-1, xf.shape[-1])

    m, c = int(xf.shape[0]), int(xf.shape[1])
    if group_ends:
        last_end = max(0, min(m, int(group_ends[-1])))
        if 0 < last_end < m:
            xf = xf[:last_end]
            m = last_end

    finite = torch.isfinite(xf)
    if not bool(finite.all()):
        xf = torch.where(finite, xf, torch.zeros_like(xf))

    abs_x = xf.abs()
    absmax = float(abs_x.max().item()) if abs_x.numel() > 0 else 0.0
    rms = float(xf.pow(2).mean().sqrt().item()) if xf.numel() > 0 else 0.0
    flat = abs_x.reshape(-1)
    if flat.numel() > 1_000_000:
        stride = max(1, math.ceil(flat.numel() / 1_000_000))
        med_abs = float(flat[::stride].median().item())
    else:
        med_abs = float(flat.median().item()) if flat.numel() > 0 else 0.0

    eh = min(max(1, target_h), max(1, m))
    ew = min(max(1, target_w), max(1, c))

    # Step 1: exact max-abs pooling over rows -> (eh, c)
    row_pooled = torch.empty((eh, c), dtype=torch.float32, device=abs_x.device)
    for i in range(eh):
        r0 = int(i * m / eh)
        r1 = max(r0 + 1, int((i + 1) * m / eh))
        r1 = min(r1, m)
        row_pooled[i] = abs_x[r0:r1].amax(dim=0)

    # Step 2: exact max-abs pooling over cols -> (eh, ew)
    out = torch.empty((eh, ew), dtype=torch.float32, device=abs_x.device)
    for j in range(ew):
        c0 = int(j * c / ew)
        c1 = max(c0 + 1, int((j + 1) * c / ew))
        c1 = min(c1, c)
        out[:, j] = row_pooled[:, c0:c1].amax(dim=1)

    grid = [[round(float(v), 8) for v in row] for row in out.cpu().tolist()]
    return grid, (m, c), absmax, rms, med_abs


# ---------------------------------------------------------------------------
# Pure-Python 2D Bilinear Upsampling + Separable Gaussian Smoothing (Zero scipy)
# ---------------------------------------------------------------------------


def smooth_grid_2d(
    grid: Sequence[Sequence[float]],
    upsample: int = 2,
    sigma: float = 1.2,
) -> List[List[float]]:
    """Bilinearly upsample a 2D magnitude grid and apply separable 2D Gaussian smoothing (zero scipy dependency)."""
    h = len(grid)
    w = len(grid[0]) if h > 0 else 0
    if h == 0 or w == 0:
        return []

    # Step 1: Bilinear upsample for crisp, fluid 3D contours
    up = max(1, int(upsample))
    if up > 1 and h >= 2 and w >= 2:
        hu = (h - 1) * up + 1
        wu = (w - 1) * up + 1
        up_grid: List[List[float]] = [[0.0] * wu for _ in range(hu)]
        for i in range(hu):
            fy = i / up
            y0 = min(int(fy), h - 2)
            dy = fy - y0
            row0, row1 = grid[y0], grid[y0 + 1]
            out_r = up_grid[i]
            for j in range(wu):
                fx = j / up
                x0 = min(int(fx), w - 2)
                dx = fx - x0
                v0 = row0[x0] * (1.0 - dx) + row0[x0 + 1] * dx
                v1 = row1[x0] * (1.0 - dx) + row1[x0 + 1] * dx
                out_r[j] = v0 * (1.0 - dy) + v1 * dy
    else:
        up_grid = [[float(v) for v in row] for row in grid]
        hu, wu = h, w

    if sigma <= 1e-6:
        return up_grid

    # Step 2: 1D normalized Gaussian kernel (radius = ceil(3 * sigma))
    rad = max(1, int(math.ceil(3.0 * sigma)))
    kern = [math.exp(-0.5 * (d / sigma) ** 2) for d in range(-rad, rad + 1)]
    k_sum = sum(kern)
    kern = [k / k_sum for k in kern]

    # Step 3: Horizontal pass (clamped borders)
    tmp: List[List[float]] = [[0.0] * wu for _ in range(hu)]
    for i in range(hu):
        src = up_grid[i]
        dst = tmp[i]
        for j in range(wu):
            acc = 0.0
            for d_idx, kw in enumerate(kern):
                jj = j + d_idx - rad
                if jj < 0:
                    jj = 0
                elif jj >= wu:
                    jj = wu - 1
                acc += src[jj] * kw
            dst[j] = acc

    # Step 4: Vertical pass (clamped borders)
    out: List[List[float]] = [[0.0] * wu for _ in range(hu)]
    for i in range(hu):
        dst = out[i]
        for j in range(wu):
            acc = 0.0
            for d_idx, kw in enumerate(kern):
                ii = i + d_idx - rad
                if ii < 0:
                    ii = 0
                elif ii >= hu:
                    ii = hu - 1
                acc += tmp[ii][j] * kw
            dst[j] = acc
    return out


# ---------------------------------------------------------------------------
# Pure-Python Offline Interactive 3D Bar Histogram HTML Builder (Zero deps)
# ---------------------------------------------------------------------------


def build_interactive_3d_html(
    model_name: str,
    tensor_items: Sequence[Dict[str, Any]],
    out_html: str,
) -> str:
    """Write a self-contained, zero-dependency offline HTML5 3D rotatable bar histogram viewer with real data."""
    payload = [
        {
            "id": it["slug"],
            "label": it["label"],
            "title": it["title"],
            "shape": list(it["shape"]),
            "operand": it["operand"],
            "absmax": it["absmax"],
            "rms": it["rms"],
            "med_abs": it["med_abs"],
            "grid": it["bar_grid"],
        }
        for it in tensor_items
    ]
    data_json = json.dumps(payload, ensure_ascii=False)
    mname_esc = html.escape(model_name)

    doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{mname_esc} 真实数据 3D 离群值立体直方图</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Microsoft YaHei", "PingFang SC", sans-serif; background: #f1f5f9; color: #0f172a; }}
  .wrap {{ max-width: 1220px; margin: 0 auto; padding: 18px 16px 36px; }}
  .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 14px; padding: 16px 20px; margin-bottom: 14px; box-shadow: 0 3px 14px rgba(15,23,42,0.05); }}
  .hdr {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }}
  .hdr h1 {{ margin: 0 0 4px; font-size: 20px; }}
  .hdr p {{ margin: 0; font-size: 13px; color: #64748b; }}
  .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
  .tab {{ border: 1px solid #cbd5e1; background: #ffffff; color: #334155; padding: 7px 13px; border-radius: 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .tab.active {{ background: #2563eb; color: #ffffff; border-color: #2563eb; }}
  .controls {{ display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px; padding-bottom: 10px; border-bottom: 1px solid #e2e8f0; margin-bottom: 12px; font-size: 12px; color: #475569; }}
  .btn {{ border: 1px solid #cbd5e1; background: #f8fafc; color: #0f172a; padding: 5px 11px; border-radius: 8px; font-size: 12px; cursor: pointer; font-weight: 600; }}
  .btn:hover {{ background: #e2e8f0; }}
  .btn.active {{ background: #2563eb; color: #ffffff; border-color: #2563eb; }}
  canvas {{ width: 100%; height: 500px; display: block; border-radius: 10px; border: 1px solid #e2e8f0; background: #f8fafc; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 10px; font-size: 12.5px; color: #475569; }}
  .meta-bar strong {{ color: #0f172a; }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card hdr">
    <div>
      <h1>{mname_esc} 真实张量 3D 离群值立体直方图（Max-Abs 池化保真）</h1>
      <p>X 轴 = 特征通道维 (Channel) · Y 轴 = 词维度 (Token) · Z 轴 = 格子内最大绝对值 |X| · 按住鼠标可 360° 旋转</p>
    </div>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      <button class="btn" id="b-reset">默认视角</button>
      <button class="btn" id="b-top">俯视平面</button>
      <button class="btn" id="b-col">正看特征列</button>
      <button class="btn" id="b-row">正看词行</button>
      <button class="btn" id="b-smooth">开启高斯平滑</button>
      <button class="btn" id="b-log">切换对数高度</button>
    </div>
  </div>

  <div class="tabs" id="tabs"></div>

  <div class="card">
    <div class="controls">
      <div id="cur-title" style="font-size:15px;font-weight:700;color:#0f172a;"></div>
      <div style="display:flex;align-items:center;gap:12px;flex-wrap:wrap;">
        <label>高度缩放 <input id="z-scale" type="range" min="0.5" max="1.8" step="0.05" value="1.05" /></label>
        <span><i style="display:inline-block;width:11px;height:11px;background:#3b82f6;border-radius:2px;"></i> 正常</span>
        <span><i style="display:inline-block;width:11px;height:11px;background:#f59e0b;border-radius:2px;"></i> 偏大</span>
        <span><i style="display:inline-block;width:11px;height:11px;background:#dc2626;border-radius:2px;"></i> 极端大数</span>
      </div>
    </div>
    <canvas id="cv"></canvas>
    <div class="meta-bar" id="meta-bar"></div>
  </div>
</div>

<script>
(function () {{
  const ITEMS = {data_json};
  if (!ITEMS.length) return;
  const cv = document.getElementById('cv');
  const ctx = cv.getContext('2d');
  const tabsEl = document.getElementById('tabs');
  const titleEl = document.getElementById('cur-title');
  const metaEl = document.getElementById('meta-bar');
  const zSlider = document.getElementById('z-scale');
  const logBtn = document.getElementById('b-log');
  const smoothBtn = document.getElementById('b-smooth');

  let idx = 0, yaw = -0.68, pitch = 0.54, zScale = 1.05, useLog = false, useSmooth = false;
  let dragging = false, lx = 0, ly = 0;

  function gaussianSmooth2D(g, sigma) {{
    const H = g.length, W = g[0].length;
    const rad = Math.max(1, Math.ceil(3 * sigma));
    const kern = [];
    let ks = 0;
    for (let d = -rad; d <= rad; d++) {{ const v = Math.exp(-0.5 * (d / sigma) ** 2); kern.push(v); ks += v; }}
    for (let k = 0; k < kern.length; k++) kern[k] /= ks;
    const tmp = Array.from({{ length: H }}, () => Array(W).fill(0));
    for (let i = 0; i < H; i++) {{
      for (let j = 0; j < W; j++) {{
        let s = 0;
        for (let k = 0; k < kern.length; k++) {{
          const jj = Math.max(0, Math.min(W - 1, j + k - rad));
          s += g[i][jj] * kern[k];
        }}
        tmp[i][j] = s;
      }}
    }}
    const out = Array.from({{ length: H }}, () => Array(W).fill(0));
    for (let i = 0; i < H; i++) {{
      for (let j = 0; j < W; j++) {{
        let s = 0;
        for (let k = 0; k < kern.length; k++) {{
          const ii = Math.max(0, Math.min(H - 1, i + k - rad));
          s += tmp[ii][j] * kern[k];
        }}
        out[i][j] = s;
      }}
    }}
    return out;
  }}

  ITEMS.forEach((it, i) => {{
    const b = document.createElement('button');
    b.className = 'tab';
    b.textContent = it.label;
    b.onclick = () => {{ idx = i; syncTabs(); draw(); }};
    tabsEl.appendChild(b);
  }});
  const tabBtns = Array.from(tabsEl.querySelectorAll('.tab'));

  function syncTabs() {{
    tabBtns.forEach((b, i) => b.classList.toggle('active', i === idx));
    const it = ITEMS[idx];
    titleEl.textContent = it.title + '   [' + it.shape[0] + ' × ' + it.shape[1] + ']';
    const ratio = it.rms > 0 ? (it.absmax / it.rms).toFixed(1) : '0';
    metaEl.innerHTML =
      '<span>原始形状：<strong>' + it.shape[0] + ' 行 × ' + it.shape[1] + ' 列</strong></span>' +
      '<span>最大绝对值 AbsMax：<strong>' + it.absmax.toExponential(2) + '</strong></span>' +
      '<span>典型幅值 RMS：<strong>' + it.rms.toExponential(2) + '</strong></span>' +
      '<span>峰值 / RMS：<strong>' + ratio + '×</strong></span>' +
      '<span>显示模式：<strong>' + (useLog ? '对数高度' : '真实线性高度') + (useSmooth ? ' + 高斯平滑' : '（原始尖峰）') + '</strong></span>';
  }}

  function heightColor(t, shade) {{
    let r, g, b;
    t = Math.max(0, Math.min(1, t));
    if (t < 0.35) {{
      const u = t / 0.35;
      r = 59 + u * (14 - 59); g = 130 + u * (165 - 130); b = 246 + u * (233 - 246);
    }} else if (t < 0.68) {{
      const u = (t - 0.35) / 0.33;
      r = 14 + u * (245 - 14); g = 165 + u * (158 - 165); b = 233 + u * (11 - 233);
    }} else {{
      const u = (t - 0.68) / 0.32;
      r = 245 + u * (220 - 245); g = 158 + u * (38 - 158); b = 11 + u * (38 - 11);
    }}
    return 'rgb(' + Math.round(r * shade) + ',' + Math.round(g * shade) + ',' + Math.round(b * shade) + ')';
  }}

  function drawPoly(pts, fill, stroke) {{
    ctx.beginPath();
    ctx.moveTo(pts[0].sx, pts[0].sy);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].sx, pts[i].sy);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    if (stroke) {{ ctx.strokeStyle = stroke; ctx.lineWidth = 0.5; ctx.stroke(); }}
  }}

  function draw() {{
    const it = ITEMS[idx];
    const grid = useSmooth ? gaussianSmooth2D(it.grid, 1.0) : it.grid;
    const NY = grid.length, NX = grid[0].length;
    const dpr = window.devicePixelRatio || 1;
    const rect = cv.getBoundingClientRect();
    const W = Math.max(360, Math.floor(rect.width)), H = Math.max(360, Math.floor(rect.height));
    if (cv.width !== W * dpr || cv.height !== H * dpr) {{ cv.width = W * dpr; cv.height = H * dpr; }}
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, W, H);

    let vmax = 1e-12;
    const rmsSafe = Math.max(it.rms, 1e-12);
    const normGrid = grid.map(row => row.map(v => {{
      const h = useLog ? Math.log1p(v / rmsSafe) : v;
      if (h > vmax) vmax = h;
      return h;
    }}));

    const cx = W * 0.5, cy = H * 0.56, scale = Math.min(W * 0.29, H * 0.48);
    function proj(x, y, z) {{
      const nx = (x / NX - 0.5) * 2.25;
      const ny = (y / NY - 0.5) * 1.85;
      const nz = z * 1.15 * zScale;
      const cyw = Math.cos(yaw), syw = Math.sin(yaw);
      const rx = nx * cyw - ny * syw, ry = nx * syw + ny * cyw;
      const cp = Math.cos(pitch), sp = Math.sin(pitch);
      const py = ry * sp - nz * cp, depth = ry * cp + nz * sp;
      const persp = 4.2 / (4.2 + depth * 0.45);
      return {{ sx: cx + rx * scale * persp, sy: cy + py * scale * persp + scale * 0.16, depth }};
    }}

    drawPoly([proj(0,0,0), proj(NX,0,0), proj(NX,NY,0), proj(0,NY,0)], 'rgba(148,163,184,0.12)', '#cbd5e1');

    const bars = [];
    for (let y = 0; y < NY; y++) {{
      for (let x = 0; x < NX; x++) {{
        const c = proj(x + 0.5, y + 0.5, 0);
        bars.push({{ x, y, h: normGrid[y][x] / vmax, depth: c.depth }});
      }}
    }}
    bars.sort((a, b) => b.depth - a.depth);

    const gap = 0.12, sinY = Math.sin(yaw), cosY = Math.cos(yaw);
    bars.forEach(bar => {{
      const x0 = bar.x + gap, x1 = bar.x + 1 - gap, y0 = bar.y + gap, y1 = bar.y + 1 - gap, h = bar.h;
      const b00 = proj(x0,y0,0), b10 = proj(x1,y0,0), b11 = proj(x1,y1,0), b01 = proj(x0,y1,0);
      const t00 = proj(x0,y0,h), t10 = proj(x1,y0,h), t11 = proj(x1,y1,h), t01 = proj(x0,y1,h);
      if (cosY >= 0) drawPoly([b00,b10,t10,t00], heightColor(h, 0.78), null);
      else drawPoly([b01,b11,t11,t01], heightColor(h, 0.78), null);
      if (sinY >= 0) drawPoly([b00,b01,t01,t00], heightColor(h, 0.64), null);
      else drawPoly([b10,b11,t11,t10], heightColor(h, 0.64), null);
      drawPoly([t00,t10,t11,t01], heightColor(h, 1.0), 'rgba(15,23,42,0.10)');
    }});

    ctx.font = 'bold 12px sans-serif';
    ctx.fillStyle = '#0f172a';
    const xLbl = it.operand === 'weights' ? 'X 轴：输出通道维 (0 → ' + it.shape[1] + ')' : 'X 轴：特征通道维 Channel (0 → ' + it.shape[1] + ')';
    const yLbl = it.operand === 'weights' ? 'Y 轴：输入通道维 (0 → ' + it.shape[0] + ')' : 'Y 轴：词维度 Token (0 → ' + it.shape[0] + ')';
    const px = proj(NX * 0.5, -2.0, 0), py = proj(NX + 2.6, NY * 0.5, 0);
    ctx.textAlign = 'center';
    ctx.fillText(xLbl, px.sx, Math.min(H - 12, px.sy + 14));
    ctx.fillText(yLbl, Math.max(100, Math.min(W - 100, py.sx)), Math.min(H - 12, py.sy + 10));
    ctx.textAlign = 'left'; ctx.fillStyle = '#475569';
    ctx.fillText('Z 轴最大高度 = ' + it.absmax.toExponential(2), 14, 24);
  }}

  document.getElementById('b-reset').onclick = () => {{ yaw = -0.68; pitch = 0.54; draw(); }};
  document.getElementById('b-top').onclick = () => {{ yaw = 0.0; pitch = 1.48; draw(); }};
  document.getElementById('b-col').onclick = () => {{ yaw = 0.0; pitch = 0.22; draw(); }};
  document.getElementById('b-row').onclick = () => {{ yaw = -1.55; pitch = 0.22; draw(); }};
  smoothBtn.onclick = () => {{ useSmooth = !useSmooth; smoothBtn.classList.toggle('active', useSmooth); smoothBtn.textContent = useSmooth ? '关闭高斯平滑' : '开启高斯平滑'; syncTabs(); draw(); }};
  logBtn.onclick = () => {{ useLog = !useLog; logBtn.classList.toggle('active', useLog); syncTabs(); draw(); }};
  zSlider.oninput = () => {{ zScale = parseFloat(zSlider.value); draw(); }};

  cv.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; cv.setPointerCapture(e.pointerId); }});
  cv.addEventListener('pointermove', e => {{
    if (!dragging) return;
    yaw += (e.clientX - lx) * 0.008;
    pitch = Math.max(0.12, Math.min(1.52, pitch + (e.clientY - ly) * 0.008));
    lx = e.clientX; ly = e.clientY;
    draw();
  }});
  cv.addEventListener('pointerup', () => {{ dragging = false; }});
  cv.addEventListener('pointercancel', () => {{ dragging = false; }});
  window.addEventListener('resize', draw);

  syncTabs();
  draw();
}})();
</script>
</body>
</html>
"""
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_html


# ---------------------------------------------------------------------------
# Matplotlib 300-DPI 3D Bar Histogram & 3D Surface Renderer
# ---------------------------------------------------------------------------


def _style_3d_axis(
    ax: Any,
    shape: Tuple[int, int],
    operand: str,
    title: str,
    lang: str,
    elev: float = 28.0,
    azim: float = -52.0,
) -> None:
    m, c = shape
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.fill = True
        pane.set_facecolor((0.97, 0.98, 0.99, 0.92))
        pane.set_edgecolor((0.84, 0.88, 0.92, 1.0))
    ax.grid(True, linestyle=":", linewidth=0.5, alpha=0.55)
    x_lbl = _txt(lang, f"输出通道维 (0..{c})", f"Out Channel (0..{c})") if operand == "weights" else _txt(lang, f"特征通道维 Channel (0..{c})", f"Channel (0..{c})")
    y_lbl = _txt(lang, f"输入通道维 (0..{m})", f"In Channel (0..{m})") if operand == "weights" else _txt(lang, f"词维度 Token (0..{m})", f"Token (0..{m})")
    ax.set_xlabel(x_lbl, fontsize=9.0, labelpad=6)
    ax.set_ylabel(y_lbl, fontsize=9.0, labelpad=6)
    ax.set_zlabel(_txt(lang, "最大绝对值 |X|", "Max |X|"), fontsize=9.0, labelpad=4)
    ax.set_title(title, fontsize=11.0, fontweight="bold", pad=8)
    ax.tick_params(labelsize=7.8)
    ax.view_init(elev=elev, azim=azim)
    try:
        ax.set_box_aspect((1.28, 1.0, 0.72))
    except Exception:
        pass


def _draw_bar3d_on_axis(ax: Any, grid: List[List[float]], shape: Tuple[int, int], cmap: Any) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    arr = np.array(grid, dtype=float)
    h, w = arr.shape
    m, c = shape
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    x_pos = xs.ravel() * (c / max(w, 1))
    y_pos = ys.ravel() * (m / max(h, 1))
    z_pos = np.zeros_like(x_pos, dtype=float)
    dz = arr.ravel()
    dx = np.full_like(x_pos, (c / max(w, 1)) * 0.84, dtype=float)
    dy = np.full_like(y_pos, (m / max(h, 1)) * 0.84, dtype=float)

    vmax = max(float(dz.max()), 1e-12)
    norm = plt.Normalize(vmin=0.0, vmax=vmax)
    colors = cmap(norm(dz))
    ax.bar3d(x_pos, y_pos, z_pos, dx, dy, dz, color=colors, shade=True, edgecolor="none")


def _draw_surface3d_on_axis(ax: Any, grid: List[List[float]], shape: Tuple[int, int], cmap: Any) -> None:
    import numpy as np

    arr = np.array(grid, dtype=float)
    h, w = arr.shape
    m, c = shape
    X, Y = np.meshgrid(np.linspace(0, c, w), np.linspace(0, m, h))
    ax.plot_surface(
        X,
        Y,
        arr,
        cmap=cmap,
        rstride=1,
        cstride=1,
        linewidth=0.12,
        edgecolor=(0.15, 0.2, 0.3, 0.22),
        antialiased=True,
        shade=True,
    )


def _draw_smooth_surface3d_on_axis(
    ax: Any,
    grid: List[List[float]],
    shape: Tuple[int, int],
    cmap: Any,
    upsample: int = 2,
    sigma: float = 1.2,
    show_floor_contour: bool = True,
) -> None:
    """Draw a silky bilinear-upsampled + Gaussian-smoothed 3D surface with optional floor contour projection."""
    import numpy as np

    sm = smooth_grid_2d(grid, upsample=upsample, sigma=sigma)
    arr = np.array(sm, dtype=float)
    h, w = arr.shape
    m, c = shape
    X, Y = np.meshgrid(np.linspace(0, c, w), np.linspace(0, m, h))
    vmin, vmax = float(arr.min()), float(arr.max())

    ax.plot_surface(
        X,
        Y,
        arr,
        cmap=cmap,
        rstride=1,
        cstride=1,
        linewidth=0.0,
        antialiased=True,
        shade=True,
        alpha=0.94,
    )
    if show_floor_contour and vmax > vmin + 1e-12:
        ax.contourf(X, Y, arr, zdir="z", offset=0.0, levels=12, cmap=cmap, alpha=0.35)
    if vmax > 0.0:
        ax.set_zlim(0.0, vmax * 1.08)


def _select_hero_four(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Pick the 4 most contrasting spatial archetypes for the 4-panel comparison figure."""
    wanted = [
        ("attn.wq_a", "activation"),
        ("attn.wq_a", "activation_grad"),
        ("ffn.experts.down_proj", "activation"),
        ("attn.wq_a", "weights"),
    ]
    chosen: List[Dict[str, Any]] = []
    used = set()
    for mod, op in wanted:
        hit = next((it for it in items if it["module"] == mod and it["operand"] == op), None)
        if hit is not None:
            chosen.append(hit)
            used.add(hit["slug"])
    if len(chosen) < 4:
        # Fallback for Qwen or subsets: pick 1 act, 1 grad, 1 highest-peak act/grad, 1 weights
        for it in items:
            if it["slug"] not in used:
                chosen.append(it)
                used.add(it["slug"])
            if len(chosen) >= 4:
                break
    return chosen[:4]


def generate_3d_outlier_visuals(
    root: str,
    out_dir: str,
    fmt: str = "auto",
    precision: str = "bf16",
    step: str = "step_0030",
    rank: str = "rank_0",
    layer: str = "layer_00",
    entry_snapshot: Optional[str] = None,
    device: str = "cuda",
    bar_grid: Tuple[int, int] = (24, 34),
    surf_grid: Tuple[int, int] = (56, 76),
    smooth_sigma: float = 1.2,
    elev: float = 28.0,
    azim: float = -52.0,
    lang: str = "auto",
    dpi: int = 300,
    no_png: bool = False,
) -> Dict[str, Any]:
    """Load real dump tensors and generate 3D bar histograms, raw & smoothed 3D surface plots, and an offline interactive 3D HTML viewer."""
    from .metrics import normalize_device

    dev = normalize_device(device)
    adapter = detect_adapter(
        root=root,
        fmt=fmt,
        entry_snapshot=entry_snapshot,
        precisions=[precision],
        steps=[step],
        ranks=[rank],
        layers=[layer],
    )
    model_name = adapter.model_name()
    units = adapter.discover_units()
    if not units and adapter.format_name != "dsv41":
        adapter = detect_adapter(root=root, fmt=fmt, entry_snapshot=entry_snapshot, steps=None, ranks=None, layers=None)
        units = adapter.discover_units()
        if adapter.format_name == "kimi_gmm" and len(units) > 1:
            units = units[:1]
    print(f"[3d] Format={adapter.format_name} | Model={model_name} | Loading {len(units)} units on {dev}")

    items_by_mo: Dict[Tuple[str, str], Dict[str, Any]] = {}
    role_prio = {"forward": 0, "dgrad_and_wgrad": 1, "dgrad": 2, "wgrad": 3}

    for u in units:
        for t_item in adapter.iter_unit_tensors(u, device=dev):
            ident = t_item.identity
            mod = str(ident.get("module", "unknown"))
            op = str(ident.get("operand", "unknown"))
            rp = role_prio.get(str(ident.get("consumer_role", "forward")), 9)
            key = (mod, op)
            if key in items_by_mo and rp >= items_by_mo[key]["_rp"]:
                continue

            b_grid, shape, absmax, rms, med_abs = max_abs_pool_2d_torch(
                t_item.tensor, target_h=bar_grid[0], target_w=bar_grid[1], group_ends=t_item.group_ends
            )
            s_grid, _, _, _, _ = max_abs_pool_2d_torch(
                t_item.tensor, target_h=surf_grid[0], target_w=surf_grid[1], group_ends=t_item.group_ends
            )
            items_by_mo[key] = {
                "_rp": rp,
                "module": mod,
                "operand": op,
                "label": short_label(mod, op),
                "title": _plain_title(mod, op),
                "slug": _safe_slug(mod, op),
                "shape": shape,
                "absmax": absmax,
                "rms": rms,
                "med_abs": med_abs,
                "bar_grid": b_grid,
                "surf_grid": s_grid,
            }

    op_ord = {"activation": 0, "activation_grad": 1, "weights": 2}
    items = sorted(items_by_mo.values(), key=lambda x: (op_ord.get(x["operand"], 9), x["module"]))
    if not items:
        raise RuntimeError(f"No tensors found under {root} for precision={precision}, step={step}, rank={rank}, layer={layer}")

    os.makedirs(out_dir, exist_ok=True)
    html_path = build_interactive_3d_html(
        model_name=model_name,
        tensor_items=items[:12],
        out_html=os.path.join(out_dir, "3d_interactive_real_tensors.html"),
    )

    png_paths: Dict[str, str] = {}
    if not no_png:
        import matplotlib.pyplot as plt

        eff_lang = _setup_matplotlib(lang)
        cmap = plt.get_cmap("coolwarm")
        hero4 = _select_hero_four(items)

        # 1. 4-panel 3D Bar Histogram
        fig = plt.figure(figsize=(16.5, 11.4))
        for i, it in enumerate(hero4):
            ax = fig.add_subplot(2, 2, i + 1, projection="3d")
            _draw_bar3d_on_axis(ax, it["bar_grid"], it["shape"], cmap)
            sub_t = f"{it['title']}\n[{it['shape'][0]}×{it['shape'][1]}]  AbsMax={it['absmax']:.2e} ({it['absmax']/max(it['rms'],1e-12):.1f}× RMS)"
            _style_3d_axis(ax, it["shape"], it["operand"], sub_t, eff_lang, elev=elev, azim=azim)
        fig.suptitle(
            _txt(eff_lang, f"{model_name} 真实张量 3D 离群值立体直方图对比（{step} · {layer}）", f"{model_name} Real Tensor 3D Bar Histograms ({step} · {layer})"),
            fontsize=14.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        png_paths["bar_4panel"] = _save_fig(fig, os.path.join(out_dir, "3d_bar_4panel_comparison.png"), dpi)

        # 2. 4-panel Raw 3D Fine Surface Landscape
        fig = plt.figure(figsize=(16.5, 11.4))
        for i, it in enumerate(hero4):
            ax = fig.add_subplot(2, 2, i + 1, projection="3d")
            _draw_surface3d_on_axis(ax, it["surf_grid"], it["shape"], cmap)
            sub_t = f"{it['title']}\n[{it['shape'][0]}×{it['shape'][1]}]  AbsMax={it['absmax']:.2e} ({it['absmax']/max(it['rms'],1e-12):.1f}× RMS)"
            _style_3d_axis(ax, it["shape"], it["operand"], sub_t, eff_lang, elev=elev, azim=azim)
        fig.suptitle(
            _txt(eff_lang, f"{model_name} 真实张量 3D 离群值原始曲面图（{step} · {layer}）", f"{model_name} Real Tensor Raw 3D Surfaces ({step} · {layer})"),
            fontsize=14.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        png_paths["surface_4panel"] = _save_fig(fig, os.path.join(out_dir, "3d_surface_4panel_comparison.png"), dpi)

        # 3. 4-panel Smoothed 3D Terrain Surface + Floor Contour Projection (Presentation-grade!)
        fig = plt.figure(figsize=(16.5, 11.4))
        for i, it in enumerate(hero4):
            ax = fig.add_subplot(2, 2, i + 1, projection="3d")
            _draw_smooth_surface3d_on_axis(ax, it["surf_grid"], it["shape"], cmap, upsample=2, sigma=smooth_sigma, show_floor_contour=True)
            sub_t = f"{it['title']}\n[{it['shape'][0]}×{it['shape'][1]}]  平滑曲面 + 底面等高线 (σ={smooth_sigma})"
            _style_3d_axis(ax, it["shape"], it["operand"], sub_t, eff_lang, elev=elev, azim=azim)
        fig.suptitle(
            _txt(eff_lang, f"{model_name} 真实张量 3D 平滑山峰地形图 + 底面等高线（{step} · {layer}）", f"{model_name} Smoothed 3D Terrain Surfaces + Floor Contours ({step} · {layer})"),
            fontsize=14.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        png_paths["smooth_surface_4panel"] = _save_fig(fig, os.path.join(out_dir, "3d_smooth_surface_4panel_comparison.png"), dpi)

        # 4. Raw vs Smoothed Side-by-Side Comparison on Top-2 contrasting tensors (Forward wall + MoE spike or Grad wall)
        pair2 = hero4[:2]
        if len(pair2) >= 1:
            fig = plt.figure(figsize=(16.0, 5.6 * len(pair2)))
            for row_i, it in enumerate(pair2):
                ax_l = fig.add_subplot(len(pair2), 2, row_i * 2 + 1, projection="3d")
                _draw_surface3d_on_axis(ax_l, it["surf_grid"], it["shape"], cmap)
                _style_3d_axis(
                    ax_l,
                    it["shape"],
                    it["operand"],
                    _txt(eff_lang, f"原始细节：{it['title']}", f"Raw: {it['title']}"),
                    eff_lang,
                    elev=elev,
                    azim=azim,
                )
                ax_r = fig.add_subplot(len(pair2), 2, row_i * 2 + 2, projection="3d")
                _draw_smooth_surface3d_on_axis(ax_r, it["surf_grid"], it["shape"], cmap, upsample=2, sigma=smooth_sigma, show_floor_contour=True)
                _style_3d_axis(
                    ax_r,
                    it["shape"],
                    it["operand"],
                    _txt(eff_lang, f"平滑地形 + 等高线 (σ={smooth_sigma})：{it['title']}", f"Smoothed (σ={smooth_sigma}): {it['title']}"),
                    eff_lang,
                    elev=elev,
                    azim=azim,
                )
            fig.suptitle(
                _txt(eff_lang, f"{model_name} 原始 3D 曲面 vs 高斯平滑地形图对照（{step} · {layer}）", f"{model_name} Raw vs Smoothed 3D Surface Comparison"),
                fontsize=14.0,
                fontweight="bold",
                y=0.99,
            )
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            png_paths["raw_vs_smooth"] = _save_fig(fig, os.path.join(out_dir, "3d_raw_vs_smooth_comparison.png"), dpi)

        # 5. Individual large hero 3D bar & smooth surface charts for up to 8 key tensors
        indiv_dir = os.path.join(out_dir, "individual")
        indiv_sm_dir = os.path.join(out_dir, "individual_smooth")
        os.makedirs(indiv_dir, exist_ok=True)
        os.makedirs(indiv_sm_dir, exist_ok=True)
        for it in items[:8]:
            fig = plt.figure(figsize=(10.5, 7.6))
            ax = fig.add_subplot(1, 1, 1, projection="3d")
            _draw_bar3d_on_axis(ax, it["bar_grid"], it["shape"], cmap)
            sub_t = f"{model_name} · {it['title']}\n形状={it['shape'][0]}×{it['shape'][1]}  |  AbsMax={it['absmax']:.2e}  |  RMS={it['rms']:.2e}  |  峰值/RMS={it['absmax']/max(it['rms'],1e-12):.1f}×"
            _style_3d_axis(ax, it["shape"], it["operand"], sub_t, eff_lang, elev=elev, azim=azim)
            fig.tight_layout()
            png_paths[it["slug"]] = _save_fig(fig, os.path.join(indiv_dir, f"3d_bar_{it['slug']}.png"), dpi)

            fig_s = plt.figure(figsize=(10.5, 7.6))
            ax_s = fig_s.add_subplot(1, 1, 1, projection="3d")
            _draw_smooth_surface3d_on_axis(ax_s, it["surf_grid"], it["shape"], cmap, upsample=2, sigma=smooth_sigma, show_floor_contour=True)
            sub_ts = f"{model_name} · {it['title']}（平滑地形 + 底面等高线, σ={smooth_sigma}）\n形状={it['shape'][0]}×{it['shape'][1]}  |  原始 AbsMax={it['absmax']:.2e}  |  峰值/RMS={it['absmax']/max(it['rms'],1e-12):.1f}×"
            _style_3d_axis(ax_s, it["shape"], it["operand"], sub_ts, eff_lang, elev=elev, azim=azim)
            fig_s.tight_layout()
            png_paths[f"{it['slug']}_smooth"] = _save_fig(fig_s, os.path.join(indiv_sm_dir, f"3d_smooth_{it['slug']}.png"), dpi)

    print(
        f"[3d] Done! Generated {len(png_paths)} 3D PNGs + interactive rotatable HTML:\n"
        f"  - Interactive 3D HTML       : {html_path}\n"
        f"  - 4-Panel 3D Bars           : {png_paths.get('bar_4panel', 'skipped')}\n"
        f"  - 4-Panel Raw 3D Surface    : {png_paths.get('surface_4panel', 'skipped')}\n"
        f"  - 4-Panel Smooth 3D Terrain : {png_paths.get('smooth_surface_4panel', 'skipped')}\n"
        f"  - Raw vs Smooth Comparison  : {png_paths.get('raw_vs_smooth', 'skipped')}\n"
        f"  - Individual Bar / Smooth   : {os.path.join(out_dir, 'individual')} & individual_smooth"
    )
    return {
        "interactive_html": html_path,
        "pngs": png_paths,
        "num_tensors": len(items),
    }


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(
        description="Render 3D bar histograms, raw & smoothed 3D surface landscapes, and an interactive rotatable 3D HTML viewer."
    )
    ap.add_argument("--root", required=True, help="Dump root directory (DeepSeek dsv41 or Qwen ctlab_manifest)")
    ap.add_argument("--out-dir", default="./output/dpsk_3d_viz", help="Output directory for 3D PNGs and interactive HTML")
    ap.add_argument("--format", default="auto", choices=["auto", "dsv41", "ctlab_manifest", "kimi_gmm", "generic"])
    ap.add_argument("--precision", default="bf16", help="Precision slice (default: bf16)")
    ap.add_argument("--step", default="step_0030", help="Step directory (default: step_0030)")
    ap.add_argument("--rank", default="rank_0", help="Rank directory (default: rank_0)")
    ap.add_argument("--layer", default="layer_00", help="Layer directory (default: layer_00)")
    ap.add_argument("--entry-snapshot", default=None, help="Optional entry_snapshot dir for DeepSeek .pt dumps")
    ap.add_argument("--device", default="cuda", help="Compute device (cuda / cuda:0 / cpu)")
    ap.add_argument("--smooth-sigma", type=float, default=1.2, help="Gaussian smoothing sigma for smoothed 3D surfaces (default: 1.2)")
    ap.add_argument("--elev", type=float, default=28.0, help="3D camera elevation angle in degrees (default: 28)")
    ap.add_argument("--azim", type=float, default=-52.0, help="3D camera azimuth angle in degrees (default: -52)")
    ap.add_argument("--lang", default="auto", choices=["auto", "zh", "en"])
    ap.add_argument("--dpi", type=int, default=300)
    ap.add_argument("--no-png", action="store_true", help="Generate only the offline interactive 3D HTML viewer without matplotlib")
    args = ap.parse_args(argv)

    generate_3d_outlier_visuals(
        root=args.root,
        out_dir=args.out_dir,
        fmt=args.format,
        precision=args.precision,
        step=args.step,
        rank=args.rank,
        layer=args.layer,
        entry_snapshot=args.entry_snapshot,
        device=args.device,
        smooth_sigma=args.smooth_sigma,
        elev=args.elev,
        azim=args.azim,
        lang=args.lang,
        dpi=args.dpi,
        no_png=args.no_png,
    )


if __name__ == "__main__":
    main()
