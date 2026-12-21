"""Universal statistical indicators and plain-language metric glossary for LLM operand analysis.

Computes classic, model-agnostic exploratory data analysis (EDA) statistics directly from
any analyzed ``profiles.json`` entry (pure Python, no PyTorch/NumPy required):
  - Location & spread: Mean, Median (P50), Std, RMS, IQR, MAD, Range, Quantile ladder (P0.1..P99.99)
  - Sign & sparsity: Positive%, Negative%, Exact-Zero%, Near-Zero%
  - Outlier rates: >3σ, >5σ, >6σ, >10σ, and classic Tukey 1.5×IQR boxplot outlier rate
  - Normality tests: Kolmogorov-Smirnov (KS) distance & normalized Wasserstein-1 (W1) vs Gaussian
  - Energy concentration (Pareto): Top 0.1% / 1% / 5% largest elements' share of total signal energy (∑x²)
  - Scale spread: Global dynamic range (bits) & Shannon entropy of binary exponents

Also provides ``METRIC_GLOSSARY`` with plain-Chinese explanations, normal reference baselines,
and hardware/quantization risk signals for every universal and specialized metric.
"""

from __future__ import annotations

import html
import math
from typing import Any, Dict, List, Sequence, Tuple


def norm_cdf(z: float) -> float:
    """Standard Normal CDF Φ(z)."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the inverse Standard Normal CDF Φ⁻¹(p) (<1.15e-9 error)."""
    p = min(max(float(p), 1e-12), 1.0 - 1e-12)
    a = (
        -3.969683028665376e01,
        2.209460984245205e02,
        -2.759285104469687e02,
        1.383577518672690e02,
        -3.066479806614716e01,
        2.506628277459239e00,
    )
    b = (
        -5.447609879822406e01,
        1.615858368580409e02,
        -1.556989798598866e02,
        6.680131188771972e01,
        -1.328068155288572e01,
    )
    c = (
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e00,
        -2.549732539343734e00,
        4.374664141464968e00,
        2.938163982698783e00,
    )
    d = (
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e00,
        3.754408661907416e00,
    )
    plow = 0.02425
    phigh = 1.0 - plow
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
    )


def gaussian_pareto_energy_share(top_frac: float) -> float:
    """Exact fraction of total energy E[Z²]=1 carried by the top ``top_frac`` largest |Z| of N(0,1)."""
    f = min(max(float(top_frac), 0.0), 1.0)
    if f <= 0.0:
        return 0.0
    if f >= 1.0:
        return 1.0
    z = norm_ppf(1.0 - 0.5 * f)
    phi = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    return min(1.0, max(0.0, 2.0 * (z * phi + 0.5 * f)))


def _interp_linear(xs: Sequence[float], ys: Sequence[float], x_val: float) -> float:
    if not xs:
        return 0.0
    if x_val <= xs[0]:
        return float(ys[0])
    if x_val >= xs[-1]:
        return float(ys[-1])
    lo, hi = 0, len(xs) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if xs[mid] <= x_val:
            lo = mid
        else:
            hi = mid
    span = xs[hi] - xs[lo]
    if span <= 1e-15:
        return float(ys[hi])
    t = (x_val - xs[lo]) / span
    return float(ys[lo] + t * (ys[hi] - ys[lo]))


def _interp_quantile(probs: Sequence[float], quants: Sequence[float], p: float) -> float:
    if not probs:
        return 0.0
    if p <= probs[0]:
        return float(quants[0])
    if p >= probs[-1]:
        return float(quants[-1])
    lo, hi = 0, len(probs) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if probs[mid] <= p:
            lo = mid
        else:
            hi = mid
    span = probs[hi] - probs[lo]
    if span <= 1e-15:
        return float(quants[hi])
    p_lo, p_hi = probs[lo], probs[hi]
    if p_lo > 0.0 and p_hi <= 0.02 and p_hi > p_lo and p > 0.0:
        t = (math.log(p) - math.log(p_lo)) / (math.log(p_hi) - math.log(p_lo))
    elif p_lo >= 0.98 and p_hi < 1.0 and p_hi > p_lo and p < 1.0:
        s_lo, s_hi, s_p = 1.0 - p_lo, 1.0 - p_hi, 1.0 - p
        t = (math.log(s_p) - math.log(s_lo)) / (math.log(s_hi) - math.log(s_lo))
    else:
        t = (p - p_lo) / span
    return float(quants[lo] + t * (quants[hi] - quants[lo]))


def _interp_cdf(probs: Sequence[float], quants: Sequence[float], x_val: float) -> float:
    if not probs:
        return 0.5
    if x_val <= quants[0]:
        return 0.0
    if x_val >= quants[-1]:
        return 1.0
    lo, hi = 0, len(quants) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if quants[mid] <= x_val:
            lo = mid
        else:
            hi = mid
    span = quants[hi] - quants[lo]
    if span <= 1e-15:
        return float(probs[hi])
    t = (x_val - quants[lo]) / span
    p_lo, p_hi = probs[lo], probs[hi]
    if p_lo > 0.0 and p_hi <= 0.02 and p_hi > p_lo:
        return float(math.exp(math.log(p_lo) + t * (math.log(p_hi) - math.log(p_lo))))
    if p_lo >= 0.98 and p_hi < 1.0 and p_hi > p_lo:
        s_lo, s_hi = 1.0 - p_lo, 1.0 - p_hi
        return float(1.0 - math.exp(math.log(s_lo) + t * (math.log(s_hi) - math.log(s_lo))))
    return float(p_lo + t * (p_hi - p_lo))


def compute_universal_stats(prof: Dict[str, Any]) -> Dict[str, Any]:
    """Compute classic universal statistical & EDA indicators from one profile entry."""
    g = prof.get("global") or {}
    gm = prof.get("generative_model") or {}
    probs: List[float] = [float(v) for v in (gm.get("q_grid_core") or [])]
    quants: List[float] = [float(v) for v in (gm.get("global_core_quantiles") or [])]

    mean = float(g.get("mean", 0.0))
    std = float(g.get("std", 0.0))
    rms = float(g.get("rms", 0.0))
    g_min = float(g.get("min", quants[0] if quants else 0.0))
    g_max = float(g.get("max", quants[-1] if quants else 0.0))
    absmax = float(g.get("absmax", max(abs(g_min), abs(g_max))))
    skew = float(g.get("skewness", 0.0))
    kurt = float(g.get("excess_kurtosis", 0.0))

    zero_ratio = float(g.get("exact_zero_ratio", 0.0))
    near_zero_ratio = float(g.get("near_zero_ratio", 0.0))
    neg_ratio = float(g.get("neg_ratio", 0.0))
    pos_ratio = max(0.0, 1.0 - zero_ratio - neg_ratio)

    # Quantile ladder
    if probs and len(probs) == len(quants):
        p0_1 = _interp_quantile(probs, quants, 0.001)
        p1 = _interp_quantile(probs, quants, 0.01)
        p5 = _interp_quantile(probs, quants, 0.05)
        p25 = _interp_quantile(probs, quants, 0.25)
        p50 = _interp_quantile(probs, quants, 0.50)
        p75 = _interp_quantile(probs, quants, 0.75)
        p95 = _interp_quantile(probs, quants, 0.95)
        p99 = _interp_quantile(probs, quants, 0.99)
        p99_9 = _interp_quantile(probs, quants, 0.999)
        p99_99 = _interp_quantile(probs, quants, 0.9999)
    else:
        p0_1 = p1 = p5 = p25 = p50 = p75 = p95 = p99 = p99_9 = p99_99 = mean

    iqr = max(0.0, p75 - p25)

    # MAD (median of |X - median|) & median(|X|) estimated from empirical CDF
    if probs and len(probs) == len(quants):
        # Solve P(|X - m| <= d) = 0.5 by binary search on d
        def _abs_quantile(center: float, target_p: float) -> float:
            hi_d = max(abs(quants[0] - center), abs(quants[-1] - center), 1e-12)
            lo_d = 0.0
            for _ in range(36):
                mid_d = 0.5 * (lo_d + hi_d)
                mass = _interp_cdf(probs, quants, center + mid_d) - _interp_cdf(probs, quants, center - mid_d)
                if mass < target_p:
                    lo_d = mid_d
                else:
                    hi_d = mid_d
            return 0.5 * (lo_d + hi_d)

        mad = _abs_quantile(p50, 0.50)
        p50_abs = _abs_quantile(0.0, 0.50)
        p99_abs = _abs_quantile(0.0, 0.99)
    else:
        mad = 0.6745 * std
        p50_abs = 0.6745 * rms
        p99_abs = 2.5758 * rms

    # Outlier rates: >3σ, >5σ, Tukey 1.5*IQR
    if probs and len(probs) == len(quants) and std > 1e-15:
        out_3s = max(0.0, _interp_cdf(probs, quants, mean - 3.0 * std) + (1.0 - _interp_cdf(probs, quants, mean + 3.0 * std)))
        out_5s = max(0.0, _interp_cdf(probs, quants, mean - 5.0 * std) + (1.0 - _interp_cdf(probs, quants, mean + 5.0 * std)))
    else:
        out_3s = 0.0
        out_5s = 0.0

    if probs and len(probs) == len(quants) and iqr > 1e-15:
        tukey_lo = p25 - 1.5 * iqr
        tukey_hi = p75 + 1.5 * iqr
        tukey_out = max(0.0, _interp_cdf(probs, quants, tukey_lo) + (1.0 - _interp_cdf(probs, quants, tukey_hi)))
    else:
        tukey_out = 0.0

    out_6s = float(g.get("outlier_6sigma_ratio", 0.0))
    out_10s = float(g.get("outlier_10sigma_ratio", 0.0))

    # Normality deviation: KS distance & normalized W1 distance vs N(mean, std^2)
    ks_vs_normal = 0.0
    w1_vs_normal = 0.0
    if probs and len(probs) == len(quants) and std > 1e-15:
        ks_vals = [abs(p - norm_cdf((q - mean) / std)) for p, q in zip(probs, quants)]
        ks_vs_normal = max(ks_vals) if ks_vals else 0.0

        # Trapezoidal normalized W1 on interior probability grid (1e-5 .. 1-1e-5)
        area = 0.0
        scale_norm = max(rms, std, 1e-12)
        for i in range(1, len(probs)):
            p0, p1_i = probs[i - 1], probs[i]
            dp = p1_i - p0
            if dp <= 0.0:
                continue
            g0 = mean + std * norm_ppf(min(max(p0, 1e-6), 1.0 - 1e-6))
            g1 = mean + std * norm_ppf(min(max(p1_i, 1e-6), 1.0 - 1e-6))
            d0 = abs(quants[i - 1] - g0) / scale_norm
            d1 = abs(quants[i] - g1) / scale_norm
            area += 0.5 * (d0 + d1) * dp
        w1_vs_normal = area

    # Pareto Energy Concentration from quantile segments
    pareto_x: List[float] = [0.0]
    pareto_y: List[float] = [0.0]
    top_0_1_e = 0.0
    top_1_e = 0.0
    top_5_e = 0.0
    if probs and len(probs) == len(quants):
        segs: List[Tuple[float, float, float]] = []
        tot_e = 0.0
        for i in range(1, len(probs)):
            dp = probs[i] - probs[i - 1]
            if dp <= 0.0:
                continue
            q0, q1 = quants[i - 1], quants[i]
            m2 = (q0 * q0 + q0 * q1 + q1 * q1) / 3.0
            e = m2 * dp
            tot_e += e
            segs.append((m2, dp, e))
        if tot_e > 1e-30:
            segs.sort(key=lambda x: x[0], reverse=True)
            cp = 0.0
            ce = 0.0
            for _, dp, e in segs:
                cp += dp
                ce += e
                pareto_x.append(min(1.0, cp))
                pareto_y.append(min(1.0, ce / tot_e))
            top_0_1_e = _interp_linear(pareto_x, pareto_y, 0.001)
            top_1_e = _interp_linear(pareto_x, pareto_y, 0.01)
            top_5_e = _interp_linear(pareto_x, pareto_y, 0.05)

    # Dynamic range (bits) & binary-exponent Shannon entropy
    dyn_range_bits = math.log2(max(absmax / max(p50_abs, 1e-12), 1.0)) if absmax > 0.0 else 0.0
    p99_over_p50_abs = p99_abs / max(p50_abs, 1e-12) if p99_abs > 0.0 else 1.0

    exp_hist = g.get("exp_hist") or {}
    shannon_exp_entropy = 0.0
    for v in exp_hist.values():
        pv = float(v)
        if pv > 0.0:
            shannon_exp_entropy -= pv * math.log2(pv)

    return {
        "mean": round(mean, 8),
        "std": round(std, 8),
        "rms": round(rms, 8),
        "min": round(g_min, 8),
        "p0_1": round(p0_1, 8),
        "p1": round(p1, 8),
        "p5": round(p5, 8),
        "p25": round(p25, 8),
        "median_p50": round(p50, 8),
        "p75": round(p75, 8),
        "p95": round(p95, 8),
        "p99": round(p99, 8),
        "p99_9": round(p99_9, 8),
        "p99_99": round(p99_99, 8),
        "max": round(g_max, 8),
        "absmax": round(absmax, 8),
        "range": round(g_max - g_min, 8),
        "iqr": round(iqr, 8),
        "mad": round(mad, 8),
        "p50_abs": round(p50_abs, 8),
        "p99_abs": round(p99_abs, 8),
        "p99_over_p50_abs": round(p99_over_p50_abs, 3),
        "dynamic_range_bits": round(dyn_range_bits, 2),
        "shannon_exp_entropy_bits": round(shannon_exp_entropy, 3),
        "pos_pct": round(pos_ratio * 100.0, 3),
        "neg_pct": round(neg_ratio * 100.0, 3),
        "exact_zero_pct": round(zero_ratio * 100.0, 4),
        "near_zero_pct": round(near_zero_ratio * 100.0, 4),
        "skewness": round(skew, 4),
        "excess_kurtosis": round(kurt, 4),
        "outlier_3sigma_pct": round(out_3s * 100.0, 4),
        "outlier_5sigma_pct": round(out_5s * 100.0, 5),
        "outlier_6sigma_pct": round(out_6s * 100.0, 5),
        "outlier_10sigma_pct": round(out_10s * 100.0, 5),
        "tukey_iqr_outlier_pct": round(tukey_out * 100.0, 4),
        "ks_vs_normal": round(ks_vs_normal, 4),
        "w1_vs_normal": round(w1_vs_normal, 4),
        "top_0_1_pct_energy_pct": round(top_0_1_e * 100.0, 2),
        "top_1_pct_energy_pct": round(top_1_e * 100.0, 2),
        "top_5_pct_energy_pct": round(top_5_e * 100.0, 2),
        "_pareto_x": pareto_x,
        "_pareto_y": pareto_y,
    }


def build_empirical_pdf_bins(prof: Dict[str, Any], n_bins: int = 70) -> Tuple[List[float], List[float]]:
    """Reconstruct a smooth empirical PDF ``(centers, density)`` on ``[P0.1, P99.9]`` directly from ``q_grid_core``."""
    gm = prof.get("generative_model") or {}
    probs: List[float] = [float(v) for v in (gm.get("q_grid_core") or [])]
    quants: List[float] = [float(v) for v in (gm.get("global_core_quantiles") or [])]
    if not probs or len(probs) != len(quants):
        return [], []
    lo = _interp_quantile(probs, quants, 0.001)
    hi = _interp_quantile(probs, quants, 0.999)
    if hi <= lo + 1e-15:
        return [], []
    step = (hi - lo) / n_bins
    centers: List[float] = []
    dens: List[float] = []
    for i in range(n_bins):
        x0 = lo + i * step
        x1 = x0 + step
        dp = max(0.0, _interp_cdf(probs, quants, x1) - _interp_cdf(probs, quants, x0))
        centers.append(0.5 * (x0 + x1))
        dens.append(dp / step)
    return centers, dens


# ---------------------------------------------------------------------------
# Plain-Language Metric Glossary (Universal + Precision + DeepSeek/MXFP8/MoE)
# ---------------------------------------------------------------------------

METRIC_GLOSSARY: List[Dict[str, str]] = [
    # --- Category 1: Universal Location & Spread ---
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Mean / Median (P50)",
        "zh": "均值 / 中位数",
        "plain": "描述数据的“中心位置”。均值容易被极端大数拉偏，中位数（把所有数从小到大排在最中间的值）则不受离群值干扰。",
        "ref": "对称零中心数据两者都接近 0",
        "risk": "若 Mean 与 Median 明显分开，说明分布严重偏斜或存在单边离群值。",
    },
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Std / RMS",
        "zh": "标准差 / 均方根能量",
        "plain": "衡量数据整体的“典型大小（波动幅度）”。RMS = √(mean(x²))，当均值接近 0 时 RMS ≈ Std，是判断张量量级（如 1e-6 还是 1.0）的首选指标。",
        "ref": "权重常见 0.02；激活常见 0.03~1.0；梯度常见 1e-6~1e-3",
        "risk": "RMS 极小（<1e-5）易在低比特下溢归零；RMS 极大（>10）易触发饱和/溢出。",
    },
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Min / Max / AbsMax / Range",
        "zh": "最小值 / 最大值 / 最大绝对值 / 极差",
        "plain": "数据真实踩到的绝对边界。AbsMax = max(|Min|, |Max|) 直接决定了量化时的缩放因子（Scale）上限。",
        "ref": "标准高斯在百万样本下 AbsMax ≈ 4.8~5.3 × RMS",
        "risk": "AbsMax / RMS > 20× 说明存在极端尖峰，会严重挤占低比特量化分辨率。",
    },
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Quantiles (P1 / P25 / P50 / P75 / P99 / P99.9) & IQR / MAD",
        "zh": "分位数阶梯、四分位距与中位数绝对偏差",
        "plain": "把数据从小到大切分：中间 50% 数据落在 [P25, P75]（宽度即 IQR）；98% 数据落在 [P1, P99]；MAD 是最抗离群值干扰的稳健波动幅度。",
        "ref": "标准高斯：IQR ≈ 1.35σ，MAD ≈ 0.6745σ，P99(|x|)/P50(|x|) ≈ 3.82",
        "risk": "若 P99.9 远超 P99 且 Max 远超 P99.9，说明极少数尾部点把整体动态范围拉爆。",
    },
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Dynamic Range (bits) & Shannon Exponent Entropy",
        "zh": "动态范围（比特）与指数香农熵",
        "plain": "Dynamic Range = log₂(AbsMax / P50(|x|)) 表示最大值比典型值大多少个 2 的幂次；指数熵衡量数值分散在多少个 2^e 指数桶里。",
        "ref": "标准高斯动态范围约 2.8~3.2 bits（百万样本）；指数熵约 2.0~2.5 bits",
        "risk": "动态范围 > 6 bits（超过 FP8 E4M3 正常尾数+指数窗口）时，全局量化几乎必然丢失小值。",
    },
    {
        "category": "一、通用基础统计指标（Location & Spread）",
        "term": "Pos% / Neg% / ExactZero% / NearZero%",
        "zh": "正负号比例与稀疏度",
        "plain": "统计正数、负数、精确 0 以及接近 0（|x|<1e-6）的元素占比，直观看数据是否正负均衡或高度稀疏。",
        "ref": "对称密集分布 Pos% ≈ Neg% ≈ 50%，Zero% ≈ 0%",
        "risk": "ReLU/SwiGLU/Softmax 后易出现强正偏或大量精确 0；梯度高零值常来自 padding 或 mask。",
    },
    # --- Category 2: Shape, Outliers & Normality ---
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": "Skewness",
        "zh": "偏度（左右对称性）",
        "plain": "衡量分布是左右对称还是“向一边拖长尾巴”：0 表示完全对称，>0 表示右边（正数）拖长尾，<0 表示左边（负数）拖长尾。",
        "ref": "标准高斯 = 0；|Skew| < 0.5 近似对称",
        "risk": "|Skew| > 2（如 SwiGLU down_proj +19.6）意味着正负量程极不平衡，对称量化会浪费一半编码空间。",
    },
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": "Excess Kurtosis",
        "zh": "超额峰度（重尾/尖刺程度）",
        "plain": "衡量“极端离群尖刺”有多少：高斯分布基准为 0，数值越大说明极少数点比主体高出越多（尾巴越厚、尖刺越狠）。",
        "ref": "标准高斯 = 0；拉普拉斯 = 3；权重常见 0~2",
        "risk": ">20 属明显重尾，>1000 属极端重尾（如 DeepSeek down_proj >10,000），普通高斯随机生成完全无法模拟。",
    },
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": ">3σ / >6σ / Tukey 1.5×IQR Outlier%",
        "zh": "标准离群值占比（3σ / 6σ / 箱线图 1.5×IQR）",
        "plain": "统计学最通用的离群值计数：超过均值 ±3 倍或 ±6 倍标准差的比例，以及经典箱线图须线（Q1-1.5×IQR ~ Q3+1.5×IQR）之外的点占比。",
        "ref": "标准高斯：>3σ = 0.27%，>6σ = 2×10⁻⁷%，Tukey 1.5×IQR = 0.70%",
        "risk": "若 Tukey 离群率 > 5% 或 >6σ 远高于 0.001%，说明分布呈尖峰厚尾，离群值不是偶然噪声而是结构常态。",
    },
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": "KS Distance & Normalized W1 (vs Gaussian)",
        "zh": "KS 距离与推土机距离（偏离正态程度）",
        "plain": "直接量化“真实分布离同均值同方差的高斯分布差多远”：KS 是两条累积分布曲线的最大垂直差距（0~1），W1 是把一条分布搬运成另一条的平均代价。",
        "ref": "完美高斯两者均为 0；< 0.03 表示非常接近高斯",
        "risk": "KS > 0.10 或 W1 > 0.15 说明分布与高斯有本质差异，不能用 torch.randn 替代真实数据做精度验证。",
    },
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": "Top 0.1% / 1% / 5% Energy Concentration",
        "zh": "帕累托能量集中度（二八定律量化）",
        "plain": "幅值最大的前 0.1% / 1% / 5% 元素，贡献了总平方能量（∑x²）的多少百分比——最直白地说明“少数极端值有多主导矩阵乘法结果”。",
        "ref": "标准高斯：Top 0.1% 占 1.3%，Top 1% 占 8.6%，Top 5% 占 27.9%",
        "risk": "若 Top 0.1% 占了 >20% 能量，一旦截断或饱和这千分之一的数，MatMul 输出精度会立刻大幅下滑。",
    },
    {
        "category": "二、通用分布形态、离群值与正态偏离指标",
        "term": "CCDF Tail Curve P(|X|/RMS > t)",
        "zh": "互补累积尾概率曲线",
        "plain": "回答“超过 t 倍 RMS 的数占多大比例”。画在对数坐标上时，高斯分布会笔直往下掉，重尾分布则会向右侧拉出长长的平缓尾巴。",
        "ref": "标准高斯在 t ≈ 4.75 时掉到 10⁻⁶",
        "risk": "若曲线在 10⁻⁴~10⁻⁶ 处仍延伸到 20~70× RMS，说明存在稀少但极端的巨型离群值。",
    },
    # --- Category 3: Universal Quantization & Precision ---
    {
        "category": "三、通用量化与精度误差指标",
        "term": "SQNR (dB)",
        "zh": "量化信噪比（清晰度，单位 dB）",
        "plain": "最通用的数值保真度评分：10·log₁₀(信号总能量 / 误差总能量)。越高越清晰，每高 6 dB 相当于多出约 1 bit 有效精度。",
        "ref": "FP32→BF16 ≈ 46~48 dB；常规连续数据 MXFP8 ≈ 30.5 dB；每低 1 dB 误差能量增约 26%",
        "risk": "MXFP8 低于 29.5 dB（或低于 28 dB）属于重点精度短板，需要优先核查硬件算子与舍入模式。",
    },
    {
        "category": "三、通用量化与精度误差指标",
        "term": "Cosine Similarity & Relative L2 Error (%)",
        "zh": "余弦相似度与相对 L2 误差",
        "plain": "Cosine 衡量量化前后向量“方向”是否一致（1.0 为完全一致）；Rel-L2 = ‖x - q‖₂ / ‖x‖₂ 衡量整体相对误差百分比（与 SQNR 互为换算）。",
        "ref": "SQNR=30 dB 对应 Rel-L2 ≈ 3.16%、Cosine ≈ 0.9995；BF16 对应 Rel-L2 ≈ 0.45%",
        "risk": "Rel-L2 > 4% 或 Cosine < 0.999 说明量化引入了不可忽视的向量失真。",
    },
    {
        "category": "三、通用量化与精度误差指标",
        "term": "MAE / Max Abs Error",
        "zh": "平均绝对误差 / 最大单点误差",
        "plain": "MAE 是所有元素平均差多少；Max Abs Error 是全场出错最惨的单个元素差了多少（专门抓单点截断/溢出事故）。",
        "ref": "应远小于张量 RMS（BF16 下 MAE 约 0.2% RMS）",
        "risk": "若 Max Abs Error 接近 AbsMax，说明发生了严重饱和截断或数值溢出。",
    },
    {
        "category": "三、通用量化与精度误差指标",
        "term": "Zero-Flush% / Subnormal% / Clipping%",
        "zh": "下溢归零率 / 次正规数占比 / 饱和截断率",
        "plain": "三大低比特硬件边界事故：原本非零的数被量化成 0（Zero-Flush）；掉进尾数精度骤降的次正规区（Subnormal）；超出格式最大值被硬削顶（Clipping）。",
        "ref": "MXFP8 ocp_floor 下正常 Clip ≈ 0.3%~0.9%，Zero-Flush 应 < 0.01%",
        "risk": "Zero-Flush > 0.05% 容易导致小梯度消失；Clipping 异常偏高说明缩放策略选小了。",
    },
    # --- Category 4: DeepSeek / MXFP8 / MoE Structural Metrics ---
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "ChanMax/Med & RowMax/Med",
        "zh": "按列通道极差 / 按行爆发倍数",
        "plain": "看离群值是“竖着排（固定通道列）”还是“横着排（个别 token 行）”。取最大列/行与中位数列/行的比值。",
        "ref": "均匀矩阵约 1.2~2.5×",
        "risk": "前向激活常呈高列极差（5~20×）；反向梯度常呈高行爆发（几十到百万倍），直接决定不同量化轴的精度表现。",
    },
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "ZeroRow% & ZeroRow Contiguous",
        "zh": "全零行占比与连续性",
        "plain": "整行（整条 token 向量）全为 0 的比例，以及这些零行是否连成一片（如序列末尾 padding 或 mask 区块）。",
        "ref": "前向激活 0%；反向梯度常见 2%~40%",
        "risk": "全零块会让硬件缩放计算遇到 max=0 边界，必须测试除零/NaN 防护。",
    },
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "Block-32 CrestP99 (ax=-1 vs ax=-2)",
        "zh": "32 元素块内尖刺比（P99 分位）",
        "plain": "MXFP8 每 32 个数共享 1 个缩放因子；Crest = 块内最大值 / 块内 RMS。越大说明块里“1 个巨人带 31 个小矮人”的现象越严重。",
        "ref": "高斯块 P99 ≈ 3.35；32 元素块的数学绝对上限为 √32 ≈ 5.66",
        "risk": "CrestP99 > 4.8（尤其反向沿 ax=-2 达 5.2~5.5）会迫使共享缩放抬高，把同块其他 31 个正常数压糊或清零。",
    },
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "Ascend E8M0 Code & ocp_floor Rule",
        "zh": "Ascend MXFP8 共享指数码与缩放规则",
        "plain": "E8M0 用 1 个字节存 2 的整数次幂缩放 scale = 2^(code - 127)（code=127 表示 1.0）。DeepSeek Ascend 实测 100% 采用 ocp_floor 向下取整规则。",
        "ref": "有效码范围 0..254（255 为 NaN 保留）",
        "risk": "ocp_floor 在块最大值刚超 448×2^k 时会发生少量削顶（Clip ~0.7%），是硬件逐 bit 对齐的核心验证点。",
    },
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "FP8 Grid Init Signature",
        "zh": "权重 FP8 离散网格特征",
        "plain": "检测 BF16 权重是否几乎全部落在 FP8 离散刻度线上（从低比特检查点热启动训练所致）。",
        "ref": "常规连续权重 MXFP8 SQNR ≈ 30.5 dB",
        "risk": "DeepSeek 实测权重高达 40~70 dB（前 30 步仅 12~15% 微调离网），做权重压测时需区分“复现热启动”和“常规连续权重”。",
    },
    {
        "category": "四、DeepSeek / 硬件算子专属结构指标",
        "term": "MoE Imbalance / Non-32% / Empty Group%",
        "zh": "MoE 专家负载不均衡、非 32 对齐率与空组率",
        "plain": "统计 MoE 路由分给各专家的 token 数：最忙专家/平均专家（不均衡比）、长度不是 32/64 整数倍的比例，以及分到 0 个 token 的空专家比例。",
        "ref": "理想均衡 = 1.0×，对齐 = 0% 非 32 倍数",
        "risk": "DeepSeek 实测不均衡 2.58×、89.1% 非 32 倍数、8.4% 空组，直接考验 Ascend grouped E8M0 的偏移寻址与尾部补零。",
    },
]


def render_glossary_markdown() -> str:
    """Render ``METRIC_GLOSSARY`` into a structured, presentation-friendly Chinese Markdown reference."""
    lines = [
        "# 数值分析指标体系与大白话说明手册（Metric Glossary）",
        "",
        "本手册涵盖**通用统计学指标**、**通用精度误差指标**与 **DeepSeek / MXFP8 / MoE 专属指标**，方便在技术分析与项目汇报时快速查表解释。",
        "",
    ]
    cur_cat = None
    for item in METRIC_GLOSSARY:
        if item["category"] != cur_cat:
            cur_cat = item["category"]
            lines += [
                f"## {cur_cat}",
                "",
                "| 指标名称 | 中文名 | 一句话大白话解释 | 常规 / 高斯参考基准 | 异常信号与工程意义 |",
                "|---|---|---|---|---|",
            ]
        lines.append(
            f"| `{item['term']}` | **{item['zh']}** | {item['plain']} | {item['ref']} | {item['risk']} |"
        )
    lines.append("")
    return "\n".join(lines)


def render_glossary_html_section() -> str:
    """Render a clean collapsible HTML glossary block for embedding into ``report_gallery.html``."""
    groups: Dict[str, List[Dict[str, str]]] = {}
    for item in METRIC_GLOSSARY:
        groups.setdefault(item["category"], []).append(item)

    parts = [
        '<section class="card">',
        '  <details open>',
        '    <summary style="cursor:pointer;font-size:17px;font-weight:700;list-style:none;display:flex;justify-content:space-between;align-items:center;">'
        '<span>指标名词词典（点击展开 / 折叠：通用统计 + 通用精度 + DeepSeek/MXFP8 专属指标）</span>'
        '<span style="font-size:12px;font-weight:500;color:#2563eb;">共 ' + str(len(METRIC_GLOSSARY)) + ' 项</span></summary>',
    ]
    for cat, items in groups.items():
        parts.append(f'<h3 style="margin:16px 0 8px;font-size:14.5px;color:#1e293b;">{html.escape(cat)}</h3>')
        parts.append(
            '<div style="overflow-x:auto;"><table style="width:100%;border-collapse:collapse;font-size:12.5px;">'
            '<thead><tr style="background:#f8fafc;border-bottom:1px solid #cbd5e1;text-align:left;">'
            '<th style="padding:7px 8px;">指标</th><th style="padding:7px 8px;">中文名</th>'
            '<th style="padding:7px 8px;">大白话解释</th><th style="padding:7px 8px;">常规基准</th>'
            '<th style="padding:7px 8px;">风险信号</th></tr></thead><tbody>'
        )
        for it in items:
            parts.append(
                '<tr style="border-bottom:1px solid #e2e8f0;vertical-align:top;">'
                f'<td style="padding:7px 8px;font-family:monospace;white-space:nowrap;color:#0f172a;">{html.escape(it["term"])}</td>'
                f'<td style="padding:7px 8px;font-weight:600;white-space:nowrap;">{html.escape(it["zh"])}</td>'
                f'<td style="padding:7px 8px;color:#334155;">{html.escape(it["plain"])}</td>'
                f'<td style="padding:7px 8px;color:#059669;">{html.escape(it["ref"])}</td>'
                f'<td style="padding:7px 8px;color:#b45309;">{html.escape(it["risk"])}</td>'
                '</tr>'
            )
        parts.append("</tbody></table></div>")
    parts.append("  </details>")
    parts.append("</section>")
    return "\n".join(parts)
