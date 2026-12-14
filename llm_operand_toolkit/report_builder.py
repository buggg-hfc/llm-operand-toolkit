"""Enrich any ``profiles.json`` with ``layer_XX|rank_all`` profiles and render a formal Markdown characterization report."""

from __future__ import annotations

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from .analyzer import aggregate_profiles


def _load_optional_json(path: Optional[str]) -> Optional[Dict[str, Any]]:
    if path and os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def build_formal_report(db: Dict[str, Any], out_md: str, meta_dir: Optional[str] = None) -> None:
    """Render a comprehensive single-model BF16 & MXFP8 characterization Markdown report."""
    model_name = db.get("model_name", "LLM")
    agg = db["aggregated_profiles"]
    lra = db["layer_rank_all_profiles"]
    per = db["per_layer_profiles"]

    acc = _load_optional_json(os.path.join(meta_dir, "accuracy_result.json") if meta_dir else None)
    rcmp = _load_optional_json(os.path.join(meta_dir, "routing_comparison.json") if meta_dir else None)

    precisions = sorted({v["identity"]["precision"] for v in per.values()})
    steps = sorted({int(v["identity"]["step"]) for v in per.values()})
    layers = sorted({int(v["identity"]["layer"]) for v in per.values()})
    ranks = sorted({int(v["identity"]["rank"]) for v in per.values()})
    modules = sorted({v["identity"]["module"] for v in per.values()})
    src_files = {v["identity"]["source_file"] for v in per.values()}

    lines: List[str] = [
        f"# {model_name} BF16 / MXFP8 运行时操作数数值特征分析报告",
        "",
        "## 1. 数据覆盖范围与定标规约",
        "",
        f"- **已建模原始样本**：`{len(src_files)}` 个张量文件 / `{len(per)}` 条分析记录（格式：`{db.get('source_format', 'auto')}`）",
        f"- **覆盖维度**：精度 `{precisions}`｜步数 `{steps}`｜层 `{layers[0]}..{layers[-1]}`（共 {len(layers)} 层）｜Rank `{ranks}`｜模块共 `{len(modules)}` 类",
        f"- **三级画像**：`{len(agg)}` 组全层聚合（`layer_all`）、`{len(lra)}` 组同层跨卡（`layer_XX|rank_all`）、`{len(per)}` 组单层单卡",
        f"- **MXFP8 定标规则**：`{db.get('detected_scale_rule', 'ocp_floor')}`（硬件投票：`{db.get('detected_scale_rule_votes')}`）",
        "",
    ]

    if acc:
        errs = acc.get("per_step_relative_error_pct", [])
        lines += [
            "### 训练精度背景（`accuracy_result.json` & `routing_comparison.json`）",
            "",
            f"- 平均相对 loss 误差：**`{acc.get('mean_absolute_relative_loss_error_pct', 0):.4f}%`**（门限 `{acc.get('threshold_pct', 0.5)}%`，状态 `{acc.get('status')}`）",
        ]
        if len(errs) >= 30:
            lines.append(
                f"- 关键采样步：Step 1 = `{errs[0]:.4f}%`、Step 2~9 峰值 = `{max(errs[1:9]):.4f}%`、Step 15 = `{errs[14]:.4f}%`、Step 30 = `{errs[-1]:.4f}%`"
            )
        if rcmp:
            lines.append(f"- 跨精度 MoE 路由对比：`{rcmp.get('different')}/{rcmp.get('comparisons')}` 组不同。")
        lines.append("")

    ref_prec = next((p for p in ("bf16", "fp32", "fp16", "mxfp8") if p in precisions), precisions[0])
    ref_step = steps[-1]
    prefix = f"{ref_prec}|step_{ref_step:04d}|"

    lines += [
        f"## 2. 全层聚合数值画像总表（精度 `{ref_prec}`，Step `{ref_step}`）",
        "",
        "| Module / Operand / Role | Shape | RMS | AbsMax | ExpSpan ($2^e$) | Kurt | Skew | ZeroRow% | ChanMax/Med | RowMax/Med | BF16 SQNR | MXFP8 SQNR(-1/-2) | CrestP99(-1/-2) | Tags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for k in sorted(agg.keys()):
        if not k.startswith(prefix):
            continue
        p = agg[k]
        g = p["global"]
        st = p["structure"]
        bf = p.get("bf16_metrics", {})
        m1 = p.get("mxfp8_axis_neg1", {})
        m2 = p.get("mxfp8_axis_neg2", {})
        c1 = (m1.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
        c2 = (m2.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
        short = "|".join(k.split("|")[3:])
        tags = ", ".join(p.get("distribution_tags", []))
        lines.append(
            f"| `{short}` | `{p['canonical_shape']}` | {g['rms']:.3e} | {g['absmax']:.3e} | "
            f"`{g.get('exp_span')}` | {g['excess_kurtosis']:.1f} | {g['skewness']:.2f} | {g['zero_row_ratio']*100:.1f}% | "
            f"{st['chan_absmax_max_over_med']:.1f} | {st['row_rms_max_over_med']:.1f} | "
            f"{bf.get('sqnr_db', 0):.1f} dB | {m1.get('sqnr_db', 0):.2f} / {m2.get('sqnr_db', 0):.2f} dB | "
            f"{c1:.2f} / {c2:.2f} | `{tags}` |"
        )
    lines.append("")

    # Layer-depth summary across available (module, operand, role)
    lines += [f"## 3. 层深演化规律（`layer_{layers[0]:02d} → layer_{layers[-1]:02d}`，`{ref_prec}` Step `{ref_step}`）", ""]
    seen_specs = sorted(
        {
            (v["identity"]["module"], v["identity"]["operand"], v["identity"]["consumer_role"])
            for k, v in lra.items()
            if k.startswith(prefix) and v["identity"]["operand"] in ("activation", "activation_grad", "weights")
        }
    )
    for mod, op, role in seen_specs:
        l_rows = []
        rms_vals = []
        for lyr in layers:
            lk = f"{ref_prec}|step_{ref_step:04d}|layer_{lyr:02d}|rank_all|{mod}|{op}|{role}"
            if lk not in lra:
                continue
            p = lra[lk]
            g = p["global"]
            st = p["structure"]
            m1 = p.get("mxfp8_axis_neg1", {})
            m2 = p.get("mxfp8_axis_neg2", {})
            c1 = (m1.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
            c2 = (m2.get("crest_p50_p90_p99_max") or [0, 0, 0, 0])[2]
            rms_vals.append(g["rms"])
            l_rows.append(
                f"| `layer_{lyr:02d}` | {g['rms']:.3e} | {g['absmax']:.3e} | {g['excess_kurtosis']:.1f} | "
                f"{g['skewness']:.2f} | {g['zero_row_ratio']*100:.1f}% | {st['chan_absmax_max_over_med']:.1f} | "
                f"{m1.get('sqnr_db', 0):.2f} / {m2.get('sqnr_db', 0):.2f} dB | {c1:.2f} / {c2:.2f} |"
            )
        if len(l_rows) >= 2:
            ratio = max(rms_vals) / max(min(rms_vals), 1e-12)
            lines += [
                f"### `{mod} | {op} | {role}`（跨层 RMS 极差倍数：`{ratio:.2f}×`）",
                "",
                "| Layer | RMS | AbsMax | Kurt | Skew | ZeroRow% | ChanMax/Med | SQNR(-1/-2) | CrestP99(-1/-2) |",
                "|---|---:|---:|---:|---:|---:|---:|---|---|",
                *l_rows,
                "",
            ]

    os.makedirs(os.path.dirname(os.path.abspath(out_md)), exist_ok=True)
    Path(out_md).write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description="Upgrade profiles.json with layer_XX|rank_all and generate formal report.")
    ap.add_argument("--profiles", default=os.environ.get("LLM_PROFILES", "./output/profiles.json"))
    ap.add_argument("--meta-dir", default=None, help="Optional dir containing accuracy_result.json / routing_comparison.json")
    ap.add_argument("--out-report", default="./output/Numerical_Characterization_Report.md")
    args = ap.parse_args(argv)

    with open(args.profiles, "r", encoding="utf-8") as f:
        db = json.load(f)

    per = db["per_layer_profiles"]
    agg_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    lr_buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for prof in per.values():
        ident = prof["identity"]
        agg_key = (
            f"{ident['precision']}|step_{ident['step']:04d}|layer_all"
            f"|{ident['module']}|{ident['operand']}|{ident['consumer_role']}"
        )
        lr_key = (
            f"{ident['precision']}|step_{ident['step']:04d}|layer_{ident['layer']:02d}|rank_all"
            f"|{ident['module']}|{ident['operand']}|{ident['consumer_role']}"
        )
        agg_buckets[agg_key].append(prof)
        lr_buckets[lr_key].append(prof)

    db["schema"] = "llm_operand_profiles_v3"
    db["aggregated_profiles"] = {k: aggregate_profiles(v) for k, v in agg_buckets.items()}
    db["layer_rank_all_profiles"] = {k: aggregate_profiles(v) for k, v in lr_buckets.items()}

    with open(args.profiles, "w", encoding="utf-8") as f:
        json.dump(db, f, indent=2)

    build_formal_report(db, args.out_report, meta_dir=args.meta_dir)
    print(f"[report] Upgraded {args.profiles} & wrote formal report -> {args.out_report}")


if __name__ == "__main__":
    main()
