# LLM Operand Toolkit (`llm_operand_toolkit`)

面向大模型低精度训练与推理（**BF16 / FP16 / FP32 / Ascend MXFP8**）的一体化**操作数数值特征建模**、**跨模型对比（DeepSeek-V4.1 / Qwen2.5-3B / Kimi-K3）**、**高保真单张量与 3-MatMul 成套合成数据生成（`gen_data` / `gen_matmul_data`）**及 **MXFP8 量化优化消融**工具库。

---

## 核心能力全景（v3.4.0）

1. **多格式统一数值特征分析（[analyzer.py](llm_operand_toolkit/analyzer.py) + [adapters.py](llm_operand_toolkit/adapters.py)）**
   - 自动识别 4 类主流运行时 dump 格式：
     - **`dsv41`**：DeepSeek-V4.1 Ascend BF16/MXFP8 `schema2` `.pt`（自动识别 `ocp_floor`、解析 `entry_snapshot/read_operands.py`、MoE 非对齐分组与 FP8 网格权重检测）；
     - **`ctlab_manifest`**：`ctlab.capture_sft` 的 `manifest.json` + `tensors/*.npy`（如 **Qwen2.5-3B** 全线性层 `A/W/Y/dY/dA/dW/bias` 与 4D GQA Attention）；
     - **`kimi_gmm`**：**Kimi-K3 93L** Ascend GMM 块归档（`abi.json` / `index.json` / `bytes.bin` / `receipt.json`，原生识别 MXFP8 与 BF16 回退末层策略）；
     - **`generic`**：任意目录的 `.pt` / `.npy` 张量。
   - 提取全局分布（RMS、AbsMax、$2^e$ 指数谱、偏度、峰度、`1e-6` 极尾分位）、2D 方向结构与离群归因（列离群/行离群/行列双离群/零散单点/分布均匀、同号直流列、RoPE 周期列、SwiGLU 孪生列、零行位置、1D 偏置 Block-32 包络）、BF16 与双向 Ascend MXFP8（`ax=-1`/`ax=-2`）指标，以及**跨操作数子空间谱对齐增益 `module_coupling`（$\gamma_{\text{fwd}}, \gamma_{\text{dgrad}}$）**。

2. **高保真数据生成引擎（[generator.py](llm_operand_toolkit/generator.py) + [presets.py](llm_operand_toolkit/presets.py)）**
   - **默认纯内存返回、不落盘**：`gen_data(...)` 对单张量直接返回 `torch.Tensor`，对 3-MatMul 成套模式直接返回 `{"X", "W", "dY", "group_list", "fwd", "dgrad", "wgrad", ...}` 字典（显式传 `out=...` 时才保存 `.pt`/`.npy`）。
   - **成套 3-MatMul (`Fwd / dgrad / wgrad`) 与单张量双模式**：
     - **30 种单张量预置 + 8 种 3-MatMul 成套预置**：覆盖 DeepSeek-V4.1、Qwen2.5-3B、Kimi-K3 实测特征、统一 5 类空间离群模式（`col` / `row` / `dual` / `isolated` / `uniform`）、BF16 边界、E8M0 跳变边界、高 Crest 块、MoE 非对齐分组与大数抵消对。
     - **防悬崖 FP8 网格权重合成**：稀疏精确 1-ULP 扰动规避 `ocp_floor` 跨幂次悬崖，DeepSeek 70 dB MoE 权重拟合误差 < 1 dB。
     - **Auto-$\gamma$ 四象限子空间谱对齐**：支持 `spectral_coupling="auto"`（自动读取 `profiles.json` 中的 `module_coupling`）或直接指定 `target_gamma_fwd` / `target_gamma_dgrad`，双线性 Gram 矩阵二分求解同时精确复现正向对齐（如 DeepSeek `wq_b 1.60×`、Qwen `gate 2.12×/1.74×`）与正反向相反对齐（如 Qwen `k_proj 1.76×/0.79×`）。

3. **4 级闭环拟合度验收与 4 联高清可视化（[validator.py](llm_operand_toolkit/validator.py) + [validation_plotter.py](llm_operand_toolkit/validation_plotter.py)）**
   - 覆盖 **L1 1D 分布与极尾**、**L2 2D 空间热图与模式归因**、**L3 双向 MXFP8 与 E8M0 对齐**、**L4 端到端 3-MatMul 精度与谱增益对齐**；一键导出 4 张 300-DPI PNG（`V1`–`V4`）与离线 HTML 画廊。
   - **实测三模型闭环成绩**：DeepSeek-V4.1 **`102/102 PASS`**（平均 `ΔSQNR = 0.24/0.19 dB`，较朴素高斯精度提升 `10×~14×`）、Kimi-K3 **`12/12 PASS`**（平均 `ΔSQNR = 0.07/0.12 dB`，3-MatMul 端到端误差 `0.00~0.25 dB`）、Qwen2.5-3B **`52/60 PASS`**（平均 `ΔSQNR = 0.52/0.47 dB`）。

4. **MXFP8 掉精度根因与优化策略消融套件（[ablation.py](llm_operand_toolkit/ablation.py) + [matmul_sim.py](llm_operand_toolkit/matmul_sim.py)）**
   - 内置精确无偏 **FP8 随机舍入（Stochastic Rounding, `rounding_mode="sr"`）**、**误差偏差/方差分解**（均值偏移与乘法尺度衰减偏差 `scale_bias_pct`）与 **正交块内 Hadamard-32 旋转**（Dense 与 MoE 分组均严格无损）。
   - 支持单步 6 策略横评（`ocp_floor` vs `ceil`、`RNE` vs `SR`、`E4M3` vs `E5M2` 梯度、块内 `Hadamard-32`）以及**多步梯度累积漂移仿真（`T = 1 → 64` 步真实行 Bootstrap 累加 `dW`）**，一键导出 `A1`–`A3` 300-DPI 图表、Markdown 报告与画廊。
   - **三模型 13 层真实消融核心结论**：
     - 仅切换 `ocp_floor → ceil` 即可带来单步 **`Fwd +1.79 dB / dgrad +1.36 dB / wgrad +2.62 dB`** 提升，并把系统性负向尺度偏差从 `-0.92% / -1.53%` 降至 `-0.20% / -0.12%`；
     - 多步梯度累积下，`ocp_floor+RNE`、`ceil+RNE`、`floor+SR` 单独使用均在 `T=64` 撞上 `26~29 dB` 偏差墙，而 **`Ceil + 反向 SR` 组合**直接消除双重偏差，终值飙升至 **`43.6 dB`（误差降低 `6.2×`，`+17.0 dB`）**，叠加 Hadamard-32 在注意力层更可达 **`49.5 dB`**。

5. **标准化算子精度回归基准套件 `LLM-Precision-Bench`（[benchmark.py](llm_operand_toolkit/benchmark.py)）**
   - 无需任何外部 dump 文件，内置 **5 大风险维度 × 18 项标准回归测试**：`T1` 真实模型核心层（含 Auto-$\gamma$）、`T2` 极值与回退触发层、`T3` 空间方向离群专项、`T4` 硬件编码边界（E8M0 悬崖、5e-7 微梯度、MoE 空专家/尾部防泄漏、大数抵消累加器）、`T5` 多步梯度累积漂移（`T=32`）。
   - **即插即用**：支持直接传入任意自定义 `matmul_fn(A, B)` 或原生 `three_matmul_fn(X, W, dY, group_ends=...)`，与内置 `BF16` / `MXFP8` 参考算子同台对比，自动输出 **0–100 加权综合分、`PASS/WARN/FAIL` 判决、薄弱项诊断、`B1`–`B2` 300-DPI 测评矩阵图、HTML 看板与 CI `--fail-under` 门禁**。

6. **跨模型对比、空间挖掘、3D 可视化与领导汇报 PPT**
   - 跨模型语义对齐对比（[comparator.py](llm_operand_toolkit/comparator.py)）、通用统计与指标词典（[universal_stats.py](llm_operand_toolkit/universal_stats.py)）、汇报级 18 图（[visualizer.py](llm_operand_toolkit/visualizer.py)）、紧凑多组件离群图（[compact_outlier_plot.py](llm_operand_toolkit/compact_outlier_plot.py)）、3D 离群直方图/曲面图（[plot_3d.py](llm_operand_toolkit/plot_3d.py)）、PPT 专题组图（[ppt_section_figs.py](llm_operand_toolkit/ppt_section_figs.py)）与 8 页可编辑 `.pptx` / HTML 导出（[ppt_exporter.py](llm_operand_toolkit/ppt_exporter.py)）。

---

## 目录结构

```text
llm_operand_toolkit/
├── llm_operand_toolkit/          # 核心 Python 包
│   ├── __init__.py               # 顶层导出（gen_data / gen_matmul_data / run_precision_bench 等）
│   ├── metrics.py                # BF16 指标、Ascend MXFP8 逐 bit 打包、FP8 SR 随机舍入、偏差/方差分解
│   ├── matmul_sim.py             # 3-MatMul (Fwd/dgrad/wgrad) 仿真、Hadamard-32 旋转、谱对齐增益 γ
│   ├── adapters.py               # 4 格式 dump 加载器（dsv41 / ctlab_manifest / kimi_gmm / generic）
│   ├── analyzer.py               # 多 GPU 并行特征分析 + 2D 空间建模 + module_coupling (Auto-γ)
│   ├── presets.py                # 30 种单张量预设 + 8 种 3-MatMul 成套预设 + 统一 5 类离群模式
│   ├── generator.py              # gen_data / gen_matmul_data 生成引擎（含防悬崖 FP8 网格 & Auto-γ）
│   ├── validator.py              # 4 级闭环验收（Real vs Synthetic vs Gaussian）
│   ├── validation_plotter.py     # 4 联 300-DPI 拟合度验收图（V1–V4）与离线 HTML 画廊
│   ├── ablation.py               # MXFP8 6 策略消融 + 多步梯度累积漂移（A1–A3 图 + MD/JSON/HTML）
│   ├── benchmark.py              # LLM-Precision-Bench 18 项算子精度回归基准与一键打分器（B1–B2 图）
│   ├── comparator.py             # 跨模型语义对齐对比引擎
│   ├── spatial_analyzer.py       # 行/列方向归因、周期性、零行聚集与跨层持久性分析
│   ├── universal_stats.py        # 通用统计量与大白话指标词典
│   ├── visualizer.py             # 通用统计 + 深度透视 300-DPI 图表与 CSV 导出
│   ├── compact_outlier_plot.py   # PPT 紧凑型单模型全组件行列离群对比图
│   ├── ppt_section_figs.py       # 3-MatMul 视角 PPT 总览与跨模型专题组图
│   ├── plot_3d.py                # 3D 立体直方图、平滑曲面与离线交互式 3D HTML
│   ├── ppt_exporter.py           # 领导汇报 8 页可编辑 .pptx + 单文件离线 HTML
│   └── report_builder.py         # 单模型正式数值建模 Markdown 报告
├── scripts/                      # 免安装命令行入口脚本
│   ├── analyze_operands.py       # 特征分析 + --backfill-coupling 快速补录谱对齐 γ
│   ├── gen_data.py               # 单张量 / 3-MatMul 成套 / 批量配置数据生成
│   ├── validate_gen.py           # 4 级闭环文本验收
│   ├── plot_validation.py        # 4 联 300-DPI 拟合度验收图 (V1–V4)
│   ├── run_mxfp8_ablation.py     # MXFP8 单步 6 策略 + 多步漂移消融 (A1–A3)
│   ├── run_precision_bench.py    # LLM-Precision-Bench 18 项算子回归测评 (B1–B2 + CI 门禁)
│   ├── compare_models.py         # 跨模型特征对比
│   ├── analyze_spatial_patterns.py
│   ├── plot_dpsk_analysis.py
│   ├── plot_compact_outliers.py
│   ├── plot_ppt_sections.py
│   ├── plot_3d_outliers.py
│   ├── export_exec_ppt.py
│   ├── build_layer_report.py
│   └── extract_from_lfs.py
├── configs/                      # JSON / YAML 批量生成模板
├── tests/                        # 单元测试（纯 Python + PyTorch 全功能测试）
├── pyproject.toml                # 包配置与 14 个 llm-* CLI 入口
└── README.md
```

---

## 快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 推荐：安装可视化（matplotlib）、PPT 导出（python-pptx）与 YAML 支持
pip install -e ".[viz,ppt,yaml]"
```

### 2. 生成数据：Python `gen_data()` / `gen_matmul_data()`（默认内存返回，不落盘）

```python
from llm_operand_toolkit import gen_data, gen_matmul_data, eval_three_matmul_precision

# 1) 单个张量：直接返回 torch.Tensor，不写磁盘文件
x = gen_data(preset="kimi_down_act", shape=(2048, 3072), dtype="bfloat16")
g = gen_data(dist="student_t", shape=(512, 2048), rms=1e-4, outlier_pattern="row")
a = gen_data(profiles="./output/dsv41/profiles.json", key="attn.wq_a|activation|forward")

# 2) 成套 3-MatMul (Fwd / dgrad / wgrad)：返回 (X, W, dY, group_list) 内存字典
pkg = gen_matmul_data(
    preset="dpsk_attn_wqa_triplet",
    M=1024,
    target_gamma_fwd=1.91,     # 精确解析校准 X-W 子空间谱对齐增益 γ_fwd = 1.91x
    target_gamma_dgrad=1.41,   # 同步对齐反向 dgrad 谱增益
    compute_ref=True,          # 自动附带 FP32 黄金参考 Y / dX / dW
    device="cuda",
)
X, W, dY = pkg["X"], pkg["W"], pkg["dY"]
Y_ref, dX_ref, dW_ref = pkg["ref"]["Y"], pkg["ref"]["dX"], pkg["ref"]["dW"]

# 3) 从任意模型 profiles.json 自动读取实测 γ（Auto-γ 谱对齐）成套生成
pkg_auto = gen_matmul_data(
    profiles="./output/dsv41/profiles.json",
    module="attn.wq_a",
    precision="bf16",
    step=30,
    M=1024,
    spectral_coupling="auto",  # 自动查表 module_coupling 精确复现真实层 γ_fwd / γ_dgrad
    pack_mxfp8=True,           # 附带 3 次 MatMul 全部 6 路精确收缩轴 Ascend MXFP8 打包
)

# 4) 仅在显式传 out=... 时才落盘
gen_data(preset="kimi_down_act", out="./output/kimi_down_act.pt")
```

### 3. 一键测评任意自定义算子：`LLM-Precision-Bench`（Python & CLI）

```python
import torch
from llm_operand_toolkit import run_precision_bench

# 接入任意自定义 MatMul 算子（仅需提供 fn(A, B) -> C，或原生 3-MatMul fn(X, W, dY, group_ends=...)）
def my_custom_gemm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.matmul(A.to(torch.bfloat16).float(), B.to(torch.bfloat16).float())

bench = run_precision_bench(
    {
        "MyCustomGEMM": my_custom_gemm,
        "Ascend_Floor_RNE": "mxfp8_floor_rne",
        "MXFP8_Ceil_SR": "mxfp8_ceil_bwd_sr",
    },
    device="cuda",
    out_dir="./output/precision_bench",
)
print(bench["scorecards"]["MyCustomGEMM"]["verdict"], bench["scorecards"]["MyCustomGEMM"]["score_100"])
```

```bash
# 命令行一键横评 5 种内置参考算子（导出 MD 报告 + JSON + B1/B2 300-DPI 图 + HTML 看板）
python3 scripts/run_precision_bench.py \
    --ops bf16 mxfp8_floor_rne mxfp8_ceil_rne mxfp8_ceil_bwd_sr mxfp8_hadamard32_ceil_bwd_sr \
    --device cuda \
    --out-dir ./output/precision_bench

# 快速 CI 门禁模式（< 3 秒，低于 85 分自动返回非零退出码）
python3 scripts/run_precision_bench.py --ops mxfp8_ceil_bwd_sr --quick --fail-under 85 --device cuda
```

### 4. 特征分析、快速补录 Auto-$\gamma$ 与 4 联拟合度验收（`V1`–`V4`）

```bash
# 分析任意 dump（DeepSeek dsv41 / Qwen ctlab / Kimi-K3 GMM 自动识别，并自动记录 module_coupling）
python3 scripts/analyze_operands.py --root /path/to/dump --out-dir ./output/model_out --device cuda --num-gpus 8

# 对已有旧版 profiles.json 原地补录跨操作数谱对齐增益 γ（无需重跑全量特征分析）
python3 scripts/analyze_operands.py --backfill-coupling ./output/dsv41/profiles.json --device cuda

# 4 级拟合度验收 + 4 联高清图（开启 --auto-spectral-coupling 自动对齐真实层 γ）
python3 scripts/plot_validation.py \
    --profiles ./output/dsv41/profiles.json \
    --filter "bf16|step_0030|layer_00|" \
    --auto-spectral-coupling \
    --device cuda \
    --out-dir ./output/val_plots_dpsk
```

### 5. MXFP8 6 策略消融与多步梯度累积漂移（`A1`–`A3`）

```bash
python3 scripts/run_mxfp8_ablation.py \
    --profile-spec "DeepSeek-V4.1|./output/dsv41/profiles.json|bf16|step_0030|layer_00|" \
    --profile-spec "Qwen2.5-3B|./output/qwen/profiles.json|fp32|step_0000|layer_00|" \
    --profile-spec "Kimi-K3|./output/kimi/profiles.json|bf16|step_0185|" \
    --drift-steps 1 2 4 8 16 32 64 \
    --device cuda \
    --out-dir ./output/mxfp8_ablation
```

### 6. 运行单元测试

```bash
python3 -m pytest -v
```
