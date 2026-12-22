# LLM Operand Toolkit (`llm_operand_toolkit`)

通用的大模型运行时操作数**分布特征分析**、**跨模型数值对比（DeepSeek / Qwen 等）**与**可配置高保真测试数据生成工具库**，原生覆盖 **BF16 / FP16 / FP32 / Ascend MXFP8** 精度仿真与硬件算子边界验证。

---

## 核心能力

1. **多格式统一特征分析（[analyzer.py](llm_operand_toolkit/analyzer.py) + [adapters.py](llm_operand_toolkit/adapters.py)）**：
   - 自动识别并加载三种主流 dump 格式：
     - **`dsv41`**：DeepSeek V4.1 Ascend BF16/MXFP8 `schema2` `.pt`（含 `entry_snapshot/read_operands.py`、`ocp_floor` 自动检测、MoE 分组统计）；
     - **`ctlab_manifest`**：`ctlab.capture_sft` 的 `manifest.json` + `tensors/<hash>.npy`（如 **Qwen2.5-3B** 线性层 `A/W/Y/dY/dA/dW/bias` 与 4D GQA Attention `Q/K/V/Scores/P/O/dQ/dK/dV/dO`）；
     - **`generic`**：任意目录的独立 `.pt` / `.npy` 张量。
   - 同时计算 **全局分布**（RMS、AbsMax、$2^e$ 指数谱、偏度、峰度、`1e-6` 极尾分位）、**方向性结构**（列/行极差、首行爆发、连续零行掩码、32 元素块分解）、**BF16 精度指标**（FP32→BF16 SQNR、subnormal、下溢归零、溢出）与 **MXFP8 双向指标**（`ax=-1`/`ax=-2` SQNR、CrestP99、Clip、ZeroFlush、E8M0 谱），并自动打分布标签（`ultra_heavy_tail`、`channel_outliers`、`high_zero_rows` 等）。
2. **跨模型特征对比引擎（[comparator.py](llm_operand_toolkit/comparator.py)）**：
   - 纯 Python 零依赖对比任意两份 `profiles.json`（如 **DeepSeek V4.1 vs Qwen2.5-3B**）；
   - 自动语义对齐算子（`attn.wq_a/wq_b ↔ self_attn.q_proj`、`ffn.experts.gate_up_proj ↔ mlp.gate_proj/up_proj`、`ffn.experts.down_proj ↔ mlp.down_proj`）；
   - 一键输出 **对比 JSON**、**Markdown 差异总结报告** 与 **离线可交互可视化对比网页（HTML）**。
3. **可配置多模式合成数据生成引擎（[generator.py](llm_operand_toolkit/generator.py) + [presets.py](llm_operand_toolkit/presets.py)）**：
   - **真实模型画像模式（`--key` / `--key random`）**：基于 DeepSeek / Qwen 的 `profiles.json` 随机生成，支持在真实分布上叠加尺度缩放、方向特征和自定义离群值；
   - **纯参数化分布模式（`--dist`）**：支持 10 种基础分布（`normal`, `uniform`, `laplace`, `student_t`, `lognormal`, `skew_normal`, `bimodal`, `exponential`, `sparse_normal`, `constant`）；
   - **按行/列/块方向结构与离群值注入**：自由组合列离群（`col_scale_mode`）、行爆发（`row_scale_mode` / `first_row_burst`）、连续/随机全零行（`zero_row_ratio`）、块内高 Crest（`block_crest_*`）以及逐元素/整行/整列/块首/块内随机 `outlier` 注入；
   - **18 种内置预置模式（`--preset`）**：开箱覆盖 DeepSeek 实测特征、Qwen2.5-3B 实测特征（含 `qwen_attn_probs` / `qwen_massive_gate_act`）、典型通道/Token 离群、**BF16 边界（`bf16_edge`）**、**MXFP8 边界**、**MoE 非对齐分组** 与 **MatMul 大数抵消（`cancel_pair`）**；
   - **JSON / YAML 批量配置生成（`--config`）**：一条命令批量生成完整测试套件，支持导出 `.pt` 或 `.npy` 并自动产出 `suite_manifest.json`。

---

## 目录结构

```text
llm_operand_toolkit/
├── llm_operand_toolkit/        # 核心可导入 Python 包
│   ├── __init__.py
│   ├── metrics.py              # BF16 评测 + Ascend MXFP8 逐 bit 打包/评测 + Copula + 分布标签
│   ├── adapters.py             # 多格式 dump 加载器（dsv41 / ctlab_manifest / generic）
│   ├── analyzer.py             # 多 GPU 并行特征分析引擎
│   ├── comparator.py           # 跨模型特征对比引擎（JSON + MD + 交互式 HTML）
│   ├── universal_stats.py      # 通用统计指标（分位数/IQR/MAD/KS/W1/帕累托能量）与大白话指标词典
│   ├── visualizer.py           # 汇报级 300-DPI 图表 (18 图: 5 通用统计 + 13 深度透视) + 7 份 CSV + 画廊
│   ├── spatial_analyzer.py     # 行/列方向性、离群位置 2D 归因、Head/RoPE 周期、Block-32 聚集与跨层持久性分析
│   ├── plot_3d.py              # 真实张量 3D 立体柱状直方图 (bar3d)、3D 山峰曲面图与离线可旋转 3D HTML
│   ├── ppt_exporter.py         # 领导汇报精简版 PPT 生成器（8 页可编辑 .pptx + 单文件离线 HTML）
│   ├── presets.py              # 18 种实测校准预置模式与 10 种基础分布定义
│   ├── generator.py            # 可配置/多模式/批量数据生成引擎
│   ├── validator.py            # Real vs Synthetic vs Gaussian 闭环验收（兼容 dsv41 与 ctlab）
│   └── report_builder.py       # 单模型正式 Markdown 数值分析报告生成
├── configs/                    # 批量生成配置模板
│   ├── sample_suite.json
│   └── sample_suite.yaml
├── scripts/                    # 免安装命令行入口
│   ├── analyze_operands.py
│   ├── analyze_spatial_patterns.py  # 深度挖掘行/列共性、离群位置分布、周期性与跨步/跨层持久性 (S1-S6)
│   ├── plot_3d_outliers.py     # 一键导出真实张量 3D 立体柱状直方图 + 3D 曲面图 + 离线可旋转 3D HTML
│   ├── plot_dpsk_analysis.py   # 一键导出汇报级高清 PNG 图表 + CSV 数值表 + 指标词典 + HTML 画廊
│   ├── export_exec_ppt.py      # 一键生成 8 页领导汇报版 PPT（.pptx + 单文件离线 HTML）
│   ├── compare_models.py
│   ├── gen_data.py
│   ├── validate_gen.py
│   ├── build_layer_report.py
│   └── extract_from_lfs.py
├── tests/
│   ├── test_adapters_and_compare.py   # 纯 Python 单测（无 torch 亦可运行）
│   └── test_metrics_and_generator.py  # PyTorch 全功能单测
├── docs/
│   ├── DeepSeek_V4.1_Numerical_Modeling_Report.md
│   ├── DeepSeek_V4.1_Visual_Report.html
│   └── DeepSeek_vs_Qwen_Comparison_Summary.md
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## 快速上手

### 1. 安装依赖

```bash
pip install -r requirements.txt
# 可选：安装 matplotlib 生成 300-DPI 图表，安装 python-pptx 导出可编辑 .pptx，安装 PyYAML 支持 .yaml 配置
pip install -e ".[viz,ppt,yaml]"
```

### 2. 分析 DeepSeek V4.1 与 Qwen2.5-3B dump 数据

```bash
# (A) 分析 DeepSeek V4.1 BF16/MXFP8 dump（自动识别 dsv41 格式，8 GPU 并行）
python3 scripts/analyze_operands.py \
    --root /path/to/dsv41_work \
    --out-dir ./output/dsv41 \
    --precisions bf16 mxfp8 \
    --steps step_0001 step_0015 step_0030 \
    --ranks rank_0 rank_1 rank_2 rank_3 rank_4 rank_5 rank_6 rank_7 \
    --device cuda --num-gpus 8

# (A2) 一键生成 DeepSeek 汇报级高清图表 (最多 18 张 300-DPI PNG) + CSV 数值表 + 指标词典 + HTML 画廊
python3 scripts/plot_dpsk_analysis.py \
    --profiles ./output/dsv41/profiles.json \
    --raw-root /path/to/dsv41_work \
    --out-dir ./output/dsv41_viz \
    --precision bf16 --step 30

# (A3) 深度挖掘行/列方向共性、离群位置分布、Head/RoPE 周期、Block-32 聚集性与跨步/跨层持久性
python3 scripts/analyze_spatial_patterns.py \
    --root /path/to/dsv41_work \
    --out-dir ./output/dsv41_spatial \
    --precisions bf16 mxfp8 \
    --steps step_0001 step_0015 step_0030 \
    --ranks rank_0 rank_1 \
    --layers layer_00 layer_04 layer_09 \
    --device cuda

# (A3b) 一键导出真实数据 3D 立体柱状直方图 + 3D 山峰曲面图 + 离线可旋转 3D HTML
python3 scripts/plot_3d_outliers.py \
    --root /path/to/dsv41_work \
    --out-dir ./output/dsv41_3d \
    --precision bf16 --step step_0030 --rank rank_0 --layer layer_00 --device cuda

# (A4) 一键导出 8 页领导汇报精简版 PPT（可编辑 .pptx + 单文件离线 HTML，自动嵌入核心图表与口播提示）
python3 scripts/export_exec_ppt.py \
    --profiles ./output/dsv41/profiles.json \
    --viz-dir ./output/dsv41_viz \
    --compare-json ./output/dpsk_vs_qwen/cross_model_comparison.json \
    --out-dir ./output/exec_ppt

# (B) 分析 Qwen2.5-3B ctlab dump（自动识别 manifest.json + tensors/*.npy）
python3 scripts/analyze_operands.py \
    --root /path/to/qwen25_3b_dump \
    --out-dir ./output/qwen25_3b \
    --device cuda
```

### 3. 跨模型特征对比（DeepSeek V4.1 vs Qwen2.5-3B）

```bash
python3 scripts/compare_models.py \
    --profile-a ./output/dsv41/profiles.json --name-a "DeepSeek-V4.1" --prec-a bf16 --step-a 30 \
    --profile-b ./output/qwen25_3b/profiles.json --name-b "Qwen2.5-3B" --prec-b fp32 --step-b 0 \
    --out-dir ./output/dpsk_vs_qwen
```

输出文件：
- `./output/dpsk_vs_qwen/cross_model_comparison.md`（结构化差异总结与对齐对比表）
- `./output/dpsk_vs_qwen/cross_model_comparison.html`（离线交互式可视化对比图，浏览器直接打开）
- `./output/dpsk_vs_qwen/cross_model_comparison.json`（完整指标 JSON）

### 4. 生成数据：Python `gen_data()`（默认内存返回 Tensor，不落盘）与命令行

#### (A) Python API（推荐：默认不保存文件，直接返回 Tensor / 3-MatMul 成套字典）

```python
from llm_operand_toolkit import gen_data, gen_matmul_data

# 1) 单个张量：默认直接返回 torch.Tensor（不保存文件）
x = gen_data(preset="kimi_down_act", shape=(2048, 3072), dtype="bfloat16")
g = gen_data(preset="kimi_l92_grad", shape=(2048, 3584), dtype="bfloat16")
u = gen_data(dist="student_t", shape=(512, 2048), rms=1e-4, outlier_pattern="row")
a = gen_data(profiles="./output/dsv41/profiles.json", key="attn.wq_a|activation|forward")

# 2) 成套 3-MatMul（Fwd / dgrad / wgrad）：直接返回 (X, W, dY, group_list) 字典
pkg = gen_data(preset="kimi_l92_fallback_triplet", M=1024, compute_ref=True)
X, W, dY, group_list = pkg["X"], pkg["W"], pkg["dY"], pkg["group_list"]
Y_ref, dX_ref, dW_ref = pkg["ref"]["Y"], pkg["ref"]["dX"], pkg["ref"]["dW"]

# 3) 基于任意模型 profiles.json（DeepSeek / Qwen / Kimi）成套生成
pkg_prof = gen_matmul_data(
    profiles="./output/dsv41/profiles.json",
    module="ffn.experts.down_proj",
    precision="bf16",
    step=30,
    M=1024,
    pack_mxfp8=True,   # 同时附带 3 次 MatMul 全部 6 路精确收缩轴的 Ascend MXFP8 打包
)

# 4) 如需落盘，显式传 out=... 即可
x_saved = gen_data(preset="kimi_down_act", out="./output/kimi_down_act.pt")
```

#### (B) 命令行（同样默认不落盘，仅在传 `--out` 时保存）

```bash
# 查看全部 30 种单张量预设 + 8 种 3-MatMul 成套预设
python3 scripts/gen_data.py --list-presets

# 1) 生成 Kimi-K3 / DeepSeek / Qwen 3-MatMul 成套张量（带 FP32 黄金参考）
python3 scripts/gen_data.py --preset kimi_l92_fallback_triplet --M 1024 --compute-ref
python3 scripts/gen_data.py --mode triplet --profiles ./output/dsv41/profiles.json --module ffn.experts.down_proj --precision bf16 --step 30 --M 1024

# 2) 按统一 5 类离群模式（col / row / dual / isolated / uniform）或架构特征自定义生成
python3 scripts/gen_data.py --mode parametric --dist student_t --rms 5e-5 --shape 1024,2048 --outlier-pattern row
python3 scripts/gen_data.py --preset dpsk_wqb_wt --shape 1280,4096   # RoPE 每 256 维周期列
python3 scripts/gen_data.py --preset dpsk_wqb_act --shape 512,1280   # 同号直流偏置列

# 3) 使用 JSON / YAML 配置文件一键批量生成整套测试集
python3 scripts/gen_data.py --config configs/sample_suite.json --out ./output/my_suite
```

### 5. 运行单元测试与 4 级闭环验收（兼容 DeepSeek / Qwen / Kimi-K3）

```bash
# 运行单元测试
pytest -v

# 4 级闭环验收：L1 分布 + L2 2D 空间归因 + L3 BF16/MXFP8 量化 + L4 端到端 3-MatMul 误差对齐
python3 scripts/validate_gen.py --profiles ./output/dsv41/profiles.json --filter "bf16|step_0030|layer_00|" --device cuda
python3 scripts/validate_gen.py --profiles ./output/qwen25_3b/profiles.json --filter "fp32|step_0000|layer_00|" --device cuda
python3 scripts/validate_gen.py --profiles ./output/kimi_k3/profiles.json --filter "bf16|step_0185|" --device cuda
```

