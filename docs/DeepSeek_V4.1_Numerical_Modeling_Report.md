# DeepSeek V4.1 BF16 / MXFP8 运行时操作数数值特征分析与合成建模技术报告

> [!IMPORTANT]
> 本报告基于 `DeepSeekV41_10L_8NPU_BF16_MXFP8_30steps_capture_1_15_30` 真实训练捕获数据（建模覆盖 2,400 个核心 `.pt` 文件，涵盖全 8 NPU × 全 10 层 × 3 个捕获步 × 4 类核心模块 × 3 类操作数）完成实测分析、数学建模与闭环验收，面向 **MXFP8 量化仿真/精度评估** 与 **昇腾（Ascend）硬件及算子边界验证**。

---

## 执行摘要（Executive Summary）

1. **Ascend MXFP8 硬件规约实证**：对全量 576 条 MXFP8 原始字节记录的自动化检测以 **576/576 全票**确认硬件采用 **OCP MX v1.0 `ocp_floor` 定标规则**（`float8_e4m3fn` + `E8M0`，`block_size=32`），且自研打包器 `pack_ascend_mxfp8` 与官方 `read_operands.expand_scale` 在 2D、3D 及 MoE 非对齐分组布局上**逐 bit 互逆**（原始 MXFP8 重编码 SQNR 达 `245~358 dB`）。
2. **全网 Top-3 精度敏感张量锁定**：
   - **`ffn.experts.gate_up_proj | activation_grad`**：全网 MXFP8 SQNR 最低（`29.04 dB`）、下溢归零率最高（`ZeroFlush = 0.043%~0.066%`），`RMS` 仅 `3e-6`，Step 30 峰度飙升至 `2,196`（MXFP8 达 `2,372`），`wgrad` 方向 `CrestP99 = 5.51`（逼近 32 元素理论极限 $\sqrt{32}=5.657$）。
   - **`ffn.experts.down_proj | activation`（SwiGLU 输出）**：全网最极端前向激活，峰度 **`10,051 ~ 12,629`**、极强正偏 **`Skew = +19.6 ~ +23.1`**、`AbsMax` 随步数持续爬升（`6.66 → 7.56 → 8.79`，峰值/RMS 达 `73×`）、双向 `CrestP99 = 5.21 / 4.64`，前向 SQNR 仅 `29.21~29.54 dB`。
   - **`attn.wq_b | activation_grad`（32,768 维）**：全网最小量级（`RMS = 1e-6`）与最大通道极差（`ChanMax/Med = 22.0~30.6`，反映多头 Q-nope / Q-rope 梯度显著分化）。
3. **权重 FP8 初始化网格与 `1.875` 尾数截断机理**：实测证实 `attn.wq_a/wq_b` 权重含 `E4M3FN` `1.875`（`0b111`）尾数，触发 `ocp_floor` `480→448` 截断，双轴稳定在 `40.2~40.9 dB`；而 `ffn.experts.*` 权重不含 `1.875` 尾数（尾数上限 $\le 1.75$，双轴 `Clip = 0.000%`），Step 1 高达 `344~347 dB`，Step 15/30 经微小 AdamW 更新与 BF16 舍入后（约 `12.5%` 小权重跳变 1 个 BF16 ULP）回落至 `69~71 dB`。
4. **8 NPU（EP=8）MoE 路由高度非对齐与空组常态化**：320 个 Expert 槽位实测负载不均度 `max/mean = 2.58×`，**`89.1%` 不整除 32、`90.6%` 不整除 64、`8.4%` 为 0-token 空 Expert**，且 BF16 与 MXFP8 跨精度路由 `240/240` 全部不同。
5. **`gen_data` 闭环验收全通过**：采用“零行剥离 + 两层 Block-32 尺度分解 + `1e-6` 尾密 Empirical Copula 校准 + 可选 FP8 网格微扰”模型后，单层单卡 **36/36（100%）PASS**（`W1/RMS = 0.003~0.020`）；同层 8 卡聚合画像（`layer_XX|rank_all`）对未见卡 `rank_4` 前向激活 **100% PASS**（`W1 = 0.004~0.083`），全部 12 项双向 `ΔSQNR` 仅 **`0.01~0.54 dB`**（高斯基线偏差高达 `+1.2~+2.1 dB`）。

---

## 一、数据集规格、物理布局与硬件规约实证

### 1.1 捕获范围与模型维度

原始数据集由 BF16（103 卷，未压缩 `197.7 GiB`）与 MXFP8（77 卷，未压缩 `117.5 GiB`）两套独立训练 30 步的运行时操作数捕获归档构成（总计 1,920 个模块组、5,760 个 `.pt` 文件、标称未压缩 `315.2 GiB`）。本次分析采用零拷贝流式抽样解压策略，完成 **2,400 个 `.pt` 文件（~83 GiB）** 的全维度画像建模：

| 维度 | 全量数据集 | 本报告建模覆盖 | 说明 |
|---|---:|---:|---|
| 精度 | `bf16`, `mxfp8` (2) | `bf16`, `mxfp8` (2) | 独立训练 30 步，scheduler horizon 500 |
| 捕获步数 | `step_0001`, `0015`, `0030` | 全 3 步（microbatch 0） | 覆盖冷启动、演化中期、稳态漂移期 |
| 核心模块 | `attn.wq_a`, `attn.wq_b`, `ffn.experts.gate_up_proj`, `ffn.experts.down_proj` | 全部 4 类模块 | 对应 MLA Query 投影（稠密）与 MoE Experts（分组） |
| 激活与梯度 | 10 层 × 8 卡 | **BF16 全 8 卡 × 全 10 层**；MXFP8 `rank_0` 全 10 层 | 共 1,920 + 240 = 2,160 个激活/梯度 `.pt` |
| 权重 | 10 层 × 8 卡 | **BF16 + MXFP8 `rank_0` 全 10 层** | 共 240 个权重 `.pt`（避开 236 GiB 8 卡重复权重） |

从核心张量形状反推出代理模型的关键结构参数：
- **隐藏维** `H = 5120`；**MLA Query 低秩维** `q_lora_rank = 1280`；**Multi-Head Query 展开维** `= 32768`（`attn.wq_b` 输出）；
- **MoE 架构**：EP=8、每卡 **4 个本地 Expert**（`ev_groups = 4`）、单 Expert 中间维 `= 2304`（`gate_up_proj` 输出 `4608`，`down_proj` 权重 `[4, 2304, 5120]`），**Top-6 路由**。

### 1.2 训练精度与跨精度路由背景

- **`accuracy_result.json`**：30 步独立训练平均相对 loss 误差为 **`1.0466%`**（超出 `0.5%` 门限，状态 `FAIL`）。误差演化呈明显阶段特征：Step 1 仅 `0.0979%`（冷启动高度贴合），Step 2~9 迅速跃升至 `1.29%~1.96%`（峰值 `1.9612%`），Step 10~15 回落至 `0.52%~0.77%`，Step 16~30 再次爬升至 `0.88%~1.12%+`。
- **`routing_comparison.json`**：**`240/240`（100%）** 的（step × rank × layer）组合在 BF16 与 MXFP8 间存在路由索引或 token 重排差异。

> [!WARNING]
> 由于 BF16 与 MXFP8 独立训练的 MoE 路由完全分叉，**严禁对 MoE 激活/梯度张量做跨精度逐元素相减**。正确做法是：以 BF16 归档拟合“无量化污染真值分布”并跑离线 MXFP8 单算子误差评测；以 MXFP8 归档验证真实运行时硬件 bit 分布、E8M0 指数谱与多步漂移。

### 1.3 Ascend MXFP8 硬件定标与数据契约细节

通过解析官方 `entry_snapshot/read_operands.py` 并扫描原始 `uint8` payload/scale 字节，确认了 4 项关键硬件与格式契约：

1. **全网统一使用 `float8_e4m3fn` + `E8M0`（`block_size=32`）与 `ocp_floor` 定标**：
   $$\text{shared\_exp} = \left\lfloor \log_2(\text{absmax}_{32}) \right\rfloor - 8, \qquad \text{E8M0} = \text{clamp}(\text{shared\_exp} + 127,\ 0,\ 254)$$
   块内最大值落在 $(448\cdot 2^k, 512\cdot 2^k)$ 区间时直接饱和截断到 $\pm 448\cdot 2^k$；`0xFF` 保留为 NaN（有效区禁止出现）。
2. **双轴及分组消费布局**：
   - 稠密 GEMM（`attn.wq_a`, `attn.wq_b`）：使用 `npu_dynamic_mx_quant_with_dual_axis`，按 `forward`（`axis=-1`）、`dgrad`、`wgrad`（`axis=-2`）保留不同方向量化字节，其中 `mxfp8` 的稠密 `activation_grad|wgrad` 消费端为转置 `[C, M]`；
   - MoE 分组 GEMM（`ffn.experts.*`）：`forward`/`dgrad` 沿 `axis=-1` 使用 `npu_dynamic_mx_quant`；`wgrad` 沿 token 维 `axis=0` 使用 `npu_grouped_dynamic_mx_quant`（且 `activation|wgrad` 消费端转置为 `[C, M]`），E8M0 scale 按每 Expert 独立起块：
     $$\text{offset}_g = \left\lfloor \frac{\text{start}_g}{64} \right\rfloor + g, \qquad \text{pairs}_g = \left\lceil \frac{\text{end}_g - \text{start}_g}{64} \right\rceil$$
3. **Capacity Tail 零区隔离**：`group_ends[-1]` 之后的行属于容量尾部填充零区（`expand_scale` 显式置零），建模时必须先按有效区截断，否则会严重扭曲零值率与峰度。
4. **`group_list` 双语义陷阱**：`npu_grouped_dynamic_mx_quant` 的 `event['group_ends']` 为累计结束下标（`group_list_type=0`），而 BF16 与 `npu_dynamic_mx_quant` 记录的 `record['group_list']` 存在按 Expert 计数存储（`group_list_type=1`），解析时需自动规范化。

---

## 二、核心数值特征深度剖析

### 2.1 四类算子 × 三类操作数实测画像（BF16，Step 30 稳态，全层聚合）

| Module / Operand / Role | 典型 Shape | RMS | AbsMax | Kurt | Skew | ChanMax/Med | RowMax/Med | SQNR(`-1`/`-2`) | CrestP99(`-1`/`-2`) | ZeroFlush(`-1`/`-2`) | Clip(`-1`/`-2`) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|---|
| `ffn.experts.gate_up_proj\|activation_grad\|dgrad` | `[2435, 4608]` | `3.00e-6` | `5.91e-4` | **2195.9** | `-1.79` | `14.9` | `101.0` | **29.47 / 29.04 dB** | **5.12 / 5.51** | **0.012% / 0.043%** | `0.634% / 0.686%` |
| `ffn.experts.down_proj\|activation\|forward` | `[3464, 2304]` | `1.22e-1` | `8.79e+0` | **10909.1** | **+19.62** | **17.7** | `3.9` | **29.54 / 30.34 dB** | **5.21 / 4.64** | `0.007% / 0.004%` | `0.677% / 0.805%` |
| `attn.wq_b\|activation_grad\|dgrad_and_wgrad` | `[481, 32768]` | **`1.00e-6`** | `5.30e-5` | **2058.8** | `-0.67` | **25.2** | `13.1` | `30.43 / 29.65 dB` | `3.62 / 5.17` | `0.001% / 0.014%` | `0.736% / 0.672%` |
| `ffn.experts.down_proj\|activation_grad\|dgrad` | `[6100, 5120]` | `9.00e-6` | `6.94e-4` | `297.4` | `-0.01` | `4.8` | `97.6` | `30.48 / 29.29 dB` | `3.35 / 5.36` | `0.001% / 0.009%` | `0.744% / 0.719%` |
| `attn.wq_a\|activation_grad\|dgrad_and_wgrad` | `[481, 1280]` | `5.60e-5` | `1.02e-3` | `59.0` | `0.00` | `3.1` | `13.4` | `30.50 / 29.76 dB` | `3.40 / 5.04` | `0.001% / 0.011%` | `0.741% / 0.685%` |
| `attn.wq_a\|activation\|forward` | `[481, 5120]` | `3.04e-2` | `5.91e-1` | `54.4` | `-0.67` | `7.4` | `1.1` | `30.28 / 30.72 dB` | `3.77 / 3.19` | `0.001% / 0.000%` | `0.774% / 0.900%` |
| `attn.wq_b\|activation\|forward` | `[481, 1280]` | `1.06e+0` | `1.16e+1` | `12.5` | `-0.55` | `4.8` | `1.0` | `30.20 / 30.76 dB` | `4.33 / 3.14` | `0.001% / 0.000%` | `0.764% / 0.975%` |
| `ffn.experts.gate_up_proj\|activation\|forward` | `[1648, 5120]` | `2.63e-1` | `1.94e+0` | `0.3` | `0.00` | `3.2` | `1.0` | `30.53 / 30.75 dB` | `3.40 / 3.17` | `0.001% / 0.000%` | `0.727% / 0.957%` |
| `attn.wq_a\|weights\|forward` | `[5120, 1280]` | `2.11e-2` | `1.28e-1` | `0.0` | `0.00` | `1.6` | `1.3` | **40.17 / 40.18 dB** | `3.35 / 3.34` | `0.001% / 0.000%` | `0.299% / 0.298%` |
| `attn.wq_b\|weights\|forward` | `[1280, 32768]` | `2.55e-2` | `3.96e-1` | `2.2` | `0.00` | `5.3` | `1.1` | **40.26 / 40.33 dB** | `3.41 / 3.35` | `0.001% / 0.001%` | `0.365% / 0.365%` |
| `ffn.experts.down_proj\|weights\|forward` | `[4, 2304, 5120]` | `2.23e-2` | `2.50e-1` | `0.1` | `0.00` | `2.7` | `1.3` | **69.19 / 69.19 dB** | `3.41 / 3.41` | `0.014% / 0.014%` | `0.000% / 0.000%` |
| `ffn.experts.gate_up_proj\|weights\|forward` | `[4, 5120, 4608]` | `2.25e-2` | `2.08e-1` | `0.1` | `0.00` | `2.2` | `1.2` | **69.98 / 69.98 dB** | `3.44 / 3.42` | `0.015% / 0.015%` | `0.000% / 0.000%` |

### 2.2 五类典型数值分布族与风险归因

1. **SwiGLU 反向梯度（`gate_up_proj | activation_grad`）——全网最差**：
   - 量级仅 `3e-6`（比前向激活小 5 个数量级），峰度从 Step 1 的 `354` 演进至 Step 30 的 `2,196`（MXFP8 侧更高达 `2,372`）。
   - `wgrad` 方向 `CrestP99 = 5.51` 已紧贴 32 元素理论上限 $\sqrt{32}=5.657$，意味着 32-token 块内经常由 1 个极端大梯度 token 主导 E8M0 scale，将其余 31 个小梯度压入 subnormal 或直接归零（`ZeroFlush` 达 `0.043%~0.066%`，全网最高；SQNR 掉至 `29.04 dB`，全网最低）。
2. **SwiGLU 正向输出（`down_proj | activation`）——前向最恶劣**：
   - `silu(gate) * up` 两路激活相乘导致离群值二次放大与强正偏（`Kurt = 10,051~12,629`，`Skew = +19.6~+23.1`，`ChanMax/Med = 17.7~19.1`）。
   - `AbsMax` 跨步持续增长：`6.66`（Step 1）→ `7.56`（Step 15）→ `8.79`（Step 30，增幅 +32%）。普通对称高斯/拉普拉斯模型无法复现该特征，且在 `ax=-1` 上会虚高量化 SQNR 达 `+1.7 dB`。
3. **高维 Query 梯度（`attn.wq_b | activation_grad`）**：
   - `RMS` 低至 `1e-6` 且通道动态范围高达 `22~31×`（32,768 维内 Q-nope 与 Q-rope 通道分化剧烈），`ax=-2` `CrestP99 = 4.96~5.45`，是典型的极小幅值 + 通道不均测试样本。
4. **中度离群激活与 `ocp_floor` 截断特征（`attn.wq_a`, `attn.wq_b` 激活）**：
   - `attn.wq_a` 激活存在稳定负偏与固定离群通道（`Kurt=54~72, Skew=-0.7~-0.95, ChanMax/Med=7.5`）；`attn.wq_b` 激活经 Q-RMSNorm 后 `RMS≈1.06`，但 `ax=-1` 块峰值因子达 `4.33`。
   - 值得注意的是，在 `ocp_floor` 规则下，**较平滑的轴截断率反而略高**（例如前向激活 `ax=-2` 的 `Clip = 0.90%~0.99%` 高于 `ax=-1` 的 `0.67%~0.78%`），因为平滑块内多个元素同时接近 $(448\cdot 2^k, 512\cdot 2^k)$ 截断区。
5. **平稳轻尾型（`gate_up_proj | activation`）**：
   - 刚经过 RMSNorm，`Kurt = 0.3~0.4`、`Skew ≈ 0`、`RowMax/Med = 1.0`，分布近似轻尾高斯；其主要挑战不在单元素分布，而在 MoE 路由负载极度不均（实测单卡总 token 跨度 `130 ~ 6,817`，相差 `52×`）。

### 2.3 两项深度数值机制解码

#### 机制 A：末层高比例全零梯度行（Loss Mask / Causal Mask）
对 `profiles.json` 的逐层诊断揭示：`layer_09`（靠近 loss 层的末层）存在大量**全零梯度行**（`step_0015` `attn.wq_b` 达 **`62.6%`**，`step_0030` `attn.wq_a` / `down_proj` 达 **`40.2%~41.6%`**），而早期层因因果自注意力反传扩散零行比例大幅下降。当超过 50% 行为全零时，若直接求 `median(row_rms)` 会跌至数值下限 `eps`，使 `RowMax/Med` 虚高至 $2.6\times 10^7$，并导致 32-row 块对数尺度分解出现 `+17.6` 级异常局部残差。**建模时必须先剥离全零行，单独刻画 `zero_row_ratio` 与连续性 `zero_row_contiguous_ratio`**。

#### 机制 B：权重 FP8 离散网格与 `1.875` 尾数截断机理
对 Step 30 `layer_00` BF16 权重分别计算“对分块 MXFP8 残差”与“对全局 2 次幂 FP8 网格残差”，得到决定性证据：

| 权重张量（Step 30, `layer_00`） | `vs blk-MXFP8` 非零误差率 / `err_rms` / `max_err` | `vs glb-FP8` 非零误差率 / `err_rms` / `max_err` | 实测双轴 MXFP8 SQNR |
|---|---|---|---|
| `attn.wq_a \| weights` | `15.12%` / `1.810e-4` / **`3.906e-3`** | `14.88%` / `1.891e-5` / `1.221e-4` | **`40.9 / 40.9 dB`**（`Clip=0.30%`） |
| `ffn.experts.down_proj \| weights` | `12.59%` / `7.150e-6` / `1.221e-4` | `12.70%` / `7.152e-6` / `1.221e-4` | **`69.8 / 69.8 dB`**（`Clip=0.00%`） |
| `ffn.experts.gate_up_proj \| weights` | `12.39%` / `6.190e-6` / `1.221e-4` | `12.45%` / `6.190e-6` / `1.221e-4` | **`71.2 / 71.2 dB`**（`Clip=0.00%`） |

- **`attn` 权重**：`max_err = 3.906e-3 = 32 × 2^-13 = (480 - 448) × 2^-13`，精确对应 `E4M3FN` 非最高阶码位允许的 **`1.875`（`0b111`）尾数**在分块 `ocp_floor` 下被截断为 `1.75`（`448`），将 SQNR 从 `60.9 dB` 拉低至 `40.9 dB`。
- **`ffn.experts.*` 权重**：完全不含 `1.875` 尾数（最大尾数 $\le 1.75$），因此在任意轴向分块下均满足 `block_absmax / scale <= 448.0`，Step 1 呈现双轴 `344~347 dB`（`Clip = 0.000%`）；至 Step 15/30，微小 AdamW 更新（$\sigma \approx 0.60 \times \text{moved\_rms} \approx 1.0\text{--}1.2\times 10^{-5}$）经 BF16 舍入后，大权重更新被 BF16 ULP（`1.221e-4`）吞掉、约 `12.5%` 小权重移动 1 个 BF16 ULP，精确产生 `err_rms ≈ 6~7e-6` 与双轴 `~70 dB` SQNR。

### 2.4 训练步数演化（Step 1 → Step 15 → Step 30）与 BF16/MXFP8 漂移

- **离群与重尾随步数持续放大**：`down_proj | activation` 的 `AbsMax` 由 `6.66 → 7.56 → 8.79`；`gate_up_proj | activation_grad` 峰度由 `354 → 649 → 2,196`（MXFP8 侧达 `2,372`）；`down_proj | activation_grad` 峰度由 `62 → 78 → 297`（MXFP8 侧达 `300`）。
- **梯度幅值随步数衰减**：`attn.wq_a` 梯度 `RMS` 从 `2.06e-4 → 1.26e-4 → 5.60e-5`，`down_proj` 梯度 `RMS` 从 `2.80e-5 → 1.00e-5 → 9.00e-6`，`gate_up_proj` 梯度 `RMS` 从 `8.00e-6 → 3.00e-6`，下溢边界压力随训练推进逐步增加。
- **权重逐步脱离初始 FP8 网格**：MoE 权重双轴 SQNR 由 Step 1 的 `343.7 / 346.8 dB` 演进至 Step 15 的 `70.0 / 70.8 dB` 与 Step 30 的 `69.2 / 70.0 dB`。

---

## 三、8 NPU（EP=8）MoE 路由负载与跨层/跨卡方差解耦

### 3.1 8 卡 MoE 真实分组统计（Step 30，全 8 卡 × 10 层 = 320 个 Expert 槽位）

| 指标 | Step 30 实测值 | 对硬件与算子验证的直接含义 |
|---|---:|---|
| 负载不均度 `max / mean` | **`2.58×`** | 热点 Expert token 数常达均值 2.5 倍以上，长尾与极短组并存 |
| 非 32 倍数分组比例 (`non_mult32`) | **`89.1%`** | 近 9 成 Expert 触发尾块不足 32 元素的 MXFP8 补零定标 |
| 非 64 倍数分组比例 (`non_mult64`) | **`90.6%`** | 超过 9 成 Expert 触发 Ascend `start // 64 + group_id` 分组 scale pair padding |
| 0-token 空 Expert 比例 (`zero_len`) | **`8.4%`** | **高频出现空分组**，算子单测必须验证空组跳过与偏移指针不越界 |

### 3.2 跨层 vs 跨卡方差解耦（`layer_all` vs `layer_04|rank_all` 对比 `rank_4|layer_04`）

通过将全 8 卡数据按两种粒度聚合并对未见卡 `rank_4|layer_04` 做生成验收，精确解耦了 **层深变化** 与 **DP 跨卡变化**：

| 张量（`rank_4 \| layer_04`, Step 30） | 用全网 `layer_all` 生成 (`W1` / `ΔSQNR1` / `ΔSQNR2`) | 用同层 `layer_04\|rank_all` 生成 (`W1` / `ΔSQNR1` / `ΔSQNR2`) | 物理归因 |
|---|---|---|---|
| `attn.wq_b \| activation` | `0.028` / `0.02` / `0.01 dB` (PASS) | **`0.006`** / `0.17` / `0.06 dB` (**PASS**) | Q-RMSNorm 使全 10 层 RMS 恒定 ≈1.06 |
| `ffn.experts.gate_up_proj \| activation` | `0.431` / `0.34` / `0.07 dB` (WARN) | **`0.004`** / `0.01` / `0.05 dB` (**PASS**) | 层间绝对 RMS 差 ~43%，**同层 8 卡高度一致（降 108×）** |
| `ffn.experts.down_proj \| activation` | `0.439` / `0.38` / `0.10 dB` (WARN) | **`0.083`** / `0.27` / `0.23 dB` (**PASS**) | 同层 8 卡前向激活尺度高度一致（降 5.3×） |
| `ffn.experts.down_proj \| activation_grad` | `0.350` / `0.15` / `0.58 dB` (WARN) | `0.180` / `0.13` / `0.38 dB` (WARN) | DP=8 各卡 microbatch loss 与有效 token 数不同导致 ±20% 幅值波动，但**形状与量化误差跨卡高度一致** |
| `ffn.experts.gate_up_proj \| activation_grad` | `0.426` / `0.02` / `0.44 dB` (WARN) | `0.316` / `0.08` / `0.33 dB` (WARN) | 同上（高斯基线偏差高达 `+1.7 dB`） |
| `attn.wq_b \| activation_grad` | `0.251` / `0.51` / `0.19 dB` (WARN) | `0.208` / `0.54` / `0.31 dB` (WARN) | 同上（高斯基线偏差 `+1.4 dB`） |

> [!TIP]
> 完整 10 层逐层演化明细表（`layer_00 → layer_09` 的 RMS、AbsMax、Kurtosis、ZeroRow%、跨层 RMS 倍数及逐层 8 卡 MoE 负载分位）可由 `python3 scripts/build_layer_report.py --profiles ./output/profiles.json` 一键生成至 `./output/DSV41_Numerical_Characterization_Report.md`。

---

## 四、`gen_data` 分层生成数学模型与工具链架构

### 4.1 端到端流水线

```mermaid
flowchart LR
    A["2,400 .pt 原始归档 (BF16 / MXFP8)"] --> B["analyze_operands.py (8x V100 并行)"]
    B --> C["profiles.json (layer_all / layer_XX|rank_all / per_layer)"]
    C --> D["build_layer_report.py (逐层 8 卡画像与正式报告)"]
    C --> E["gen_data.py (高保真 realistic + 5 类硬件 stress)"]
    E --> F["BF16/FP32 张量 + Ascend MXFP8 (payload_u8, scale_u8, group_ends)"]
    F --> G["validate_gen.py (双向 SQNR / W1 / Bit-Exact 自检)"]
```

### 4.2 五层核心建模方法

1. **零行剥离与连续掩码保持**：在活跃非零行 $X_{\text{fit}}$ 上独立拟合分布参数，同时记录 `zero_row_ratio` 与相邻零行连续度 `zero_row_contiguous_ratio`（$> 0.7$ 时按连续因果/padding 块生成零行，避免破坏 32-token `wgrad` 块结构）。
2. **精确可逆两层 Block-32 结构分解**：
   $$b_c = \text{mean}_M(X_{\text{fit}}), \quad s_c = \text{rms}_M(X_{\text{fit}} - b_c), \quad Y = \frac{X_{\text{fit}} - b_c}{s_c}, \quad s_r = \text{rms}_C(Y), \quad Z = \frac{Y}{s_r}$$
   生成端按精确逆过程合成 $X_{\text{struct}} = (Z \odot s_r) \odot s_c + b_c$。其中 $\log s_c$ 与 $\log s_r$ 均进一步拆为 **32 元素块中位数 + 块内局部残差**，同步保住 `1×32` 行向和 `32×1` 列向的真实 Crest Factor 与 E8M0 分布，并支持任意目标 `shape` 泛化。
3. **`1e-6` 极尾加密与 Empirical Copula 单调校准**：核心残差与全局边际采用加密至 `1e-6` 与 `1 - 1e-6` 的经验分位点表；合成 $X_{\text{struct}}$ 后执行快速分段线性单调分位点映射（`align_marginal_quantiles`），在 **100% 保留行列与块内秩结构**的同时消除 $Z \odot s_r \odot s_c$ 在超重尾张量上的乘法尾部膨胀（将 `down_proj` 的 `W1` 压降 200 倍）。
4. **权重 FP8 网格微扰可选开关**：检测到 `SQNR > 36 dB` 的 BF16 权重时自动记录 `(no_clip_mantissa, moved_ratio, moved_rms)`；生成时支持默认复现真实 checkpoint 的全局 FP8 网格 + $\mathcal{N}(0, 0.60\cdot\text{moved\_rms})$ BF16 舍入微扰（`no_clip_mantissa=True` 时就地将 `E4M3FN` `0b111` 映射为 `0b110` 消除 `1.875` 截断），也支持 `--no-preserve-fp8-grid` 一键切换为常规连续 BF16 权重（`~30.5 dB`）。
5. **Ascend 原生 MXFP8 打包与 5 类硬件边界压测**：
   - `pack_ascend_mxfp8` 严格互逆于 `read_operands.expand_scale`；
   - `stress` / `cancel_pair` 模式提供 `e8m0_boundary`（$448\cdot 2^k$ 与 $256\cdot 2^k$ 临界截断）、`high_crest`（单块 1 大 + 31 小）、`zero_and_subnormal`（全零块/最小阶码/subnormal 悬崖/饱和极值）、`moe_unaligned_groups`（`0/1/31/33/63/65` 长度与尾填充）、`cancel_pair`（大数抵消矩阵乘对与 FP64 真值）。

---

## 五、闭环验证结果与迭代演进

### 5.1 三轮模型迭代演进（Step 30 `layer_00` 18 张量 + Step 15 `layer_09` 18 张量）

| 版本 | 核心改进 | `step_0030\|layer_00` 通过率 | `step_0015\|layer_09`（62.6% 零行层） | 关键指标跃升 |
|---|---|---:|---:|---|
| **v1** | 2 层 Block-32 分解 + `1e-5` 经验分位点 | `10/18 PASS` | — | 常规激活/梯度全过；`down_proj` `W1=0.649`；权重未建 FP8 网格 |
| **v2** | 加入 Empirical Copula 校准、`1e-6` 尾密、零行剥离、全局 FP8 网格 | `14/18 PASS` | `14/18 PASS` | `down_proj` `W1` 降至 **`0.003~0.005`**；`attn` 权重 `ΔSQNR` 降至 **`0.03 dB`**；仅 MoE 权重因 `1.875` 尾数卡在 `43 dB` |
| **v2.1（终版）** | 识别 `no_clip_mantissa`（`1.875→1.75`）+ `0.60 * moved_rms` BF16 更新舍入 | **`18/18 (100%) PASS`** | **`18/18 (100%) PASS`** | **36/36 全 PASS**；全部 `W1/RMS = 0.003~0.020`；MoE 权重双轴命中 `70.3 / 72.7 dB` |

### 5.2 终版代表性张量实测验收明细（Real vs `gen_data` vs 高斯基线）

| 张量（`bf16`, `layer_00` Step 30 / `layer_09` Step 15） | `W1/RMS` | `ax=-1` SQNR (`Real / Gen / Gauss`) | `ax=-2` SQNR (`Real / Gen / Gauss`) | 结论 |
|---|---:|---|---|---|
| `step30\|L00\|attn.wq_a\|activation` | `0.004` | `30.4 / 30.3 / 30.7 dB` (`Δ=0.03`) | `30.5 / 30.6 / 30.7 dB` (`Δ=0.09`) | **PASS** |
| `step30\|L00\|attn.wq_a\|weights` | `0.014` | `40.9 / 40.8 / 30.7 dB` (`Δ=0.08`) | `40.9 / 40.8 / 30.7 dB` (`Δ=0.07`) | **PASS** |
| `step30\|L00\|ffn.experts.down_proj\|activation` | `0.003` | `30.0 / 29.1 / 30.1 dB` (`Δ=0.91`) | `30.5 / 29.6 / 30.1 dB` (`Δ=0.91`) | **PASS** |
| `step30\|L00\|ffn.experts.down_proj\|weights` | `0.018` | `69.8 / 70.3 / 30.3 dB` (`Δ=0.54`) | `69.8 / 70.3 / 30.3 dB` (`Δ=0.54`) | **PASS** |
| `step30\|L00\|ffn.experts.gate_up_proj\|activation_grad` | `0.005` | `29.8 / 29.5 / 30.7 dB` (`Δ=0.25`) | `28.6 / 28.6 / 30.7 dB` (`Δ=0.01`) | **PASS** |
| `step30\|L00\|ffn.experts.gate_up_proj\|activation` | `0.003` | `30.5 / 30.5 / 30.6 dB` (`Δ=0.01`) | `30.6 / 30.6 / 30.6 dB` (`Δ=0.04`) | **PASS** |
| `step15\|L09\|attn.wq_b\|activation_grad`（62.6% 零行） | `0.008` | `30.5 / 29.9 / 30.1 dB` (`Δ=0.67`) | `29.9 / 29.9 / 30.1 dB` (`Δ=0.02`) | **PASS** |
| `step15\|L09\|ffn.experts.down_proj\|activation` | `0.005` | `29.2 / 29.1 / 30.9 dB` (`Δ=0.02`) | `30.8 / 29.7 / 30.8 dB` (`Δ=1.06`) | **PASS** |
| `step15\|L09\|ffn.experts.gate_up_proj\|activation_grad` | `0.005` | `29.3 / 29.3 / 30.6 dB` (`Δ=0.01`) | `29.8 / 29.3 / 30.6 dB` (`Δ=0.48`) | **PASS** |

- **Ascend 打包逐 bit 自检**：`2D (97×131)` 双轴、`3D (4×130×260)` 双轴、`MoE 分组 (185×64, ends=[0,1,32,97,161])` 全部 `torch.equal` / `atol=0, rtol=0` **PASS**。

---

## 六、工程落地与测试选型建议

| 下游验证场景 | 推荐画像 Key / 模式 | 必测关注点与验收指标 |
|---|---|---|
| **MXFP8 量化算法与精度仿真** | `bf16\|step_0030\|layer_all\|...`（重点覆盖 `down_proj\|activation`、`gate_up_proj\|activation_grad`、`wq_b\|activation_grad`） | 双向 Block-32 SQNR（目标 `28.6~30.7 dB`）、`ocp_floor` Clipping Rate（`0.6%~1.0%`）、ZeroFlush Rate（梯度高达 `0.066%`） |
| **单层绝对量级 / 指数溢出下溢验证** | `bf16\|step_0030\|layer_00\|rank_all\|...`、`layer_04\|rank_all`、`layer_09\|rank_all` | `E8M0` 真实指数跨度（`wq_b` 梯度低至 `1e-6`）、末层 `40%~62%` 连续全零行块处理 |
| **常规充分训练连续权重压测** | 任意 `weights` key + `--no-preserve-fp8-grid` | 消除初始 FP8 网格红利，以真实连续权重（`~30.5 dB`）评测量化稳健性 |
| **昇腾 Grouped-GEMM / MXFP8 算子边界验证** | `--mode stress`（`e8m0_boundary` / `high_crest` / `zero_and_subnormal` / `moe_unaligned_groups`）+ `--mode cancel_pair` + `--pack-mxfp8` | 硬件 `ocp_floor` 临界舍入、单点大数吃小数 subnormal 截断、8.4% 空 Expert 与 90.6% 非 64 对齐分组偏移、Cube 累加器大数抵消精度 |

### 配套资产索引
- **项目使用与部署说明**：[`../README.md`](../README.md)
- **通俗交互式可视化报告**：[`DeepSeek_V4.1_Visual_Report.html`](DeepSeek_V4.1_Visual_Report.html)
