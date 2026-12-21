# DeepSeek-V4.1 vs Qwen2.5-3B 实测数值分布特征对比总结

本报告基于同一套分析与量化仿真口径（BF16 + Ascend MXFP8 `ocp_floor` / block-32 双向评测），对 **DeepSeek-V4.1（BF16 Step 30，10 层 × 8 NPU，MLA + MoE 架构，12 组对齐张量）** 与 **Qwen2.5-3B（FP32 Full-Parameter SFT Step 0，Layers 0–3，GQA + Dense MLP 架构，60 组张量）** 进行语义对齐与数值特征对比。

---

## 一、六大核心差异总结

### 1. 前向激活离群与偏态：Qwen2.5-3B 的“通道离群 + 巨型激活”显著更极端
- **SwiGLU 下投影输入（共性中的极端分化）**：两个模型的 `down_proj` 前向激活都是最典型的正偏重尾分布（源于 $\text{SiLU}(\text{gate}) \odot \text{up}$ 乘法放大效应），但 Qwen2.5-3B 尖锐得多：
  - DeepSeek `ffn.experts.down_proj`：RMS `0.121`，峰度 `1605.2`，偏度 `+2.79`，通道极差 `12.8×`，`CrestP99 = 5.23`，MXFP8 最低 SQNR `29.42 dB`。
  - Qwen `mlp.down_proj`：RMS `0.0903`，峰度 **`4857.2`**（3.0×），偏度 **`+23.49`**（8.4×），通道极差 **`92.8×`**（7.3×），`CrestP99 = 5.58`（逼近理论极限 $\sqrt{32}\approx 5.66$），MXFP8 最低 SQNR 跌至 **`28.89 dB`**。
- **FFN 门控/升维输入（结构性分野，形态 W1 达 `0.753`）**：
  - DeepSeek `ffn.experts.gate_up_proj` 经 RMSNorm 后近乎标准高斯（峰度 `0.2`、偏度 `0.00`、通道极差 `3.1×`、`CrestP99 = 3.39`）。
  - Qwen `mlp.up_proj`（Layer 0）已呈轻重尾（峰度 `7.4`、`CrestP99 = 4.93`），而含 Layer 0 + Layer 1 的 `mlp.gate_proj` 飙升至 RMS **`4.93`**、峰度 **`601.6`**、偏度 **`-16.30`**、通道极差 **`178.7×`**——清晰暴露出 Qwen2.5 预训练模型在 Layer 1+ 出现的经典 **Massive Activation（巨型负向通道离群）** 现象。
- **Attention Query 投影输入**：
  - DeepSeek `attn.wq_a` / `wq_b` 通道极差 `7.9× / 4.8×`、`MXFP8 SQNR = 30.28 / 30.25 dB`；
  - Qwen `self_attn.q_proj` 通道极差高达 **`17.8×`**、`CrestP99 = 5.28`，MXFP8 SQNR 降至 **`29.45 dB`**（比 DeepSeek 低 `0.83 dB`）。

### 2. Qwen 独有的“巨型 QKV Bias → Attention Scores 量级雪崩”与 Softmax 精度杀手
- DeepSeek-V4.1 MLA 投影不含巨型偏置，激活量级保持在 `0.03 ~ 1.06`；
- Qwen2.5-3B 带有极端的 1D Q/K/V Bias：
  - `self_attn.k_proj.bias`（`[256]`）：RMS **`5.93`**、AbsMax **`39.3`**、通道极差 **`88.7×`**（比 `q_proj.bias` RMS `0.935` 大 6×，比 `v_proj.bias` RMS `0.094` 大 63×）。
  - 该巨型偏置直接将 `attn_k` 推至 RMS `6.16` / AbsMax `40.9`，进而导致 `attn_scores`（$QK^\top/\sqrt{d}$）冲高到 **RMS `710`、AbsMax `3730`**。
- **全模型 MXFP8 精度最低点出现在 Attention 核心**：
  - `self_attn.attn_probs`（Softmax 概率矩阵）：仅 **`26.47 dB`**（`ax=-1`）/ `28.00 dB`（`ax=-2`），源于 `[0, 1]` 非负极度稀疏右偏（偏度 `+8.80`、峰度 `92.9`）；
  - `self_attn.attn_dscores`（反向）：仅 **`27.41 / 27.53 dB`**（RMS `6.0e-6`、峰度 `1764.3`、通道极差 `65.5×`）；
  - `self_attn.o_proj` 输入与输出：`28.43 / 28.56 dB`。

### 3. 反向梯度量级、零行机制与极端尖刺的对比
- **量级差距（DeepSeek 小 15× ~ 50×，下溢压力更大）**：
  - DeepSeek 反向梯度普遍落在 `1.0e-6 ~ 7.9e-5`（尤其 `attn.wq_b` `1.0e-6`、`gate_up_proj` `3.0e-6`），E8M0 指数逼近低位边界；
  - Qwen SFT Step 0 线性层梯度落在 `4.5e-5 ~ 4.23e-4`（仅 `attn_dscores` 跌到 `6.0e-6`）。
- **零行占比（DeepSeek `5.7%~6.5%` vs Qwen `1.6%~3.1%`）**：
  - 虽然 Qwen SFT 样本中有 50% 的 prompt token 标签被掩码为 `-100`，但在因果自注意力下，后半段 response token 会向前半段 prompt token 回传 K/V 梯度，因此前向线性层实际只留下末位/移位导致的 `1/64 ~ 2/64`（`1.6% ~ 3.1%`）精确零行，并伴随强烈的 `token0_sink`（首 token 梯度汇点突发）。
- **极端单点尖刺与权重梯度 `dW`**：
  - 受 Layer 1 巨型激活传导，Qwen `mlp.gate_proj` 的 `activation_grad` 峰度达 **`30,754.2`**（通道极差 `43,515×`），其 `weight_grad (dW)` 峰度更是飙升至 **`628,255.8`**（偏度 `+138.4`）；`mlp.down_proj` `dW` 的 MXFP8 `ax=-1` SQNR 跌至 **`28.40 dB`**（通道极差 `207×`）。
- **双向方向性共性**：两个模型的线性层反向梯度均一致表现为 **`axis=-2`（token 轴）MXFP8 SQNR 比 `axis=-1` 低 0.7 ~ 1.4 dB**，由行突发（`row_bursts` + `token0_sink`）推高块内 `CrestP99` 至 `5.2 ~ 5.55` 所致。

### 4. 权重分布的本质分野：FP8 离散网格初始化 vs 连续预训练权重
| 对比维度 | DeepSeek-V4.1 | Qwen2.5-3B |
|---|---|---|
| 是否命中 FP8 离散网格 | **5/5 全部命中** | **0/5 全部为连续权重** |
| Attention 权重 MXFP8 SQNR | `39.89 ~ 40.35 dB` | `30.23 ~ 30.65 dB` |
| FFN 权重 MXFP8 SQNR | `69.86 ~ 70.35 dB`（MoE 专家权重） | `29.64 ~ 30.18 dB` |
| 权重重尾异常 | 无（峰度 `0.0 ~ 1.8`） | `mlp.gate_proj` 呈显著重尾（峰度 `11.8`、`CrestP99 = 4.64`、`SQNR = 29.64 dB`） |

### 5. 架构独有验证痛点总结
- **DeepSeek-V4.1 重点关注**：
  1. MoE 非对齐分组路由（不均衡度 `2.58×`、`89.1%` 非 32 倍数、`8.4%` 空专家组、Ascend grouped E8M0 `floor(start/64)+group_id` 布局）；
  2. 超小量级梯度（`1e-6 ~ 3e-6`）下的 BF16/FP8 下溢与清零；
  3. FP8 网格热启动权重 vs 连续权重的量化差异。
- **Qwen2.5-3B 重点关注**：
  1. Attention 核心低精度算子（`attn_probs 26.47 dB`、`attn_dscores 27.41 dB`、`o_proj 28.43 dB`）与巨型 `k_proj.bias (39.3)` 引发的 `attn_scores (3730)` 宽动态范围；
  2. Layer 1+ 巨型通道激活（`mlp.gate_proj` `178.7×` 通道极差）及由此放大的极端 `dY`/`dW` 尖刺（峰度 `30K ~ 628K`）；
  3. 更极端的 SwiGLU 正偏重尾激活（`mlp.down_proj` 峰度 `4857`、偏度 `+23.5`）。

---

## 二、已校准的 `gen_data.py` 预置模式映射表

基于上述实测数据，工具库 [`presets.py`](../llm_operand_toolkit/presets.py) 已完成校准并扩充至 **18 种内置模式**：

| 测试目标 | 对应预置 `--preset` | 核心实测校准特征 |
|---|---|---|
| DeepSeek SwiGLU 重尾激活 | `dpsk_swiglu_act` | `RMS=0.122`, 正偏重尾, 16× 离群列, 强正向尖刺 |
| DeepSeek 超小梯度下溢 | `dpsk_moe_grad` / `dpsk_wqb_grad` | `RMS=1e-6 ~ 3e-6`, `ax=-2` 高 Crest, 连续零行 |
| DeepSeek MoE 非对齐分组 | `moe_unaligned_groups` | 含 `0/1/31/33/63/65` 长度 + 容量尾 + Ascend 分组打包 |
| Qwen Attention 输入激活 | `qwen_attn_act` | `RMS=0.30`, 轻负偏, `17.5×` 固定离群列, `CrestP99~5.28` |
| Qwen 极端 SwiGLU 下投影激活 | `qwen_mlp_swiglu` | `RMS=0.090`, 极强正偏重尾 (`Kurt~4857`, `Skew~+23.5`), 高通道极差 |
| Qwen L1+ 巨型激活通道 | `qwen_massive_gate_act` | `RMS=4.93`, 极强负偏 (`Skew~-16.3`), `150×~180×` 巨型离群列 |
| Qwen Attention Softmax 精度杀手 | `qwen_attn_probs` | `[16,64,64]` 非负稀疏右偏 (`MXFP8~26.5 dB`) |
| Qwen SFT 反向梯度 | `qwen_sft_grad` | `RMS=1e-4`, `token0_sink` 首行爆发 + `3.1%` 零行 + `ax=-2` 高 Crest |
| BF16 / MXFP8 通用硬件边界 | `bf16_edge` / `mxfp8_e8m0_boundary` / `cancel_pair` | BF16 subnormal/RNE/大指数、E8M0 截断边界、大数抵消 |
