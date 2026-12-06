# 结构与计算约定

## 整体流程

```mermaid
flowchart TD
  X[RGB clip B,T,3,H,W] --> R[RGBFeaturePyramid]
  X --> F[RegionalSpectrumEncoder: global + 16 local windows]
  X --> G[GaborRouter: center-frame query and frequency prior]
  R --> RT[BidirectionalTemporalReadout]
  F --> FT[Shared per-region temporal readout]
  RT --> A[RegionalSpectralFusion]
  FT --> A
  G --> A
  A --> V[Raw spectral readout]
  V --> C[Auxiliary density and characteristic conditioner]
  V --> M[Conditioned spectral readout]
  C --> M
  RT --> S[SpectralResidualGate: RGB identity + spectral residual]
  M --> S
  R --> D[DensityDecoder]
  S --> D
  V --> E[Four ROI log-RMS control features]
  RT --> E
  E --> D
  D --> B[ReliabilityGatedBackgroundCorrection]
  R --> B
  B --> Y[Center density B,1,H/8,W/8]
  Y --> I[Apply ROI once and integrate count]
```

模型模块只负责张量计算。训练流程由 `workflows.py` 组合，单轮执行由 `engine.py` 负责；校准与检查点是独立职责，不依赖命令行或导出脚本。

## 区域频谱与位置

1 张全图谱和 4×4 张局部谱共享内容编码器；局部窗面积为原图的 1/16。复谱实部、虚部与显式频带能量提供内容，位置单独保存在 `region_centers` 和 `region_half_sizes`，不拼入 Value。

两级频率网格为 16×16 和 8×8，共 4352 / 1088 个“区域×频率”key。区域之间使用共享的时序参数，但不混进同一状态。Gabor 的动态加权幅值同时供 Query 和频率先验，避免路由只影响其中一条路径。

## 评分与残差

```text
c = centered(raw_QK) / max(std_key(raw_QK), fixed_training_scale, 1e-6)
p = standardized(log(frequency_prior))
u = c + sqrt(gamma / (1 - gamma)) * p
logits = T * 2 * tanh(u / 2) + region_log_prior
readout = Value @ softmax(logits)
fused = RGB + value_scale * residual_gain * sigmoid(gate_logits) * readout
```

softcap 针对分数异常尾部；区域先验独立加入。零内容、零 region bias 时，全图与全部局部区域作为两组各占 50%，不把 1/17 当作设计目标。实际内容和学习到的 region bias 可以改变份额。

评分用的归一化不施加于实际频域 Value。通道条件器默认只提供均值保持的乘性增益，没有完整 FiLM 的加性项；CLI 中的 `film` 名称保留为已有实验开关。

## 时序与背景

双向中心状态使用共享对角动力学及中心残差，没有跨请求缓存。背景可靠性额外读取中心语义与
`(|S_t-S_prev| + |S_next-S_t|)/2`。先绝对值再平均，避免反向变化相消；其输入 detach，独立 BCE 只更新可靠性头。

背景基数不参与内容训练。每轮结束固定快照，使用至多 16 个训练中心整帧拟合有界候选，再按留一预测及重拟合检查选择收缩系数。推理只加载对应检查点保存的基数与参考 ROI。

## 代码身份

类名和源文件名已按职责整理，实例属性路径继续使用稳定的 `rgb`、`frequency`、`local`、`fusions`、`density`、`background` 等键，以保留检查点身份。ConvNeXt 中未参与密度前向的分类层仍保留，因为其构造和初始化影响原始随机数序列及权重键；它们不进入密度预测。
