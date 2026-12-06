# GRAFT-Count

**Gabor-Routed Attention for Frequency–Temporal Crowd Counting**

GRAFT-Count 是一个实验室阶段的视频人群计数模型：RGB 提供空间内容，Gabor 引导全图与区域频谱的读取，双向时序状态汇集相邻帧信息，最终输出中心帧的密度图。当前软件版本为 **1.0.0**，尚无正式论文或这一版的新训练成绩。

本次整理保留原实验的计算、初始化、参数键、数据处理和选模规则。软件版本与数值协议分别管理；检查点中的 `gabor-chf-24` 是保留的数值协议标识，不代表可以加载更早实验的权重。

## 安装

Python 3.10 或更新版本。先按机器环境安装匹配的 PyTorch / torchvision，再安装项目：

```bash
python -m pip install -e .
```

默认训练使用本地 `weights/convnext_tiny_22k_224.pth`。权重和数据不进入 Git；也可通过 `--backbone-weights` 指定已有文件，见 [权重说明](weights/README.md)。

## 模型接口

```python
import torch
from graftcount import GRAFTCount

model = GRAFTCount(backbone_weights=None).eval()
clip = torch.rand(1, 3, 3, 64, 96)  # B,T,C,H,W；RGB in [0,1]
with torch.no_grad():
    density = model(clip)          # [1,1,8,12]；每格是人数质量
    count = density.sum()
```

模型直接构造用于研究和诊断；正式训练入口还会执行训练来源的参考校准。输入高宽须为 32 的倍数，T 为奇数；推理时使用与检查点一致的时间窗口和场景坐标。

## 训练、评估与预测

以下四级 RGB 示例保留当前实验使用的 3/3/9/3 深度。CLI 默认仍为三级 RGB、第三级 3 个 block；参数差异必须作为实验条件记录。

```bash
graftcount train --dataset mall --data /path/to/MALL --out runs/mall \
  --epochs 60 --batch-size 2 --backbone-levels 4 --stage2-blocks 9

graftcount eval --dataset mall --data /path/to/MALL \
  --checkpoint runs/mall/best.pt --split test --csv outputs/mall.csv

graftcount predict --checkpoint runs/mall/best.pt \
  --frames frame_001.jpg frame_002.jpg frame_003.jpg \
  --full-frame --out outputs/density.npy
```

也支持 `python -m graftcount` 和 `python run.py`。所有命令可用 `--help` 查看。训练要求新输出目录，不提供续训；`smoke` 会读取指定数据，在临时模型上执行一个优化步和保存/重载检查，不能视为完整精度实验。

**Mall 默认按测试集选择 best**：训练帧 1–800，测试帧 801–2000，以 `2×RMSE+MAE` 逐轮选模。需要验证选模时显式启用 `--mall-holdout-validation`。Bus 使用训练序列内的验证段选模。标准 GAME 为每图区域绝对误差求和再跨图平均。完整约定见 [实验协议](docs/experiments.md) 与 [数据格式](docs/data.md)。

## 分析与诊断

```bash
graftcount-analyze --run runs/mall --data /path/to/MALL --dataset mall \
  --out analysis/mall --last --device cpu --workers 0

graftcount-export --help
graftcount-profile --help
```

分析入口生成逐轮、逐帧、模块统计及图表；诊断入口导出中间表示和有标签的前向干预；性能入口只测随机张量上的运行成本。各自的结果边界见命令帮助和 [实验协议](docs/experiments.md)。

## 代码结构与命名

| 模块 | 职责 |
|---|---|
| `GRAFTCount` | 组合模型与输入契约 |
| `RGBFeaturePyramid` | ConvNeXt 多尺度 RGB 特征 |
| `RegionalSpectrumEncoder` | 全图及 16 个区域的复频谱与频带能量 |
| `GaborRouter` | 逐位置 Gabor 路由；同时供 Query 和频率先验 |
| `BidirectionalTemporalReadout` | 两向共享动力学的中心帧时序读出 |
| `RegionalSpectralFusion` | 内容、频率及区域位置评分与频谱读取 |
| `SpectralResidualGate` | RGB 恒等路径上的保幅度频域残差 |
| `DensityCharacteristicConditioner` | 密度特征函数驱动的通道增益或门控偏置 |
| `DensityDecoder` | 密度解码与末端幅度控制 |
| `ReliabilityGatedBackgroundCorrection` | 独立可靠性与场景背景基数修正 |
| `CountingObjective` | 密度、人数、ChF 目标及有界权重 |

`models/` 只包含模型计算；`calibration.py` 管理训练来源参考；`engine.py` 执行一轮；`checkpoints.py` 管理身份和保存；`workflows.py` 组合训练/评估/推理；`diagnostics/` 不再是训练核心的外部脚本依赖。详见 [结构与流程](docs/architecture.md)。

## 检查

```bash
python -m unittest discover -s tests -v
python -m black --check graftcount tests run.py
python -m isort --check-only graftcount tests run.py
python -m pyflakes graftcount tests run.py
```

回归检查使用临时合成数据，不下载数据或启动正式训练。原项目中的实验结果、备份、缓存与历史回退工具没有迁入这个源码仓库。整理验收见 [验证记录](docs/validation.md)，保留的实现来源见 [第三方说明](third_party/README.md)。
