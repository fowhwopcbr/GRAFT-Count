# 数据格式

项目读取本地数据，不下载数据集。输入 RGB 范围为 [0,1]，空间尺寸为 32 的倍数；同一 clip 的裁剪、翻转和可选光度变化同步进行。

## Mall

```text
MALL/
  train_data/1/
    0001.jpg
    0001.h5                 # 可选，同名密度标签
    gt_points/0001.npy      # 有限 Nx2 点坐标
  test_data/2/
    0801.jpg
    gt_points/0801.npy
```

默认训练 1–800，测试 801–2000；Mall ROI 为整图。显式启用 `--mall-holdout-validation` 后训练 1–718，719–720 隔离，721–800 用于验证，测试仍为 801–2000。

## Bus

```text
BUS/
  bus_roi.npy
  train/
    images/bus_00001.jpg
    ground_truth/GT_IMG_00001.mat
    ground_truth/bus_00001.h5   # 可选
  test/
    images/bus_00001.jpg
    ground_truth/GT_IMG_00001.mat
```

文件编号须匹配；MAT 标签读取 `image_info.location` 与 `image_info.number`。训练目录排序后最后 `ceil(15% × N)` 帧用于验证，两段之间保留 6 帧隔离。测试来自独立 test 目录。

## 密度和人数口径

优先读取已有 H5 密度；缺失时使用现有 sigma=8 高斯生成规则，保留边界截断，不重新归一化。密度采用既有 bicubic 缩放和面积补偿，ROI 采用既有连续缩放。训练人数来自裁剪后标签积分；评估人数来自原分辨率密度与 ROI 的积分，因此不擅自替换为整数点数。

输出为 stride-8 人数质量。模型的原始密度允许有符号值；外部仅乘一次 ROI，之后积分。评估和预测必须保留背景校准时的整帧坐标及输出尺寸，不能把位置基数直接套到新裁剪。
