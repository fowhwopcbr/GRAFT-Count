# 本地预训练权重

默认训练路径是本目录下的 `convnext_tiny_22k_224.pth`。本地工作副本保留现有文件；`.gitignore` 会排除权重二进制，源码分发包也不包含它。

在另一台机器上，请自行放置已有 ConvNeXt-T ImageNet-22K 权重，或使用 `--backbone-weights /absolute/path/to/weights.pth` 指定文件。加载会核对实际结构，缺失文件会明确报错，不会静默改成随机初始化。

直接调用 `GRAFTCount(backbone_weights=None)` 明确表示随机初始化，只用于相应研究设置或合成检查。
