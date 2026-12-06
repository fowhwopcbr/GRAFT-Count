# 保留的实现来源

- `models/backbone.py` 的 ConvNeXt、Block、LayerNorm，以及 RGB 特征提取结构，来自现有项目使用的 CCINet / ConvNeXt 实现。原有 ConvNeXt 许可证文本保留于 `ConvNeXt-LICENSE.txt`。
- `models/decoder.py` 的上采样、融合与密度头骨架沿用现有 CCINet 解码器，GRAFT-Count 的分支尺度处理和末端幅度控制保留在同一实现中。
- `chf.py` 保留现有 SR 参考中的活跃特征函数距离实现，`losses.py` 保留其缓存、输入隔离和 FP32 调用约定。
