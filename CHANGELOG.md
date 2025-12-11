# Changelog - 2025-12-10

## 核心改进 (Core Improvements)

### 模型结构 (Model Architecture)
- **升级为 ResUNet**: 修改了 `model.py` 中的 `DoubleConv` 模块，引入了残差连接 (Residual Connection)。
  - 现在的卷积块结构为 `Input + Conv-BN-ReLU-Conv-BN`。
  - 增加了 1x1 卷积用于处理通道数不匹配的情况。
  - **目的**: 改善深层网络的梯度传递，防止梯度消失，并更好地保留图像的高频细节。

### 训练策略 (Training Strategy)
- **优化损失函数**: 在 `train.py` 中引入并使用了 `CharbonnierLoss` (平滑 L1 Loss) 替代原有的 `MSELoss`。
  - **目的**: 相比 MSE，L1 类损失对异常值更鲁棒，能生成边缘更清晰、模糊更少的图像。
- **学习率调度**: 引入了 `ReduceLROnPlateau` 调度器。
  - 当验证集 Loss 连续 5 个 epoch 不下降时，自动将学习率减半。
  - **目的**: 帮助模型在训练后期突破瓶颈，进一步收敛。
- **混合精度训练 (AMP)**: 实现了 `torch.amp.autocast` 和 `GradScaler`。
  - **目的**: 大幅降低显存占用，加速训练过程。

## Bug 修复与调整 (Fixes & Adjustments)

### 预测脚本 (`predict.py`)
- **修复图像伪影**: 在 `transforms.ToPILImage()` 之前增加了 `torch.clamp(output, 0, 1)`。
  - **原因**: 模型输出可能略微超出 [0, 1] 范围，导致转换图片时数值溢出（出现噪点或颜色反转）。

### 训练脚本 (`train.py`)
- **解决显存溢出 (OOM)**: 将默认 `batch_size` 从 4 调整为 2，以适应 ResBlock 带来的参数量增加。
- **API 兼容性**:
  - 修复了 `ReduceLROnPlateau` 报错（移除了不支持的 `verbose` 参数）。
  - 将过时的 `torch.cuda.amp` 调用更新为新的 `torch.amp` 标准。

## 临时文件
- 创建并删除了 `test_topil.py`，用于验证图像转换时的数值溢出问题。
