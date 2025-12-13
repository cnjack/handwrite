# 训练崩溃问题修复说明

## 🔍 问题诊断

你遇到的 **训练输出变黑** 问题是由多个因素共同导致的：

### 主要原因

1. **PerceptualLoss 数据归一化错误** ⚠️ 最严重
   - 问题：VGG16 预训练模型需要 ImageNet 归一化 (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
   - 原代码：直接将 [0, 1] 范围的图像送入 VGG16
   - 后果：感知损失计算完全错误，梯度方向错误，导致模型朝错误方向优化

2. **缺少梯度裁剪**
   - 问题：使用混合精度训练但没有梯度裁剪
   - 后果：梯度爆炸 → 权重更新过大 → 模型输出崩溃为全黑或全白

3. **学习率过大**
   - 问题：组合损失有多个加权项，总梯度较大
   - 原值：1e-4 可能过大
   - 症状：loss 突然稳定在固定值（如图中的 1.789）

4. **数值不稳定**
   - SSIMLoss / EdgeLoss 可能产生 NaN
   - 混合精度训练对数值精度要求高

---

## ✅ 已修复的问题

### 1. PerceptualLoss ImageNet 归一化
```python
# 添加了归一化层
self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

def normalize(self, x):
    return (x - self.mean) / self.std
```

### 2. 梯度裁剪
```python
# 在反向传播后添加
scaler.unscale_(optimizer)
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```

### 3. 降低学习率
- 从 `1e-4` 降低到 `5e-5`（更保守）

### 4. 数值稳定性改进
- **SSIMLoss**: 添加 `torch.clamp(ssim_map, -1, 1)`
- **EdgeLoss**: `sqrt(x + 1e-6)` 避免 sqrt(0)
- **所有损失**: 添加 dtype 和 device 同步检查

### 5. NaN 检测和跳过
```python
if torch.isnan(loss):
    print(f"\nWarning: NaN loss detected at step {global_step}, skipping batch")
    optimizer.zero_grad()
    continue
```

### 6. 监控改进
- 添加预测输出范围监控 `pred_range=[min,max]`
- 添加学习率显示 `lr=5e-05`
- 每 100 步检查输出是否异常

---

## 🚀 推荐的训练配置

### 基础训练（保守）
```bash
python train.py \
    --epochs 200 \
    --batch_size 4 \
    --lr 5e-5 \
    --img_size 1024 \
    --loss combined \
    --loss-preset conservative
```

### 标准训练（推荐）
```bash
python train.py \
    --epochs 200 \
    --batch_size 4 \
    --lr 5e-5 \
    --loss combined \
    --loss-preset balanced
```

### 如果仍然不稳定，尝试：
1. **使用更简单的损失函数**
   ```bash
   python train.py --loss charbonnier --lr 1e-4
   ```

2. **进一步降低学习率**
   ```bash
   python train.py --lr 2e-5
   ```

3. **减小 batch_size**（如果显存足够，不建议）
   ```bash
   python train.py --batch_size 2
   ```

---

## 📊 训练监控指标

### 正常训练的特征
✅ Loss 平滑下降（允许小幅波动）
✅ `pred_range` 在 [0.0, 1.0] 范围内
✅ 各损失分量 (char, perc, ssim, edge) 都在合理范围
✅ TensorBoard 中 masks/pred 有清晰内容

### 异常训练的特征
❌ Loss 突然固定不变（如 1.789）
❌ `pred_range` 变成 [0.0, 0.0] 或 [1.0, 1.0]（全黑或全白）
❌ 出现 NaN loss 警告
❌ TensorBoard 中 masks/pred 变成纯黑或纯白

---

## 🔧 调试建议

### 1. 查看 TensorBoard
```bash
tensorboard --logdir=runs
```
重点关注：
- Loss/train 曲线是否平滑
- Loss/train_perc 是否异常（如果过大说明 VGG 问题）
- masks/pred 的可视化效果

### 2. 检查预测输出范围
训练时观察终端输出：
```
loss: 1.8234, lr: 5e-05, pred_range: [0.02,0.98] ✅ 正常
loss: 1.7892, lr: 5e-05, pred_range: [0.00,0.00] ❌ 崩溃
```

### 3. 使用简单损失函数测试
如果 combined loss 不稳定，先用 charbonnier 验证数据和模型是否正常：
```bash
python train.py --loss charbonnier --lr 1e-4 --epochs 50
```

### 4. 检查数据
```python
# 快速检查数据加载是否正常
from dataset import HandwriteDataset
ds = HandwriteDataset('data/train', 'data/train_label')
img, label = ds[0]
print(f"Image range: [{img.min()}, {img.max()}]")  # 应该是 [0, 1]
print(f"Label range: [{label.min()}, {label.max()}]")  # 应该是 [0, 1]
```

---

## 📝 其他改进

1. **优化器添加 weight_decay**: `weight_decay=1e-5` 防止过拟合
2. **Scheduler 添加 verbose**: 学习率变化时会打印信息
3. **更好的进度条**: 显示所有关键指标

---

## ⚠️ 注意事项

1. **删除旧的 checkpoint**：修复后最好重新训练，避免加载已崩溃的模型
   ```bash
   rm -rf checkpoints/* runs/*
   ```

2. **GPU 显存不足**：如果 batch_size=4 显存不够，可降到 2，但建议保持至少 2

3. **多 GPU 训练**：DataParallel 会自动检测，无需修改代码

4. **预训练权重下载**：首次运行会自动下载 VGG16 权重（~500MB），需要网络连接

---

## 🎯 预期结果

修复后，你应该看到：
- Loss 从 ~2.0 逐渐下降到 ~0.3-0.5（取决于数据质量）
- masks/pred 从模糊逐渐变清晰
- 不再出现全黑输出
- 训练稳定，无 NaN 警告

如果还有问题，请检查：
1. 数据是否正确（输入有手写，标签无手写）
2. 数据量是否足够（建议 >100 对图像）
3. 图像质量是否一致
