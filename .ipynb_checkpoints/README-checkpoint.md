# ResNet-18 CIFAR-10 图像分类项目

## 性能指标
- 最佳测试准确率：94.14%
- 最终测试准确率：94.12%
- 训练时间：约30分钟（100 epochs on RTX 4090）

## 使用方法
1. 安装依赖：`pip install -r requirements.txt`
2. 训练模型：`python train.py --epochs 100`
3. 验证模型：`python val.py --checkpoint outputs/checkpoints/best_model.pth`