import sys
import os


current_dir = os.path.dirname(os.path.abspath(__file__))

project_root = current_dir

sys.path.insert(0, project_root)

from models.resnet import resnet18
import argparse
import torch
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from models.resnet import resnet18
from utils.metrics import accuracy

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default='./outputs/checkpoints/best_model.pth', help='模型权重路径')
    parser.add_argument('--data_root', default='./data/cifar10', help='数据集路径')
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 数据加载 (与训练时验证集相同)
    mean = (0.4914, 0.4822, 0.4465)
    std = (0.2023, 0.1994, 0.2010)
    val_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    val_dataset = datasets.CIFAR10(root=args.data_root, train=False,
                                   download=False, transform=val_transform)
    val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=4)

    # 加载模型
    model = resnet18(num_classes=10).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"加载模型权重来自: {args.checkpoint} (epoch {checkpoint['epoch']})")

    # 评估
    model.eval()
    total_acc = 0.0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            total_acc += accuracy(outputs, labels)

    final_acc = total_acc / len(val_loader)
    print(f'测试集准确率: {final_acc:.2f}%')

if __name__ == '__main__':
    main()