import argparse
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
import torchvision.models as models 
import os
import sys

# 添加日志模块
import logging
from datetime import datetime

def setup_logger(log_dir):
    """设置日志记录器"""
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建日志文件，以时间命名
    log_file = os.path.join(log_dir, f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log')
    
    # 配置日志
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file)
    file_handler.setLevel(logging.INFO)
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    
    # 格式器
    formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)
    
    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger, log_file

def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch CIFAR-10 Training')
    parser.add_argument('--data_root', default='./data/cifar10', help='数据集路径')
    parser.add_argument('--epochs', default=10, type=int, help='训练轮数')
    parser.add_argument('--batch_size', default=128, type=int, help='批量大小')
    parser.add_argument('--lr', default=0.1, type=float, help='学习率')
    parser.add_argument('--momentum', default=0.9, type=float, help='动量')
    parser.add_argument('--weight_decay', default=5e-4, type=float, help='权重衰减')
    parser.add_argument('--num_workers', default=4, type=int, help='数据加载线程数')
    parser.add_argument('--log_dir', default='./outputs/logs', help='日志目录')  # 修改为outputs/logs
    parser.add_argument('--checkpoint_dir', default='./outputs/checkpoints', help='检查点目录')  # 修改为outputs/checkpoints
    parser.add_argument('--resume', default='', help='恢复训练的检查点路径')
    return parser.parse_args()

def ensure_dir(dir_path):
    """确保目录存在，如果存在同名文件则删除"""
    if os.path.exists(dir_path) and not os.path.isdir(dir_path):
        os.remove(dir_path)
        print(f"[警告] 删除同名文件: {dir_path}")
    os.makedirs(dir_path, exist_ok=True)
    return dir_path

def evaluate(model, test_loader, device, criterion=None):
    """评估模型在测试集上的性能"""
    model.eval()
    test_loss = 0.0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            
            if criterion is not None:
                loss = criterion(outputs, labels)
                test_loss += loss.item()
            
            _, predicted = outputs.max(1)
            test_total += labels.size(0)
            test_correct += predicted.eq(labels).sum().item()
    
    test_acc = 100. * test_correct / test_total
    avg_loss = test_loss / len(test_loader) if criterion is not None else 0
    
    return avg_loss, test_acc

def main():
    args = parse_args()
    
    args.checkpoint_dir = ensure_dir(args.checkpoint_dir)
    args.log_dir = ensure_dir(args.log_dir)
    
    # 设置日志
    logger, log_file = setup_logger(args.log_dir)
    logger.info("=" * 50)
    logger.info("训练开始时间: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("参数配置:")
    for arg in vars(args):
        logger.info(f"  {arg}: {getattr(args, arg)}")
    logger.info("=" * 50)
    
    # 定义device变量
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    
    # 数据加载
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    # 确保数据目录存在
    os.makedirs(args.data_root, exist_ok=True)
    
    train_dataset = datasets.CIFAR10(
        root=args.data_root, train=True, download=True, transform=transform_train
    )
    test_dataset = datasets.CIFAR10(
        root=args.data_root, train=False, download=True, transform=transform_test
    )
    
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers
    )
    
    model = models.resnet18(pretrained=False)
    
    # 适配CIFAR-10（32x32小图像）
    model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()  
    
    model.fc = nn.Linear(512, 10)
    
    model = model.to(device)
    
    #损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), 
        lr=args.lr, 
        momentum=args.momentum, 
        weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1)
    
    #恢复训练逻辑
    start_epoch = 0
    best_acc = 0.0
    
    if args.resume and os.path.isfile(args.resume):
        logger.info(f"从检查点恢复: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_acc = checkpoint['best_acc']
        logger.info(f"恢复训练: epoch {start_epoch}, 最佳准确率: {best_acc:.2f}%")
    
    # ========== 训练循环 ==========
    logger.info("开始训练...")
    
    for epoch in range(start_epoch, args.epochs):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        epoch_start_time = time.time()
        
        for i, (images, labels) in enumerate(train_loader):
            # 将数据移动到设备上
            images, labels = images.to(device), labels.to(device)
            
            # 前向传播
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if (i + 1) % 100 == 0:
                logger.info(f'Epoch [{epoch+1}/{args.epochs}], Step [{i+1}/{len(train_loader)}], '
                           f'Loss: {loss.item():.4f}')
        
        # 计算训练准确率
        train_acc = 100. * train_correct / train_total
        avg_train_loss = train_loss / len(train_loader)
        
        # 在测试集上评估
        test_loss, test_acc = evaluate(model, test_loader, device, criterion)
        
        # 计算epoch时间
        epoch_time = time.time() - epoch_start_time
        
        # 记录epoch结果
        logger.info(f'Epoch [{epoch+1}/{args.epochs}] - 时间: {epoch_time:.2f}s')
        logger.info(f'  训练 Loss: {avg_train_loss:.4f}, Acc: {train_acc:.2f}%')
        logger.info(f'  测试 Loss: {test_loss:.4f}, Acc: {test_acc:.2f}%')
        logger.info(f'  学习率: {scheduler.get_last_lr()[0]:.6f}')
        
        # 调整学习率
        scheduler.step()
        
        # 保存最新模型
        latest_checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'train_acc': train_acc,
            'test_acc': test_acc,
            'best_acc': best_acc,
        }
        
        latest_path = os.path.join(args.checkpoint_dir, 'latest.pth')
        torch.save(latest_checkpoint, latest_path)
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            best_checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_acc': train_acc,
                'test_acc': test_acc,
                'best_acc': best_acc,
            }
            
            best_path = os.path.join(args.checkpoint_dir, 'best_model.pth')
            torch.save(best_checkpoint, best_path)
            logger.info(f'  发现新的最佳模型! 测试准确率: {test_acc:.2f}%，已保存到: {best_path}')
    
    # ========== 最终测试 ==========
    logger.info("训练完成!")
    logger.info("在完整测试集上进行最终评估...")
    
    final_loss, final_acc = evaluate(model, test_loader, device, criterion)
    logger.info(f"最终测试结果 - Loss: {final_loss:.4f}, Acc: {final_acc:.2f}%")
    logger.info(f"最佳测试准确率: {best_acc:.2f}%")
    
    # 保存最终模型
    final_checkpoint = {
        'epoch': args.epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'train_acc': train_acc,
        'test_acc': final_acc,
        'best_acc': best_acc,
    }
    
    final_path = os.path.join(args.checkpoint_dir, 'final_model.pth')
    torch.save(final_checkpoint, final_path)
    logger.info(f"最终模型已保存到: {final_path}")
    
    logger.info("=" * 50)
    logger.info("训练结束时间: %s", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("日志文件: %s", log_file)
    logger.info("=" * 50)

if __name__ == '__main__':
    main()