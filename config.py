import argparse

def get_config():
    """
    使用argparse包来管理所有超参数和设置。
    """
    parser = argparse.ArgumentParser(description='PyTorch ResNet Training')
    #数据
    parser.add_argument('--data_path', default='./data', type=str, help='数据集路径')
    parser.add_argument('--batch_size', default=32, type=int, help='每个批次的图像数量')
    parser.add_argument('--num_workers', default=4, type=int, help='数据加载的线程数')
    
    #模型
    parser.add_argument('--model_name', default='resnet18', type=str, help='模型名称: resnet18, resnet34等')
    parser.add_argument('--num_classes', default=10, type=int, help='分类的类别数 (CIFAR-10就是10)')
    
    #训练
    parser.add_argument('--epochs', default=50, type=int, help='总共训练的轮数')
    parser.add_argument('--lr', default=0.001, type=float, help='初始学习率')
    parser.add_argument('--momentum', default=0.9, type=float, help='优化器动量')
    parser.add_argument('--weight_decay', default=1e-4, type=float, help='权重衰减')
    
    #系统
    parser.add_argument('--device', default='cuda', type=str, help='使用cuda(gpu)还是cpu')
    parser.add_argument('--save_dir', default='./checkpoints', type=str, help='模型保存路径')
    parser.add_argument('--log_interval', default=100, type=int, help='每多少批次打印一次日志')

    args = parser.parse_args()
    return args

#测试：在命令行运行 `python config.py` 不会有反应，但运行 `python config.py --help` 会显示所有可配置项。
if __name__ == '__main__':
    config = get_config()
    print("配置加载成功！")
    print(f"批大小: {config.batch_size}, 学习率: {config.lr}")