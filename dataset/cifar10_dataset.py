#导入必要的库
import os
from PIL import Image
import torch
from torch.utils.data import Dataset,DataLoader
import torchvision.transforms as transforms
import torchvision

#归一化
class CIFAR10Dataset: 
    def __init__(self,root_dir='./data',train=True,download=True):
        self.root_dir=root_dir
        self.train=train
        self.download=download
        #CIFAR-10数据会下载到 `root_dir` 下。
        #train (bool): 为True则创建训练集，False创建测试集。
        #download (bool): 如果为True，且数据不在 `root_dir` 中，则从网络下载。

        #训练
        if self.train:
            #对于训练集的处理是：填充+随机裁剪+随机水平翻转+归一化
            self.transform=transforms.Compose([
                transforms.RandomCrop(32,padding=4),#四周填充4个像素，再随机裁剪成32*32
                transforms.RandomHorizontalFlip(p=0.5),#以0.5的概率随机翻转
                transforms.Totensor(),#讲pil图像或numpy数组转换为Tensor，并缩放到【0，1】
                transforms.Normalize(
                    mean=[0.4914,0.4822,0.4465],
                    std=[0.2470,0.2435,0.2616]
                )
            ])
        else:
            #测试集：转化为tensor和归一化
            self.transform=transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.4914,0.4822,0.4465],
                    std=[0.2470,0.2435,0.2616]
                )
            ])

        self.dataset=torchvision.datasets.CIFAR10(
        root=self.root_dir,
        train=self.train,
        download=self.download,
        transform=self.transform
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self,idx):
        image,label=self.dataset[idx]
        image=self.transform(image)
        return image,label

if __name__ == '__main__':
    print("正在测试 CIFAR10Dataset 类...")

    #数据将下载到当前目录下的 `./data` 文件夹
    train_dataset = CIFAR10Dataset(root_dir='./data', train=True, download=True)
    print(f"训练集大小: {len(train_dataset)}")

    test_dataset = CIFAR10Dataset(root_dir='./data', train=False, download=True)
    print(f"测试集大小: {len(test_dataset)}")

    #尝试获取一个样本
    sample_image, sample_label = train_dataset[0]
    print(f"单个图像张量的形状: {sample_image.shape}") # 应为 torch.Size([3, 32, 32])
    print(f"对应的标签: {sample_label}")               # 应为 0-9 之间的整数
    print(f"图像张量数据类型: {sample_image.dtype}")
    print(f"图像像素值范围: [{sample_image.min():.3f}, {sample_image.max():.3f}]") # 归一化后，范围可能不是[0,1]

    #使用 DataLoader 进行批加载测试
    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=4,      # 用一个小批量测试
        shuffle=True,      # 训练时通常要打乱数据
        num_workers=0      # 在Windows或测试时，可先设为0避免多进程问题
    )

    print("\n测试 DataLoader:")
    for batch_idx, (images, labels) in enumerate(train_loader):
        print(f"  批次 {batch_idx}: 图像形状 {images.shape}, 标签形状 {labels.shape}")
        if batch_idx == 1: # 只看两个批次
            break

    print("\n数据集测试完成！")