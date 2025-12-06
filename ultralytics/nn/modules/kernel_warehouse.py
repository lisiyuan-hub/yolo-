# kernel_warehouse.py
import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionModule(nn.Module):
    """
    根据输入特征动态生成注意力权重的模块。
    """
    def __init__(self, in_channels, num_kernels):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, max(in_channels // 4, 16)),
            nn.ReLU(),
            nn.Linear(max(in_channels // 4, 16), num_kernels),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        return self.fc(y)

class KernelWarehouseConv(nn.Module):
    """
    KernelWarehouse动态卷积模块的简化实现。
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, num_kernels=8):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.num_kernels = num_kernels
        
        # 定义共享的参数仓库
        # 每个基础核的形状为 (out_channels, in_channels, kernel_size, kernel_size)
        self.kernel_warehouse = nn.Parameter(
            torch.randn(num_kernels, out_channels, in_channels, kernel_size, kernel_size)
        )
        
        # 注意力机制，用于动态组合基础核
        self.attention = AttentionModule(in_channels, num_kernels)
        
        # 初始化权重
        nn.init.kaiming_normal_(self.kernel_warehouse, mode='fan_out', nonlinearity='relu')

    def forward(self, x):
        batch_size = x.size(0)
        
        # 1. 计算注意力权重 (batch_size, num_kernels)
        attention_weights = self.attention(x)
        
        # 2. 通过注意力权重组合基础核
        # 将注意力权重扩展为 (batch_size, num_kernels, 1, 1, 1, 1)
        weights = attention_weights.view(batch_size, self.num_kernels, 1, 1, 1, 1)
        
        # 将基础核扩展为 (1, num_kernels, out_channels, in_channels, kernel_size, kernel_size)
        kernels = self.kernel_warehouse.unsqueeze(0)
        
        # 加权平均得到动态核 (batch_size, out_channels, in_channels, kernel_size, kernel_size)
        dynamic_kernels = torch.sum(weights * kernels, dim=1)
        
        # 3. 对每个样本分别进行卷积操作
        outputs = []
        for i in range(batch_size):
            out = F.conv2d(
                x[i:i+1],  # 当前样本 (1, in_channels, H, W)
                dynamic_kernels[i],  # 对应的动态核 (out_channels, in_channels, kernel_size, kernel_size)
                stride=self.stride,
                padding=self.padding
            )
            outputs.append(out)
        
        return torch.cat(outputs, dim=0)

if __name__ == '__main__':
    # 简单测试
    kw_conv = KernelWarehouseConv(in_channels=32, out_channels=64, kernel_size=3, padding=1, num_kernels=4)
    print("KernelWarehouseConv layer created:")
    print(kw_conv)
    
    # 测试前向传播
    input_tensor = torch.randn(2, 32, 16, 16)  # (batch_size, channels, height, width)
    print(f"\nInput tensor shape: {input_tensor.shape}")
    
    output_tensor = kw_conv(input_tensor)
    print(f"Output tensor shape: {output_tensor.shape}")
    
    print("\nTest completed successfully!")