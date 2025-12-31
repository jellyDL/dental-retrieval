"""
Dynamic Graph CNN for Learning on Point Clouds
Reference: https://arxiv.org/abs/1801.07829
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """
    计算K近邻
    Args:
        x: 点特征 [B, C, N]
        k: 近邻数量
    Returns:
        idx: 近邻索引 [B, N, k]
    """
    inner = -2 * torch.matmul(x.transpose(2, 1), x)  # [B, N, N]
    xx = torch.sum(x ** 2, dim=1, keepdim=True)  # [B, 1, N]
    pairwise_distance = -xx - inner - xx.transpose(2, 1)  # [B, N, N]
    
    idx = pairwise_distance.topk(k=k, dim=-1)[1]  # [B, N, k]
    return idx


def get_graph_feature(x: torch.Tensor, k: int = 20, idx: torch.Tensor = None, 
                      dim9: bool = False) -> torch.Tensor:
    """
    构建局部图并提取边特征
    Args:
        x: 输入特征 [B, C, N]
        k: 近邻数量
        idx: 预计算的近邻索引
        dim9: 是否使用9维输入(用于分割任务)
    Returns:
        feature: 边特征 [B, 2*C, N, k]
    """
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    
    if idx is None:
        if dim9:
            idx = knn(x[:, 6:], k=k)
        else:
            idx = knn(x, k=k)
    
    device = x.device
    
    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1) * num_points
    idx = idx + idx_base
    idx = idx.view(-1)
    
    _, num_dims, _ = x.size()
    
    x = x.transpose(2, 1).contiguous()  # [B, N, C]
    feature = x.view(batch_size * num_points, -1)[idx, :]  # [B*N*k, C]
    feature = feature.view(batch_size, num_points, k, num_dims)  # [B, N, k, C]
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)  # [B, N, k, C]
    
    # 边特征: [中心点特征, 邻居点与中心点特征差]
    feature = torch.cat((feature - x, x), dim=3).permute(0, 3, 1, 2).contiguous()
    
    return feature  # [B, 2*C, N, k]


class EdgeConv(nn.Module):
    """EdgeConv层"""
    
    def __init__(self, in_channels: int, out_channels: int, k: int = 20):
        super(EdgeConv, self).__init__()
        self.k = k
        
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels * 2, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.2)
        )

    def forward(self, x: torch.Tensor, idx: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            x: 输入特征 [B, C, N]
            idx: 预计算的近邻索引
        Returns:
            x: 输出特征 [B, out_channels, N]
        """
        x = get_graph_feature(x, k=self.k, idx=idx)  # [B, 2*C, N, k]
        x = self.conv(x)  # [B, out_channels, N, k]
        x = x.max(dim=-1, keepdim=False)[0]  # [B, out_channels, N]
        return x


class DGCNN(nn.Module):
    """DGCNN用于形状特征提取"""
    
    def __init__(self, num_classes: int = 40, embedding_dim: int = 512,
                 k: int = 20, emb_dims: int = 1024, dropout: float = 0.5):
        super(DGCNN, self).__init__()
        self.k = k
        self.emb_dims = emb_dims
        
        # EdgeConv layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 128, kernel_size=1, bias=False),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv4 = nn.Sequential(
            nn.Conv2d(128 * 2, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # 特征聚合
        self.conv5 = nn.Sequential(
            nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
            nn.BatchNorm1d(emb_dims),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # 特征映射
        self.linear1 = nn.Linear(emb_dims * 2, 512, bias=False)
        self.bn1 = nn.BatchNorm1d(512)
        self.dp1 = nn.Dropout(p=dropout)
        
        self.linear2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.dp2 = nn.Dropout(p=dropout)
        
        self.linear3 = nn.Linear(256, embedding_dim)
        
        # 分类头
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x: torch.Tensor, return_embedding: bool = True) -> torch.Tensor:
        """
        Args:
            x: 输入点云 [B, 3, N]
            return_embedding: 是否返回特征向量
        Returns:
            embedding: 特征向量 [B, embedding_dim]
        """
        batch_size = x.size(0)
        
        # EdgeConv Block 1
        x = get_graph_feature(x, k=self.k)  # [B, 6, N, k]
        x = self.conv1(x)  # [B, 64, N, k]
        x1 = x.max(dim=-1, keepdim=False)[0]  # [B, 64, N]
        
        # EdgeConv Block 2
        x = get_graph_feature(x1, k=self.k)  # [B, 128, N, k]
        x = self.conv2(x)  # [B, 64, N, k]
        x2 = x.max(dim=-1, keepdim=False)[0]  # [B, 64, N]
        
        # EdgeConv Block 3
        x = get_graph_feature(x2, k=self.k)  # [B, 128, N, k]
        x = self.conv3(x)  # [B, 128, N, k]
        x3 = x.max(dim=-1, keepdim=False)[0]  # [B, 128, N]
        
        # EdgeConv Block 4
        x = get_graph_feature(x3, k=self.k)  # [B, 256, N, k]
        x = self.conv4(x)  # [B, 256, N, k]
        x4 = x.max(dim=-1, keepdim=False)[0]  # [B, 256, N]
        
        # 特征拼接
        x = torch.cat((x1, x2, x3, x4), dim=1)  # [B, 512, N]
        x = self.conv5(x)  # [B, emb_dims, N]
        
        # 全局特征: 最大池化 + 平均池化
        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)  # [B, emb_dims]
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)  # [B, emb_dims]
        x = torch.cat((x1, x2), 1)  # [B, emb_dims*2]
        
        # 特征映射
        x = F.leaky_relu(self.bn1(self.linear1(x)), negative_slope=0.2)
        x = self.dp1(x)
        x = F.leaky_relu(self.bn2(self.linear2(x)), negative_slope=0.2)
        x = self.dp2(x)
        embedding = self.linear3(x)
        
        # L2归一化
        embedding = F.normalize(embedding, p=2, dim=1)
        
        if return_embedding:
            return embedding
        else:
            logits = self.classifier(embedding)
            return logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """仅获取特征向量"""
        return self.forward(x, return_embedding=True)


class DGCNNPart(nn.Module):
    """DGCNN用于部件分割(可用于局部特征提取)"""
    
    def __init__(self, num_parts: int = 50, k: int = 40):
        super(DGCNNPart, self).__init__()
        self.k = k
        
        # EdgeConv layers
        self.conv1 = nn.Sequential(
            nn.Conv2d(6, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(64 * 2, 64, kernel_size=1, bias=False),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # 特征聚合
        self.conv4 = nn.Sequential(
            nn.Conv1d(192, 1024, kernel_size=1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(negative_slope=0.2)
        )
        
        # 分割头
        self.conv5 = nn.Sequential(
            nn.Conv1d(1216, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv6 = nn.Sequential(
            nn.Conv1d(256, 256, kernel_size=1, bias=False),
            nn.BatchNorm1d(256),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv7 = nn.Sequential(
            nn.Conv1d(256, 128, kernel_size=1, bias=False),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(negative_slope=0.2)
        )
        self.conv8 = nn.Conv1d(128, num_parts, kernel_size=1, bias=False)
        self.dp = nn.Dropout(p=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.size(0)
        num_points = x.size(2)
        
        # EdgeConv layers
        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]
        
        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]
        
        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]
        
        x = torch.cat((x1, x2, x3), dim=1)
        x = self.conv4(x)
        
        x = x.max(dim=-1, keepdim=True)[0]
        x = x.repeat(1, 1, num_points)
        x = torch.cat((x, x1, x2, x3), dim=1)
        
        x = self.conv5(x)
        x = self.dp(x)
        x = self.conv6(x)
        x = self.dp(x)
        x = self.conv7(x)
        x = self.conv8(x)
        
        return x


if __name__ == "__main__":
    # 测试分类网络
    model = DGCNN(num_classes=40, embedding_dim=512, k=20)
    
    # 模拟输入: [batch_size, channels, num_points]
    x = torch.randn(4, 3, 2048)
    
    # 获取特征向量
    embedding = model(x, return_embedding=True)
    print(f"Embedding shape: {embedding.shape}")  # [4, 512]
    
    # 获取分类结果
    logits = model(x, return_embedding=False)
    print(f"Logits shape: {logits.shape}")  # [4, 40]
    
    # 模型参数量
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    
    # 测试分割网络
    seg_model = DGCNNPart(num_parts=50, k=40)
    seg_output = seg_model(x)
    print(f"Segmentation output shape: {seg_output.shape}")  # [4, 50, 2048]
