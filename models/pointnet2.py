"""
PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space
Reference: https://arxiv.org/abs/1706.02413
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple
import numpy as np


def farthest_point_sample(xyz: torch.Tensor, npoint: int) -> torch.Tensor:
    """
    最远点采样算法
    Args:
        xyz: 点云坐标 [B, N, 3]
        npoint: 采样点数
    Returns:
        centroids: 采样点索引 [B, npoint]
    """
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(B, npoint, dtype=torch.long).to(device)
    distance = torch.ones(B, N).to(device) * 1e10
    farthest = torch.randint(0, N, (B,), dtype=torch.long).to(device)
    batch_indices = torch.arange(B, dtype=torch.long).to(device)
    
    for i in range(npoint):
        centroids[:, i] = farthest
        centroid = xyz[batch_indices, farthest, :].view(B, 1, 3)
        dist = torch.sum((xyz - centroid) ** 2, -1)
        mask = dist < distance
        distance[mask] = dist[mask]
        farthest = torch.max(distance, -1)[1]
    
    return centroids


def index_points(points: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    """
    根据索引获取点
    Args:
        points: 输入点 [B, N, C]
        idx: 索引 [B, S] 或 [B, S, K]
    Returns:
        indexed_points: [B, S, C] 或 [B, S, K, C]
    """
    device = points.device
    B = points.shape[0]
    view_shape = list(idx.shape)
    view_shape[1:] = [1] * (len(view_shape) - 1)
    repeat_shape = list(idx.shape)
    repeat_shape[0] = 1
    batch_indices = torch.arange(B, dtype=torch.long).to(device).view(view_shape).repeat(repeat_shape)
    new_points = points[batch_indices, idx, :]
    return new_points


def query_ball_point(radius: float, nsample: int, xyz: torch.Tensor, 
                     new_xyz: torch.Tensor) -> torch.Tensor:
    """
    球查询: 在半径内查找K个最近邻
    Args:
        radius: 查询半径
        nsample: 采样数量
        xyz: 所有点 [B, N, 3]
        new_xyz: 查询点 [B, S, 3]
    Returns:
        group_idx: 邻居点索引 [B, S, nsample]
    """
    device = xyz.device
    B, N, C = xyz.shape
    _, S, _ = new_xyz.shape
    
    group_idx = torch.arange(N, dtype=torch.long).to(device).view(1, 1, N).repeat([B, S, 1])
    sqrdists = square_distance(new_xyz, xyz)
    group_idx[sqrdists > radius ** 2] = N
    group_idx = group_idx.sort(dim=-1)[0][:, :, :nsample]
    group_first = group_idx[:, :, 0].view(B, S, 1).repeat([1, 1, nsample])
    mask = group_idx == N
    group_idx[mask] = group_first[mask]
    
    return group_idx


def square_distance(src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """
    计算两个点集之间的欧氏距离平方
    Args:
        src: 源点 [B, N, C]
        dst: 目标点 [B, M, C]
    Returns:
        dist: 距离矩阵 [B, N, M]
    """
    B, N, _ = src.shape
    _, M, _ = dst.shape
    dist = -2 * torch.matmul(src, dst.permute(0, 2, 1))
    dist += torch.sum(src ** 2, -1).view(B, N, 1)
    dist += torch.sum(dst ** 2, -1).view(B, 1, M)
    return dist


def knn(x: torch.Tensor, k: int) -> torch.Tensor:
    """K最近邻"""
    inner = -2 * torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x ** 2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
    idx = pairwise_distance.topk(k=k, dim=-1)[1]
    return idx


class PointNetSetAbstraction(nn.Module):
    """PointNet++ Set Abstraction层 (Single-Scale Grouping)"""
    
    def __init__(self, npoint: int, radius: float, nsample: int, 
                 in_channel: int, mlp: List[int], group_all: bool = False):
        super(PointNetSetAbstraction, self).__init__()
        self.npoint = npoint
        self.radius = radius
        self.nsample = nsample
        self.group_all = group_all
        
        self.mlp_convs = nn.ModuleList()
        self.mlp_bns = nn.ModuleList()
        last_channel = in_channel
        for out_channel in mlp:
            self.mlp_convs.append(nn.Conv2d(last_channel, out_channel, 1))
            self.mlp_bns.append(nn.BatchNorm2d(out_channel))
            last_channel = out_channel

    def forward(self, xyz: torch.Tensor, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            xyz: 点坐标 [B, C, N]
            points: 点特征 [B, D, N]
        Returns:
            new_xyz: 采样点坐标 [B, C, S]
            new_points: 采样点特征 [B, D', S]
        """
        xyz = xyz.permute(0, 2, 1)  # [B, N, C]
        if points is not None:
            points = points.permute(0, 2, 1)  # [B, N, D]

        if self.group_all:
            new_xyz, new_points = self.sample_and_group_all(xyz, points)
        else:
            new_xyz, new_points = self.sample_and_group(
                self.npoint, self.radius, self.nsample, xyz, points
            )
        
        # new_points: [B, npoint, nsample, C+D]
        new_points = new_points.permute(0, 3, 2, 1)  # [B, C+D, nsample, npoint]
        
        for i, conv in enumerate(self.mlp_convs):
            bn = self.mlp_bns[i]
            new_points = F.relu(bn(conv(new_points)))
        
        new_points = torch.max(new_points, 2)[0]  # [B, D', npoint]
        new_xyz = new_xyz.permute(0, 2, 1)  # [B, C, npoint]
        
        return new_xyz, new_points

    def sample_and_group(self, npoint: int, radius: float, nsample: int,
                         xyz: torch.Tensor, points: torch.Tensor):
        """采样和分组"""
        B, N, C = xyz.shape
        S = npoint
        
        fps_idx = farthest_point_sample(xyz, npoint)  # [B, npoint]
        new_xyz = index_points(xyz, fps_idx)  # [B, npoint, C]
        idx = query_ball_point(radius, nsample, xyz, new_xyz)  # [B, npoint, nsample]
        grouped_xyz = index_points(xyz, idx)  # [B, npoint, nsample, C]
        grouped_xyz_norm = grouped_xyz - new_xyz.view(B, S, 1, C)  # 相对坐标
        
        if points is not None:
            grouped_points = index_points(points, idx)
            new_points = torch.cat([grouped_xyz_norm, grouped_points], dim=-1)
        else:
            new_points = grouped_xyz_norm
        
        return new_xyz, new_points

    def sample_and_group_all(self, xyz: torch.Tensor, points: torch.Tensor):
        """将所有点作为一个组"""
        device = xyz.device
        B, N, C = xyz.shape
        new_xyz = torch.zeros(B, 1, C).to(device)
        grouped_xyz = xyz.view(B, 1, N, C)
        
        if points is not None:
            new_points = torch.cat([grouped_xyz, points.view(B, 1, N, -1)], dim=-1)
        else:
            new_points = grouped_xyz
        
        return new_xyz, new_points


class PointNetSetAbstractionMsg(nn.Module):
    """PointNet++ Set Abstraction层 (Multi-Scale Grouping)"""
    
    def __init__(self, npoint: int, radius_list: List[float], 
                 nsample_list: List[int], in_channel: int, 
                 mlp_list: List[List[int]]):
        super(PointNetSetAbstractionMsg, self).__init__()
        self.npoint = npoint
        self.radius_list = radius_list
        self.nsample_list = nsample_list
        
        self.conv_blocks = nn.ModuleList()
        self.bn_blocks = nn.ModuleList()
        
        for i in range(len(mlp_list)):
            convs = nn.ModuleList()
            bns = nn.ModuleList()
            last_channel = in_channel + 3
            for out_channel in mlp_list[i]:
                convs.append(nn.Conv2d(last_channel, out_channel, 1))
                bns.append(nn.BatchNorm2d(out_channel))
                last_channel = out_channel
            self.conv_blocks.append(convs)
            self.bn_blocks.append(bns)

    def forward(self, xyz: torch.Tensor, points: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xyz = xyz.permute(0, 2, 1)
        if points is not None:
            points = points.permute(0, 2, 1)

        B, N, C = xyz.shape
        S = self.npoint
        
        new_xyz = index_points(xyz, farthest_point_sample(xyz, S))
        new_points_list = []
        
        for i, radius in enumerate(self.radius_list):
            K = self.nsample_list[i]
            group_idx = query_ball_point(radius, K, xyz, new_xyz)
            grouped_xyz = index_points(xyz, group_idx)
            grouped_xyz -= new_xyz.view(B, S, 1, C)
            
            if points is not None:
                grouped_points = index_points(points, group_idx)
                grouped_points = torch.cat([grouped_points, grouped_xyz], dim=-1)
            else:
                grouped_points = grouped_xyz
            
            grouped_points = grouped_points.permute(0, 3, 2, 1)
            
            for j in range(len(self.conv_blocks[i])):
                conv = self.conv_blocks[i][j]
                bn = self.bn_blocks[i][j]
                grouped_points = F.relu(bn(conv(grouped_points)))
            
            new_points = torch.max(grouped_points, 2)[0]
            new_points_list.append(new_points)
        
        new_xyz = new_xyz.permute(0, 2, 1)
        new_points_concat = torch.cat(new_points_list, dim=1)
        
        return new_xyz, new_points_concat


class PointNet2(nn.Module):
    """PointNet++用于形状特征提取"""
    
    def __init__(self, num_classes: int = 40, embedding_dim: int = 512,
                 use_normals: bool = True, use_msg: bool = True):
        super(PointNet2, self).__init__()
        self.use_normals = use_normals
        self.use_msg = use_msg
        in_channel = 6 if use_normals else 3
        
        if use_msg:
            # Multi-Scale Grouping
            self.sa1 = PointNetSetAbstractionMsg(
                512, [0.1, 0.2, 0.4], [16, 32, 128],
                in_channel, [[32, 32, 64], [64, 64, 128], [64, 96, 128]]
            )
            self.sa2 = PointNetSetAbstractionMsg(
                128, [0.2, 0.4, 0.8], [32, 64, 128],
                320, [[64, 64, 128], [128, 128, 256], [128, 128, 256]]
            )
            self.sa3 = PointNetSetAbstraction(
                None, None, None, 640 + 3, [256, 512, 1024], True
            )
        else:
            # Single-Scale Grouping
            self.sa1 = PointNetSetAbstraction(
                512, 0.2, 32, in_channel + 3, [64, 64, 128], False
            )
            self.sa2 = PointNetSetAbstraction(
                128, 0.4, 64, 128 + 3, [128, 128, 256], False
            )
            self.sa3 = PointNetSetAbstraction(
                None, None, None, 256 + 3, [256, 512, 1024], True
            )
        
        # 特征映射层
        self.fc1 = nn.Linear(1024, 512)
        self.bn1 = nn.BatchNorm1d(512)
        self.drop1 = nn.Dropout(0.4)
        self.fc2 = nn.Linear(512, 256)
        self.bn2 = nn.BatchNorm1d(256)
        self.drop2 = nn.Dropout(0.4)
        self.fc3 = nn.Linear(256, embedding_dim)
        
        # 分类头
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, xyz: torch.Tensor, return_embedding: bool = True):
        """
        Args:
            xyz: 输入点云 [B, C, N]
            return_embedding: 是否返回特征向量
        Returns:
            embedding: 特征向量 [B, embedding_dim]
        """
        B, C, N = xyz.shape
        
        if self.use_normals:
            norm = xyz[:, 3:, :]
            xyz = xyz[:, :3, :]
        else:
            norm = None
        
        # Set Abstraction
        l1_xyz, l1_points = self.sa1(xyz, norm)
        l2_xyz, l2_points = self.sa2(l1_xyz, l1_points)
        l3_xyz, l3_points = self.sa3(l2_xyz, l2_points)
        
        # 全局特征
        x = l3_points.view(B, 1024)
        
        # 特征映射
        x = self.drop1(F.relu(self.bn1(self.fc1(x))))
        x = self.drop2(F.relu(self.bn2(self.fc2(x))))
        embedding = self.fc3(x)
        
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


if __name__ == "__main__":
    # 测试代码
    model = PointNet2(num_classes=40, embedding_dim=512, use_normals=False, use_msg=True)
    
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
