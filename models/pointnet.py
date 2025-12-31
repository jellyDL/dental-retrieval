"""
PointNet: Deep Learning on Point Sets for 3D Classification and Segmentation
Reference: https://arxiv.org/abs/1612.00593
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TNet(nn.Module):
    """空间变换网络 (Spatial Transformer Network)"""
    
    def __init__(self, k=3):
        super(TNet, self).__init__()
        self.k = k
        
        # 共享MLP
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)
        
        # 全连接层
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)
        
        # BatchNorm
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)
        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):
        batch_size = x.size(0)
        
        # 共享MLP
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        
        # 全局最大池化
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        
        # 全连接层
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))
        x = self.fc3(x)
        
        # 添加单位矩阵
        iden = torch.eye(self.k, requires_grad=True).flatten()
        iden = iden.view(1, self.k * self.k).repeat(batch_size, 1)
        if x.is_cuda:
            iden = iden.cuda()
        x = x + iden
        x = x.view(-1, self.k, self.k)
        
        return x


class PointNetEncoder(nn.Module):
    """PointNet特征编码器"""
    
    def __init__(self, global_feat=True, feature_transform=True, input_dim=3):
        super(PointNetEncoder, self).__init__()
        self.global_feat = global_feat
        self.feature_transform = feature_transform
        
        # 输入空间变换
        self.stn = TNet(k=input_dim)
        
        # 第一组MLP
        self.conv1 = nn.Conv1d(input_dim, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)
        
        # 特征空间变换
        if self.feature_transform:
            self.fstn = TNet(k=64)
        
        # 第二组MLP
        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, 1024, 1)
        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)

    def forward(self, x):
        n_pts = x.size(2)
        
        # 输入变换
        trans = self.stn(x)
        x = x.transpose(2, 1)
        x = torch.bmm(x, trans)
        x = x.transpose(2, 1)
        
        # MLP(64, 64)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        
        # 特征变换
        if self.feature_transform:
            trans_feat = self.fstn(x)
            x = x.transpose(2, 1)
            x = torch.bmm(x, trans_feat)
            x = x.transpose(2, 1)
        else:
            trans_feat = None
        
        pointfeat = x
        
        # MLP(64, 128, 1024)
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = self.bn5(self.conv5(x))
        
        # 全局最大池化
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        
        if self.global_feat:
            return x, trans, trans_feat
        else:
            # 拼接点特征和全局特征
            x = x.view(-1, 1024, 1).repeat(1, 1, n_pts)
            return torch.cat([x, pointfeat], 1), trans, trans_feat


class PointNet(nn.Module):
    """PointNet用于形状特征提取"""
    
    def __init__(self, num_classes=40, feature_transform=True, 
                 embedding_dim=512, input_dim=3):
        super(PointNet, self).__init__()
        self.feature_transform = feature_transform
        self.embedding_dim = embedding_dim
        
        # 编码器
        self.encoder = PointNetEncoder(
            global_feat=True, 
            feature_transform=feature_transform,
            input_dim=input_dim
        )
        
        # 特征映射层
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, embedding_dim)
        
        self.dropout = nn.Dropout(p=0.4)
        self.bn1 = nn.BatchNorm1d(512)
        self.bn2 = nn.BatchNorm1d(256)
        
        # 分类头(可选)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, x, return_embedding=True):
        """
        Args:
            x: 输入点云 [B, C, N] (C=3 for xyz, C=6 for xyz+normal)
            return_embedding: 是否返回特征向量
        Returns:
            embedding: 特征向量 [B, embedding_dim]
            或
            logits: 分类结果 [B, num_classes]
        """
        # 编码
        x, trans, trans_feat = self.encoder(x)
        
        # 特征映射
        x = F.relu(self.bn1(self.fc1(x)))
        x = F.relu(self.bn2(self.dropout(self.fc2(x))))
        embedding = self.fc3(x)
        
        # L2归一化
        embedding = F.normalize(embedding, p=2, dim=1)
        
        if return_embedding:
            return embedding, trans_feat
        else:
            logits = self.classifier(embedding)
            return logits, trans_feat
    
    def get_embedding(self, x):
        """仅获取特征向量"""
        embedding, _ = self.forward(x, return_embedding=True)
        return embedding


def feature_transform_regularizer(trans):
    """特征变换正则化损失"""
    d = trans.size()[1]
    I = torch.eye(d)[None, :, :]
    if trans.is_cuda:
        I = I.cuda()
    loss = torch.mean(torch.norm(
        torch.bmm(trans, trans.transpose(2, 1)) - I, dim=(1, 2)
    ))
    return loss


if __name__ == "__main__":
    # 测试代码
    model = PointNet(num_classes=40, embedding_dim=512)
    
    # 模拟输入: [batch_size, channels, num_points]
    x = torch.randn(8, 3, 2048)
    
    # 获取特征向量
    embedding, trans_feat = model(x, return_embedding=True)
    print(f"Embedding shape: {embedding.shape}")  # [8, 512]
    
    # 获取分类结果
    logits, trans_feat = model(x, return_embedding=False)
    print(f"Logits shape: {logits.shape}")  # [8, 40]
    
    # 计算正则化损失
    if trans_feat is not None:
        reg_loss = feature_transform_regularizer(trans_feat)
        print(f"Regularization loss: {reg_loss.item():.4f}")
