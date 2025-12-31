"""
孪生网络 (Siamese Network) 用于形状匹配的度量学习
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Union

from .pointnet import PointNet, PointNetEncoder
from .pointnet2 import PointNet2
from .dgcnn import DGCNN


class SiameseNetwork(nn.Module):
    """
    孪生网络架构
    使用共享权重的特征提取器处理两个输入,然后比较它们的相似度
    """
    
    def __init__(self, backbone: str = 'dgcnn', embedding_dim: int = 512, **kwargs):
        """
        Args:
            backbone: 骨干网络类型 ('pointnet', 'pointnet2', 'dgcnn')
            embedding_dim: 特征向量维度
            **kwargs: 骨干网络的其他参数
        """
        super(SiameseNetwork, self).__init__()
        
        self.backbone_type = backbone
        self.embedding_dim = embedding_dim
        
        # 创建骨干网络
        if backbone == 'pointnet':
            self.encoder = PointNet(
                embedding_dim=embedding_dim,
                feature_transform=kwargs.get('feature_transform', True)
            )
        elif backbone == 'pointnet2':
            self.encoder = PointNet2(
                embedding_dim=embedding_dim,
                use_normals=kwargs.get('use_normals', False),
                use_msg=kwargs.get('use_msg', True)
            )
        elif backbone == 'dgcnn':
            self.encoder = DGCNN(
                embedding_dim=embedding_dim,
                k=kwargs.get('k', 20),
                emb_dims=kwargs.get('emb_dims', 1024),
                dropout=kwargs.get('dropout', 0.5)
            )
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

    def forward_one(self, x: torch.Tensor) -> torch.Tensor:
        """
        提取单个输入的特征向量
        Args:
            x: 输入点云 [B, C, N]
        Returns:
            embedding: 特征向量 [B, embedding_dim]
        """
        if self.backbone_type == 'pointnet':
            embedding, _ = self.encoder(x, return_embedding=True)
        else:
            embedding = self.encoder(x, return_embedding=True)
        return embedding

    def forward(self, x1: torch.Tensor, x2: torch.Tensor = None) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        前向传播
        Args:
            x1: 第一个输入点云 [B, C, N]
            x2: 第二个输入点云 [B, C, N] (可选)
        Returns:
            如果x2为None: 返回x1的特征向量
            否则: 返回(x1特征, x2特征)
        """
        embedding1 = self.forward_one(x1)
        
        if x2 is None:
            return embedding1
        
        embedding2 = self.forward_one(x2)
        return embedding1, embedding2

    def get_similarity(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        计算两个形状的相似度(余弦相似度)
        Args:
            x1: 第一个输入点云 [B, C, N]
            x2: 第二个输入点云 [B, C, N]
        Returns:
            similarity: 相似度分数 [B]
        """
        embedding1, embedding2 = self.forward(x1, x2)
        similarity = F.cosine_similarity(embedding1, embedding2, dim=1)
        return similarity


class TripletNetwork(nn.Module):
    """
    三元组网络架构
    用于学习(Anchor, Positive, Negative)三元组
    """
    
    def __init__(self, backbone: str = 'dgcnn', embedding_dim: int = 512, **kwargs):
        super(TripletNetwork, self).__init__()
        
        # 使用孪生网络作为基础
        self.siamese = SiameseNetwork(backbone, embedding_dim, **kwargs)

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor = None, 
                negative: torch.Tensor = None) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        前向传播
        Args:
            anchor: 锚点样本 [B, C, N]
            positive: 正样本 [B, C, N] (可选)
            negative: 负样本 [B, C, N] (可选)
        Returns:
            特征向量(s)
        """
        anchor_embedding = self.siamese.forward_one(anchor)
        
        if positive is None and negative is None:
            return anchor_embedding
        
        positive_embedding = self.siamese.forward_one(positive)
        negative_embedding = self.siamese.forward_one(negative)
        
        return anchor_embedding, positive_embedding, negative_embedding

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取特征向量"""
        return self.siamese.forward_one(x)


class ContrastiveNetwork(nn.Module):
    """
    对比学习网络
    学习使相同类别的样本靠近,不同类别的样本远离
    """
    
    def __init__(self, backbone: str = 'dgcnn', embedding_dim: int = 512,
                 projection_dim: int = 128, **kwargs):
        super(ContrastiveNetwork, self).__init__()
        
        self.backbone_type = backbone
        self.embedding_dim = embedding_dim
        
        # 创建骨干网络
        if backbone == 'pointnet':
            self.encoder = PointNet(embedding_dim=embedding_dim, **kwargs)
        elif backbone == 'pointnet2':
            self.encoder = PointNet2(embedding_dim=embedding_dim, **kwargs)
        elif backbone == 'dgcnn':
            self.encoder = DGCNN(embedding_dim=embedding_dim, **kwargs)
        
        # 投影头 (用于对比学习)
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ReLU(),
            nn.Linear(embedding_dim, projection_dim)
        )

    def forward(self, x: torch.Tensor, return_projection: bool = True) -> torch.Tensor:
        """
        前向传播
        Args:
            x: 输入点云 [B, C, N]
            return_projection: 是否返回投影特征
        Returns:
            embedding或projection
        """
        if self.backbone_type == 'pointnet':
            embedding, _ = self.encoder(x, return_embedding=True)
        else:
            embedding = self.encoder(x, return_embedding=True)
        
        if return_projection:
            projection = self.projector(embedding)
            projection = F.normalize(projection, p=2, dim=1)
            return projection
        
        return embedding

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """获取特征向量(不经过投影头)"""
        return self.forward(x, return_projection=False)


class ArcFaceHead(nn.Module):
    """
    ArcFace分类头
    用于增强特征的可区分性
    """
    
    def __init__(self, embedding_dim: int, num_classes: int, 
                 s: float = 30.0, m: float = 0.50):
        """
        Args:
            embedding_dim: 特征维度
            num_classes: 类别数
            s: 缩放因子
            m: 角度margin
        """
        super(ArcFaceHead, self).__init__()
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Args:
            embeddings: 特征向量 [B, embedding_dim]
            labels: 类别标签 [B]
        Returns:
            logits: 分类logits [B, num_classes]
        """
        # 归一化权重
        weight = F.normalize(self.weight, p=2, dim=1)
        
        # 计算余弦相似度
        cosine = F.linear(embeddings, weight)
        
        # 获取角度
        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        
        # 添加margin
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        target_logit = torch.cos(theta + self.m)
        output = cosine * (1 - one_hot) + target_logit * one_hot
        output *= self.s
        
        return output


class MetricLearningModel(nn.Module):
    """
    统一的度量学习模型
    支持多种损失函数和训练策略
    """
    
    def __init__(self, backbone: str = 'dgcnn', embedding_dim: int = 512,
                 num_classes: int = None, loss_type: str = 'triplet', **kwargs):
        """
        Args:
            backbone: 骨干网络
            embedding_dim: 特征维度
            num_classes: 类别数(用于分类损失)
            loss_type: 损失类型 ('triplet', 'contrastive', 'arcface')
        """
        super(MetricLearningModel, self).__init__()
        
        self.loss_type = loss_type
        self.embedding_dim = embedding_dim
        
        # 创建骨干网络
        if backbone == 'pointnet':
            self.encoder = PointNet(embedding_dim=embedding_dim, **kwargs)
        elif backbone == 'pointnet2':
            self.encoder = PointNet2(embedding_dim=embedding_dim, **kwargs)
        elif backbone == 'dgcnn':
            self.encoder = DGCNN(embedding_dim=embedding_dim, **kwargs)
        
        self.backbone_type = backbone
        
        # 添加分类头(如果需要)
        if num_classes is not None:
            if loss_type == 'arcface':
                self.head = ArcFaceHead(embedding_dim, num_classes, **kwargs)
            else:
                self.head = nn.Linear(embedding_dim, num_classes)
        else:
            self.head = None

    def forward(self, x: torch.Tensor, labels: torch.Tensor = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播
        Args:
            x: 输入点云 [B, C, N]
            labels: 类别标签 [B] (用于ArcFace)
        Returns:
            embedding: 特征向量
            logits: 分类结果(如果有分类头)
        """
        if self.backbone_type == 'pointnet':
            embedding, _ = self.encoder(x, return_embedding=True)
        else:
            embedding = self.encoder(x, return_embedding=True)
        
        logits = None
        if self.head is not None:
            if self.loss_type == 'arcface' and labels is not None:
                logits = self.head(embedding, labels)
            elif self.loss_type != 'arcface':
                logits = self.head(embedding)
        
        return embedding, logits

    def get_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """仅获取特征向量"""
        embedding, _ = self.forward(x)
        return embedding


if __name__ == "__main__":
    # 测试孪生网络
    siamese = SiameseNetwork(backbone='dgcnn', embedding_dim=512)
    x1 = torch.randn(4, 3, 2048)
    x2 = torch.randn(4, 3, 2048)
    
    emb1, emb2 = siamese(x1, x2)
    print(f"Siamese embeddings: {emb1.shape}, {emb2.shape}")
    
    similarity = siamese.get_similarity(x1, x2)
    print(f"Similarity: {similarity.shape}")
    
    # 测试三元组网络
    triplet = TripletNetwork(backbone='dgcnn', embedding_dim=512)
    anchor = torch.randn(4, 3, 2048)
    positive = torch.randn(4, 3, 2048)
    negative = torch.randn(4, 3, 2048)
    
    a_emb, p_emb, n_emb = triplet(anchor, positive, negative)
    print(f"Triplet embeddings: {a_emb.shape}, {p_emb.shape}, {n_emb.shape}")
    
    # 测试度量学习模型
    metric_model = MetricLearningModel(
        backbone='dgcnn', 
        embedding_dim=512, 
        num_classes=40,
        loss_type='arcface'
    )
    
    x = torch.randn(4, 3, 2048)
    labels = torch.randint(0, 40, (4,))
    
    embedding, logits = metric_model(x, labels)
    print(f"MetricLearning embedding: {embedding.shape}, logits: {logits.shape}")
