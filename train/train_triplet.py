#!/usr/bin/env python3
"""
CAD Model Matching - Triplet Loss Training Script
专门用于三元组损失的训练脚本，简单易用

使用方法:
    python train_triplet.py --data_dir /path/to/cad_data --epochs 100

数据目录结构:
    data_dir/
    ├── class_1/
    │   ├── model_001.ply
    │   └── model_002.ply
    ├── class_2/
    │   └── ...
    └── ...
"""

import os
import sys
import random
import logging
import argparse
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models import create_model

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==================== Triplet Loss ====================

class TripletLoss(nn.Module):
    """
    三元组损失函数
    
    目标: 使 d(anchor, positive) < d(anchor, negative) + margin
    
    Args:
        margin: 边界值，默认0.2
    """
    def __init__(self, margin: float = 0.2):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, 
                negative: torch.Tensor) -> torch.Tensor:
        # 计算欧氏距离
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        
        # Triplet loss
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


# ==================== Dataset ====================

class TripletCADDataset(Dataset):
    """
    三元组CAD数据集
    
    每次返回: (anchor, positive, negative)
    - anchor: 锚点样本
    - positive: 与anchor同类的样本
    - negative: 与anchor不同类的样本
    """
    
    def __init__(self, data_dir: str, num_points: int = 2048, 
                 augment: bool = True, split: str = 'train'):
        self.data_dir = Path(data_dir)
        self.num_points = num_points
        self.augment = augment and split == 'train'
        self.split = split
        
        # 加载数据
        self._load_data()
        
        # 构建类别索引（用于快速采样正负样本）
        self._build_class_index()
        
        logger.info(f"Loaded {len(self.samples)} samples from {len(self.classes)} classes")
    
    def _load_data(self):
        """扫描目录，加载所有样本路径"""
        self.samples = []  # [(filepath, class_idx), ...]
        self.classes = []  # [class_name, ...]
        self.class_to_idx = {}
        
        # 遍历子目录（每个子目录是一个类别）
        for class_dir in sorted(self.data_dir.iterdir()):
            if not class_dir.is_dir():
                continue
            
            class_name = class_dir.name
            
            # 跳过隐藏目录
            if class_name.startswith('.'):
                continue
            
            # 注册类别
            if class_name not in self.class_to_idx:
                self.class_to_idx[class_name] = len(self.classes)
                self.classes.append(class_name)
            
            class_idx = self.class_to_idx[class_name]
            
            # 扫描模型文件
            extensions = ['.ply', '.obj', '.stl', '.off', '.npy', '.pts', '.xyz']
            for ext in extensions:
                for filepath in class_dir.glob(f'*{ext}'):
                    self.samples.append((filepath, class_idx))
        
        if len(self.samples) == 0:
            raise ValueError(f"No samples found in {self.data_dir}")
    
    def _build_class_index(self):
        """构建类别到样本索引的映射"""
        self.class_samples = {i: [] for i in range(len(self.classes))}
        
        for idx, (filepath, class_idx) in enumerate(self.samples):
            self.class_samples[class_idx].append(idx)
    
    def _load_point_cloud(self, filepath: Path) -> np.ndarray:
        """加载点云文件"""
        suffix = filepath.suffix.lower()
        
        if suffix == '.npy':
            points = np.load(filepath)
        elif suffix == '.pts' or suffix == '.xyz':
            points = np.loadtxt(filepath)
        elif suffix in ['.ply', '.obj', '.stl', '.off']:
            try:
                import trimesh
                mesh = trimesh.load(filepath, force='mesh')
                # 从mesh表面采样点
                points, _ = trimesh.sample.sample_surface(mesh, self.num_points * 2)
            except ImportError:
                try:
                    import open3d as o3d
                    mesh = o3d.io.read_triangle_mesh(str(filepath))
                    pcd = mesh.sample_points_uniformly(self.num_points * 2)
                    points = np.asarray(pcd.points)
                except ImportError:
                    raise ImportError("Please install trimesh or open3d: pip install trimesh open3d")
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
        
        # 只取xyz坐标
        if points.shape[1] > 3:
            points = points[:, :3]
        
        return points.astype(np.float32)
    
    def _sample_points(self, points: np.ndarray) -> np.ndarray:
        """采样固定数量的点"""
        n = len(points)
        
        if n >= self.num_points:
            # 随机采样
            indices = np.random.choice(n, self.num_points, replace=False)
        else:
            # 重复采样
            indices = np.random.choice(n, self.num_points, replace=True)
        
        return points[indices]
    
    def _normalize(self, points: np.ndarray) -> np.ndarray:
        """归一化到单位球"""
        # 中心化
        centroid = np.mean(points, axis=0)
        points = points - centroid
        
        # 缩放到单位球
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points = points / max_dist
        
        return points
    
    def _augment(self, points: np.ndarray) -> np.ndarray:
        """数据增强"""
        if not self.augment:
            return points
        
        # 随机旋转（绕Y轴）
        theta = np.random.uniform(0, 2 * np.pi)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        rotation = np.array([
            [cos_t, 0, sin_t],
            [0, 1, 0],
            [-sin_t, 0, cos_t]
        ])
        points = points @ rotation.T
        
        # 随机抖动
        points += np.random.normal(0, 0.01, points.shape)
        
        # 随机缩放
        scale = np.random.uniform(0.9, 1.1)
        points *= scale
        
        return points
    
    def _get_sample(self, idx: int) -> torch.Tensor:
        """获取单个样本"""
        filepath, _ = self.samples[idx]
        
        # 加载点云
        points = self._load_point_cloud(filepath)
        
        # 采样
        points = self._sample_points(points)
        
        # 归一化
        points = self._normalize(points)
        
        # 数据增强
        points = self._augment(points)
        
        return torch.from_numpy(points).float()
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        获取三元组
        
        Returns:
            anchor: 锚点样本 [N, 3]
            positive: 同类样本 [N, 3]
            negative: 不同类样本 [N, 3]
        """
        _, anchor_class = self.samples[idx]
        
        # 获取anchor
        anchor = self._get_sample(idx)
        
        # 获取positive（同类的另一个样本）
        pos_candidates = [i for i in self.class_samples[anchor_class] if i != idx]
        if len(pos_candidates) == 0:
            # 如果该类只有一个样本，使用增强版本作为positive
            pos_idx = idx
        else:
            pos_idx = random.choice(pos_candidates)
        positive = self._get_sample(pos_idx)
        
        # 获取negative（不同类的样本）
        neg_classes = [c for c in range(len(self.classes)) if c != anchor_class]
        neg_class = random.choice(neg_classes)
        neg_idx = random.choice(self.class_samples[neg_class])
        negative = self._get_sample(neg_idx)
        
        return anchor, positive, negative


# ==================== Trainer ====================

class TripletTrainer:
    """三元组训练器"""
    
    def __init__(self, 
                 model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 lr: float = 0.001,
                 margin: float = 0.2,
                 device: str = 'cuda'):
        
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        self.criterion = TripletLoss(margin=margin)
        self.optimizer = Adam(model.parameters(), lr=lr, weight_decay=1e-4)
        
        self.best_metric = 0.0
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for iter, anchor, positive, negative in enumerate(self.train_loader):
            print(f"## Training iteration: {iter}", anchor, positive, negative)  # Debug line
            
            # Move to device and transpose to [B, 3, N]
            anchor = anchor.to(self.device).transpose(1, 2)
            positive = positive.to(self.device).transpose(1, 2)
            negative = negative.to(self.device).transpose(1, 2)
            
            # Forward
            self.optimizer.zero_grad()
            anchor_emb = self.model(anchor)
            pos_emb = self.model(positive)
            neg_emb = self.model(negative)
            
            # Loss
            loss = self.criterion(anchor_emb, pos_emb, neg_emb)
            
            # Backward
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证模型，计算检索指标"""
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        embeddings_list = []
        labels_list = []
        
        for anchor, positive, negative in self.val_loader:
            anchor = anchor.to(self.device).transpose(1, 2)
            emb = self.model(anchor)
            embeddings_list.append(emb.cpu())
            
            # 获取标签（需要从dataset获取）
            # 这里简化处理，使用batch index作为pseudo label
        
        embeddings = torch.cat(embeddings_list, dim=0)
        embeddings = F.normalize(embeddings, dim=1)
        
        # 计算相似度矩阵
        sim_matrix = torch.mm(embeddings, embeddings.t())
        
        return {'embedding_norm': embeddings.norm(dim=1).mean().item()}
    
    def save_checkpoint(self, path: str, epoch: int, is_best: bool = False):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
        }
        
        torch.save(checkpoint, path)
        
        if is_best:
            best_path = path.replace('.pth', '_best.pth')
            torch.save(checkpoint, best_path)
    
    def load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        return checkpoint.get('epoch', 0)


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser(description='Train CAD matching model with Triplet Loss')
    
    # Data arguments
    parser.add_argument('--data_dir', type=str, required=True,
                        help='Path to CAD data directory (organized by class)')
    parser.add_argument('--num_points', type=int, default=2048,
                        help='Number of points to sample (default: 2048)')
    
    # Model arguments
    parser.add_argument('--model', type=str, default='dgcnn',
                        choices=['pointnet', 'pointnet2', 'dgcnn'],
                        help='Model architecture (default: dgcnn)')
    parser.add_argument('--embedding_dim', type=int, default=512,
                        help='Embedding dimension (default: 512)')
    
    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of training epochs (default: 100)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate (default: 0.001)')
    parser.add_argument('--margin', type=float, default=0.2,
                        help='Triplet loss margin (default: 0.2)')
    
    # Other arguments
    parser.add_argument('--save_dir', type=str, default='checkpoints',
                        help='Directory to save checkpoints')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (default: cuda)')
    
    args = parser.parse_args()
    
    # Create save directory
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Log configuration
    logger.info("=" * 50)
    logger.info("Training Configuration")
    logger.info("=" * 50)
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Model: {args.model}")
    logger.info(f"Embedding dim: {args.embedding_dim}")
    logger.info(f"Epochs: {args.epochs}")
    logger.info(f"Batch size: {args.batch_size}")
    logger.info(f"Learning rate: {args.lr}")
    logger.info(f"Margin: {args.margin}")
    logger.info("=" * 50)
    
    # Create dataset
    logger.info("Loading dataset...")
    train_dataset = TripletCADDataset(
        data_dir=args.data_dir,
        num_points=args.num_points,
        augment=True,
        split='train'
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
        drop_last=True
    )
    
    # Create model
    logger.info(f"Creating {args.model} model...")
    model = create_model(
        model_type=args.model,
        embedding_dim=args.embedding_dim,
        num_points=args.num_points
    )
    
    # Count parameters
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Model parameters: {num_params:,}")
    
    # Create trainer
    trainer = TripletTrainer(
        model=model,
        train_loader=train_loader,
        lr=args.lr,
        margin=args.margin,
        device=args.device
    )
    
    # Resume from checkpoint
    start_epoch = 0
    if args.resume:
        logger.info(f"Resuming from {args.resume}")
        start_epoch = trainer.load_checkpoint(args.resume)
    
    # Training loop
    logger.info("Starting training...")
    
    for epoch in range(start_epoch, args.epochs):
        # Train
        train_loss = trainer.train_epoch()
        
        # Log progress
        logger.info(f"Epoch [{epoch+1}/{args.epochs}] Loss: {train_loss:.4f}")
        
        # Save checkpoint every 10 epochs
        if (epoch + 1) % 10 == 0:
            checkpoint_path = save_dir / f'checkpoint_epoch_{epoch+1}.pth'
            trainer.save_checkpoint(str(checkpoint_path), epoch)
            logger.info(f"Saved checkpoint to {checkpoint_path}")
    
    # Save final model
    final_path = save_dir / 'final_model.pth'
    trainer.save_checkpoint(str(final_path), args.epochs)
    logger.info(f"Training completed! Final model saved to {final_path}")
    
    # Export for inference (just the model weights)
    export_path = save_dir / 'model_weights.pth'
    torch.save(model.state_dict(), export_path)
    logger.info(f"Model weights exported to {export_path}")


if __name__ == '__main__':
    main()
