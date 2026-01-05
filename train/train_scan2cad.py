#!/usr/bin/env python3
"""
Scan-to-CAD 匹配训练脚本

数据组织方式:
data/
├── cad/           # CAD模型目录
│   ├── tooth_001.ply
│   ├── tooth_002.ply
│   └── ...
└── scan/          # 扫描数据目录（与CAD同名为正样本对）
    ├── tooth_001.ply
    ├── tooth_002.ply
    └── ...

正样本: scan/tooth_001.ply <-> cad/tooth_001.ply (同名)
负样本: scan/tooth_001.ply <-> cad/tooth_002.ply (不同名)
"""

import os
import sys
import argparse
import random
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam, AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR

# 添加父目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from models import create_model

# 设置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# ==================== 数据加载 ====================

def load_point_cloud(filepath: str, num_points: int = 2048) -> np.ndarray:
    """
    加载点云文件
    支持: .ply, .obj, .stl, .off, .npy, .npz, .xyz, .pts
    """
    ext = Path(filepath).suffix.lower()
    
    try:
        if ext == '.npy':
            points = np.load(filepath)
        elif ext == '.npz':
            data = np.load(filepath)
            points = data['points'] if 'points' in data else data[list(data.keys())[0]]
        elif ext in ['.xyz', '.pts', '.txt']:
            points = np.loadtxt(filepath)[:, :3]
        elif ext in ['.ply', '.obj', '.stl', '.off']:
            try:
                import trimesh
                mesh = trimesh.load(filepath, force='mesh')
                if hasattr(mesh, 'vertices'):
                    if len(mesh.vertices) > num_points:
                        # 从表面采样
                        points, _ = trimesh.sample.sample_surface(mesh, num_points)
                    else:
                        points = np.array(mesh.vertices)
                else:
                    points = np.array(mesh.points) if hasattr(mesh, 'points') else None
            except ImportError:
                import open3d as o3d
                mesh = o3d.io.read_triangle_mesh(filepath)
                pcd = mesh.sample_points_uniformly(num_points)
                points = np.asarray(pcd.points)
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        if points is None:
            raise ValueError(f"无法加载点云: {filepath}")
        
        # 只取xyz坐标
        points = points[:, :3].astype(np.float32)
        
        return points
        
    except Exception as e:
        logger.error(f"加载文件失败 {filepath}: {e}")
        raise


def normalize_point_cloud(points: np.ndarray) -> np.ndarray:
    """归一化点云到单位球"""
    centroid = np.mean(points, axis=0)
    points = points - centroid
    max_dist = np.max(np.linalg.norm(points, axis=1))
    if max_dist > 0:
        points = points / max_dist
    return points


def resample_points(points: np.ndarray, num_points: int) -> np.ndarray:
    """重采样到固定点数"""
    n = len(points)
    if n == num_points:
        return points
    elif n > num_points:
        indices = np.random.choice(n, num_points, replace=False)
    else:
        indices = np.random.choice(n, num_points, replace=True)
    return points[indices]


def augment_point_cloud(points: np.ndarray, 
                        rotation: bool = True,
                        jitter: bool = True,
                        scale: bool = True) -> np.ndarray:
    """数据增强"""
    points = points.copy()
    
    # 随机旋转 (绕Y轴，适合牙齿等模型)
    if rotation:
        angle = np.random.uniform(0, 2 * np.pi)
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        R = np.array([
            [cos_a, 0, sin_a],
            [0, 1, 0],
            [-sin_a, 0, cos_a]
        ])
        points = points @ R.T
    
    # 随机缩放
    if scale:
        s = np.random.uniform(0.9, 1.1)
        points = points * s
    
    # 随机抖动
    if jitter:
        noise = np.random.normal(0, 0.01, points.shape)
        points = points + noise
    
    return points.astype(np.float32)


class Scan2CADDataset(Dataset):
    """
    Scan-to-CAD 数据集
    
    根据文件名配对:
    - scan/model_001.ply 与 cad/model_001.ply 是正样本对
    - scan/model_001.ply 与 cad/model_002.ply 是负样本对
    """
    
    def __init__(self, 
                 cad_dir: str,
                 scan_dir: str,
                 num_points: int = 2048,
                 augment: bool = True,
                 extensions: List[str] = None):
        """
        Args:
            cad_dir: CAD模型目录
            scan_dir: 扫描数据目录
            num_points: 采样点数
            augment: 是否数据增强
            extensions: 支持的文件扩展名
        """
        self.cad_dir = Path(cad_dir)
        self.scan_dir = Path(scan_dir)
        self.num_points = num_points
        self.augment = augment
        
        if extensions is None:
            extensions = ['.ply', '.obj', '.stl', '.off', '.npy', '.npz', '.xyz', '.pts']
        
        # 扫描所有文件
        self.cad_files = {}   # {stem: filepath}
        self.scan_files = {}  # {stem: filepath}
        
        for ext in extensions:
            for f in self.cad_dir.glob(f'*{ext}'):
                self.cad_files[f.stem] = str(f)
            for f in self.cad_dir.glob(f'*{ext.upper()}'):
                self.cad_files[f.stem] = str(f)
            for f in self.scan_dir.glob(f'*{ext}'):
                self.scan_files[f.stem] = str(f)
            for f in self.scan_dir.glob(f'*{ext.upper()}'):
                self.scan_files[f.stem] = str(f)
        
        # 找到配对的样本 (同时存在于cad和scan目录)
        self.paired_names = sorted(set(self.cad_files.keys()) & set(self.scan_files.keys()))
        
        if len(self.paired_names) == 0:
            raise ValueError(f"未找到配对样本! CAD目录: {cad_dir}, Scan目录: {scan_dir}")
        
        logger.info(f"找到 {len(self.paired_names)} 对配对样本")
        logger.info(f"CAD文件数: {len(self.cad_files)}, Scan文件数: {len(self.scan_files)}")
        
        # 所有CAD模型名称列表 (用于负采样)
        self.all_cad_names = list(self.cad_files.keys())
    
    def __len__(self):
        return len(self.paired_names)
    
    def _load_and_process(self, filepath: str, augment: bool = False) -> np.ndarray:
        """加载并处理点云"""
        points = load_point_cloud(filepath, self.num_points * 3)
        points = normalize_point_cloud(points)
        points = resample_points(points, self.num_points)
        
        if augment and self.augment:
            points = augment_point_cloud(points)
        
        return points
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        返回三元组: (anchor_scan, positive_cad, negative_cad)
        
        - anchor: 扫描数据
        - positive: 同名CAD模型
        - negative: 不同名CAD模型
        """
        name = self.paired_names[idx]
        
        # Anchor: 扫描数据
        scan_path = self.scan_files[name]
        anchor = self._load_and_process(scan_path, augment=True)
        
        # Positive: 同名CAD模型
        cad_path = self.cad_files[name]
        positive = self._load_and_process(cad_path, augment=True)
        
        # Negative: 随机选择不同名的CAD模型
        negative_name = name
        while negative_name == name:
            negative_name = random.choice(self.all_cad_names)
        negative_path = self.cad_files[negative_name]
        negative = self._load_and_process(negative_path, augment=True)
        
        # 转换为Tensor [C, N]
        anchor = torch.from_numpy(anchor).float().transpose(0, 1)
        positive = torch.from_numpy(positive).float().transpose(0, 1)
        negative = torch.from_numpy(negative).float().transpose(0, 1)
        
        # print("\n ## anchor: ", scan_path)
        # print("## positive: ", cad_path)
        # print("## negative: ", negative_path)
        
        return anchor, positive, negative
    
    def get_pair(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """获取配对数据 (用于验证)"""
        name = self.paired_names[idx]
        
        scan_path = self.scan_files[name]
        cad_path = self.cad_files[name]
        
        scan = self._load_and_process(scan_path, augment=False)
        cad = self._load_and_process(cad_path, augment=False)
        
        scan = torch.from_numpy(scan).float().transpose(0, 1)
        cad = torch.from_numpy(cad).float().transpose(0, 1)
        
        return scan, cad, name


class HardNegativeScan2CADDataset(Scan2CADDataset):
    """
    带难负样本挖掘的数据集
    """
    
    def __init__(self, *args, hard_negative_ratio: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.hard_negative_ratio = hard_negative_ratio
        self.negative_distances = {}  # 缓存负样本距离
    
    def update_hard_negatives(self, model: nn.Module, device: str = 'cuda'):
        """更新难负样本 (每个epoch调用一次)"""
        model.eval()
        
        # 提取所有CAD特征
        cad_features = {}
        with torch.no_grad():
            for name, path in self.cad_files.items():
                points = self._load_and_process(path, augment=False)
                points = torch.from_numpy(points).float().unsqueeze(0).transpose(1, 2).to(device)
                feat = model(points)
                cad_features[name] = feat.cpu().numpy().squeeze()
        
        # 对每个扫描样本计算与所有CAD的距离
        self.negative_distances = {}
        with torch.no_grad():
            for name in self.paired_names:
                scan_path = self.scan_files[name]
                points = self._load_and_process(scan_path, augment=False)
                points = torch.from_numpy(points).float().unsqueeze(0).transpose(1, 2).to(device)
                scan_feat = model(points).cpu().numpy().squeeze()
                
                distances = {}
                for cad_name, cad_feat in cad_features.items():
                    if cad_name != name:  # 排除正样本
                        dist = np.linalg.norm(scan_feat - cad_feat)
                        distances[cad_name] = dist
                
                # 按距离排序，取最近的作为难负样本
                self.negative_distances[name] = sorted(distances.items(), key=lambda x: x[1])
        
        model.train()
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        name = self.paired_names[idx]
        
        # Anchor
        scan_path = self.scan_files[name]
        anchor = self._load_and_process(scan_path, augment=True)
        
        # Positive
        cad_path = self.cad_files[name]
        positive = self._load_and_process(cad_path, augment=True)
        
        # Negative: 混合随机负样本和难负样本
        if name in self.negative_distances and random.random() < self.hard_negative_ratio:
            # 从最难的top-10%中选择
            hard_negatives = self.negative_distances[name]
            top_k = max(1, len(hard_negatives) // 10)
            negative_name = random.choice(hard_negatives[:top_k])[0]
        else:
            # 随机负样本
            negative_name = name
            while negative_name == name:
                negative_name = random.choice(self.all_cad_names)
        
        negative_path = self.cad_files[negative_name]
        negative = self._load_and_process(negative_path, augment=True)
        
        anchor = torch.from_numpy(anchor).float().transpose(0, 1)
        positive = torch.from_numpy(positive).float().transpose(0, 1)
        negative = torch.from_numpy(negative).float().transpose(0, 1)
        
        return anchor, positive, negative


# ==================== 损失函数 ====================

class TripletLoss(nn.Module):
    """三元组损失"""
    
    def __init__(self, margin: float = 0.3, distance: str = 'euclidean'):
        super().__init__()
        self.margin = margin
        self.distance = distance
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, 
                negative: torch.Tensor) -> torch.Tensor:
        if self.distance == 'euclidean':
            pos_dist = F.pairwise_distance(anchor, positive, p=2)
            neg_dist = F.pairwise_distance(anchor, negative, p=2)
        elif self.distance == 'cosine':
            pos_dist = 1 - F.cosine_similarity(anchor, positive)
            neg_dist = 1 - F.cosine_similarity(anchor, negative)
        
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


class TripletLossWithHardMining(nn.Module):
    """带在线难样本挖掘的三元组损失"""
    
    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin
    
    def forward(self, anchor: torch.Tensor, positive: torch.Tensor,
                negative: torch.Tensor) -> torch.Tensor:
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        
        # Hard triplet: 只计算 pos_dist > neg_dist - margin 的样本
        hard_triplets = pos_dist - neg_dist + self.margin > 0
        
        if hard_triplets.sum() > 0:
            loss = F.relu(pos_dist[hard_triplets] - neg_dist[hard_triplets] + self.margin)
            return loss.mean()
        else:
            # 如果没有难样本，返回0
            return torch.tensor(0.0, device=anchor.device, requires_grad=True)


# ==================== 训练器 ====================

class Scan2CADTrainer:
    """Scan-to-CAD 训练器"""
    
    def __init__(self,
                 model: nn.Module,
                 train_dataset: Scan2CADDataset,
                 val_dataset: Optional[Scan2CADDataset] = None,
                 batch_size: int = 32,
                 lr: float = 0.001,
                 margin: float = 0.3,
                 epochs: int = 100,
                 device: str = 'auto',
                 save_dir: str = 'checkpoints',
                 use_hard_mining: bool = True):
        
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.batch_size = batch_size
        self.epochs = epochs
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.use_hard_mining = use_hard_mining
        
        print("self.train_dataset:", len(self.train_dataset))  # Debug line
        print("self.val_dataset:", len(self.val_dataset))  # Debug line
        
        
        # 设备
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        self.model = self.model.to(self.device)
        logger.info(f"使用设备: {self.device}")
        
        # 数据加载器
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True,
            drop_last=True
        )
        
        if val_dataset:
            self.val_loader = DataLoader(
                val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=4,
                pin_memory=True
            )
        
        # 损失函数
        if use_hard_mining:
            self.criterion = TripletLossWithHardMining(margin=margin)
        else:
            self.criterion = TripletLoss(margin=margin)
        
        # 优化器
        self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.0001)
        # self.optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.8)
        
        # 学习率调度器
        self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        
        # 记录
        self.best_r1_recall = 0.0
        self.best_r5_recall = 0.0
        self.history = {'train_loss': [], 'val_recall': []}
    
    def train_epoch(self) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.train_loader:
            anchor, positive, negative = [x.to(self.device) for x in batch]
            
            self.optimizer.zero_grad()
            
            # 前向传播
            anchor_emb = self.model(anchor)
            positive_emb = self.model(positive)
            negative_emb = self.model(negative)
            
            # 计算损失
            loss = self.criterion(anchor_emb, positive_emb, negative_emb)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证模型 - 计算Recall@K"""
        if self.val_dataset is None:
            return {}
        
        self.model.eval()
        
        # 提取所有CAD特征
        cad_features = []
        cad_names = []
        for name, path in self.val_dataset.cad_files.items():
            points = self.val_dataset._load_and_process(path, augment=False)
            points = torch.from_numpy(points).float().unsqueeze(0).transpose(1, 2).to(self.device)
            feat = self.model(points)
            cad_features.append(feat.cpu())
            cad_names.append(name)
        
        cad_features = torch.cat(cad_features, dim=0)  # [N_cad, D]
        
        # 对每个扫描样本计算Recall
        correct_at_1 = 0
        correct_at_5 = 0
        correct_at_10 = 0
        total = 0
        
        for name in self.val_dataset.paired_names:
            scan_path = self.val_dataset.scan_files[name]
            points = self.val_dataset._load_and_process(scan_path, augment=False)
            points = torch.from_numpy(points).float().unsqueeze(0).transpose(1, 2).to(self.device)
            scan_feat = self.model(points).cpu()  # [1, D]
            
            # 计算与所有CAD的距离
            distances = torch.cdist(scan_feat, cad_features).squeeze()  # [N_cad]
            
            # 获取排序后的索引
            sorted_indices = torch.argsort(distances)
            
            # 检查正确的CAD是否在top-K中
            correct_idx = cad_names.index(name)
            rank = (sorted_indices == correct_idx).nonzero(as_tuple=True)[0].item()
            
            if rank < 1:
                correct_at_1 += 1
            if rank < 5:
                correct_at_5 += 1
            if rank < 10:
                correct_at_10 += 1
            total += 1
        
        metrics = {
            'R@1': correct_at_1 / total,
            'R@5': correct_at_5 / total,
            'R@10': correct_at_10 / total
        }
        
        return metrics
    
    def train(self):
        """完整训练流程"""
        logger.info(f"开始训练，共 {self.epochs} 个epoch")
        logger.info(f"训练样本数: {len(self.train_dataset)}")
        if self.val_dataset:
            logger.info(f"验证样本数: {len(self.val_dataset)}")
        
        for epoch in range(self.epochs):
            # 训练
            train_loss = self.train_epoch()
            self.history['train_loss'].append(train_loss)
            
            # 验证
            val_metrics = self.validate()
            if val_metrics:
                self.history['val_recall'].append(val_metrics['R@1'])
            
            # 更新学习率
            self.scheduler.step()
            lr = self.optimizer.param_groups[0]['lr']
            
            # 更新难负样本 (如果使用HardNegativeScan2CADDataset)
            if hasattr(self.train_dataset, 'update_hard_negatives') and (epoch + 1) % 10 == 0:
                logger.info("更新难负样本...")
                self.train_dataset.update_hard_negatives(self.model, str(self.device))
            
            # 日志
            log_msg = f"Epoch {epoch+1}/{self.epochs} - Loss: {train_loss:.4f} - LR: {lr:.6f}"
            if val_metrics:
                log_msg += f" - R@1: {val_metrics['R@1']:.4f} - R@5: {val_metrics['R@5']:.4f} - R@10: {val_metrics['R@10']:.4f}"
            logger.info(log_msg)
            
            # 保存最佳模型
            if val_metrics and val_metrics['R@1'] > self.best_r1_recall:
                self.best_r1_recall = val_metrics['R@1']
                self.best_r5_recall = val_metrics['R@5']
                self.save_checkpoint('best.pth', epoch, val_metrics)
                logger.info(f"保存最佳模型，R@1: {self.best_r1_recall:.4f}  R@5: {self.best_r5_recall:.4f}")
            
            # 定期保存
            if (epoch + 1) % 20 == 0:
                self.save_checkpoint(f'epoch_{epoch+1}.pth', epoch, val_metrics)
        
        # 保存最终模型
        self.save_checkpoint('final.pth', self.epochs - 1, val_metrics)
        logger.info(f"训练完成! 最佳 R@1: {self.best_r1_recall:.4f}")
    
    def save_checkpoint(self, filename: str, epoch: int, metrics: Dict = None):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_r1_recall': self.best_r1_recall,
            'metrics': metrics,
            'history': self.history
        }
        torch.save(checkpoint, self.save_dir / filename)


# ==================== 主函数 ====================

def main():
    parser = argparse.ArgumentParser(description='Scan-to-CAD 匹配训练')
    
    # 数据参数
    parser.add_argument('--cad_dir', type=str, required=True, help='CAD模型目录')
    parser.add_argument('--scan_dir', type=str, required=True, help='扫描数据目录')
    parser.add_argument('--val_cad_dir', type=str, default=None, help='验证集CAD目录')
    parser.add_argument('--val_scan_dir', type=str, default=None, help='验证集扫描目录')
    
    # 模型参数
    parser.add_argument('--model', type=str, default='dgcnn', 
                        choices=['pointnet', 'pointnet2', 'dgcnn'],
                        help='模型类型')
    parser.add_argument('--embedding_dim', type=int, default=1024, help='特征维度')
    parser.add_argument('--k', type=int, default=40, help='DGCNN K值')
    
    # 训练参数
    parser.add_argument('--num_points', type=int, default=6144, help='采样点数')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    parser.add_argument('--epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率')
    parser.add_argument('--margin', type=float, default=0.3, help='Triplet Loss margin')
    
    # 其他参数
    parser.add_argument('--save_dir', type=str, default='checkpoints', help='保存目录')
    parser.add_argument('--device', type=str, default='auto', help='计算设备')
    parser.add_argument('--hard_negative', action='store_true', help='使用难负样本挖掘')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点')
    
    args = parser.parse_args()
    
    # 打印配置
    logger.info("=" * 60)
    logger.info("Scan-to-CAD 匹配训练")
    logger.info("=" * 60)
    for k, v in vars(args).items():
        logger.info(f"  {k}: {v}")
    logger.info("=" * 60)
    
    # 创建数据集
    if args.hard_negative:
        train_dataset = HardNegativeScan2CADDataset(
            cad_dir=args.cad_dir,
            scan_dir=args.scan_dir,
            num_points=args.num_points,
            augment=True
        )
    else:
        train_dataset = Scan2CADDataset(
            cad_dir=args.cad_dir,
            scan_dir=args.scan_dir,
            num_points=args.num_points,
            augment=True
        )
    
    # 验证集
    val_dataset = None
    if args.val_cad_dir and args.val_scan_dir:
        val_dataset = Scan2CADDataset(
            cad_dir=args.val_cad_dir,
            scan_dir=args.val_scan_dir,
            num_points=args.num_points,
            augment=False
        )
    elif args.val_cad_dir is None and args.val_scan_dir is None:
        # 使用训练集作为验证集
        val_dataset = Scan2CADDataset(
            cad_dir=args.cad_dir,
            scan_dir=args.scan_dir,
            num_points=args.num_points,
            augment=False
        )
    
    # 创建模型
    model = create_model(
        model_type=args.model,
        embedding_dim=args.embedding_dim,
        k=args.k
    )
    
    # 打印模型信息
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {total_params:,}")
    
    # 恢复训练
    if args.resume:
        checkpoint = torch.load(args.resume)
        print(f"\n恢复训练 from: {args.resume} \n")
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"从 {args.resume} 恢复训练")
    
    # 创建训练器
    trainer = Scan2CADTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        batch_size=args.batch_size,
        lr=args.lr,
        margin=args.margin,
        epochs=args.epochs,
        device=args.device,
        save_dir=args.save_dir,
        use_hard_mining=args.hard_negative
    )
    
    # 开始训练
    trainer.train()


if __name__ == '__main__':
    main()
