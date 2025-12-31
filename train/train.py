#!/usr/bin/env python3
"""
CAD Model Matching - Training Module
支持多种损失函数和训练策略的完整训练脚本
"""

import os
import sys
import yaml
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam, AdamW, SGD
from torch.optim.lr_scheduler import CosineAnnealingLR, StepLR, OneCycleLR
from torch.cuda.amp import GradScaler, autocast

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models import create_model
from preprocessing.point_sampler import PointSampler, DataAugmentor


# ==================== Losses ====================

class TripletLoss(nn.Module):
    """
    Triplet Loss for metric learning
    L = max(0, d(a,p) - d(a,n) + margin)
    """
    def __init__(self, margin: float = 0.2, distance: str = 'euclidean'):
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
        else:
            raise ValueError(f"Unknown distance: {self.distance}")
        
        loss = F.relu(pos_dist - neg_dist + self.margin)
        return loss.mean()


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for pair-wise learning
    L = y * d^2 + (1-y) * max(0, margin - d)^2
    """
    def __init__(self, margin: float = 1.0):
        super().__init__()
        self.margin = margin
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor, 
                label: torch.Tensor) -> torch.Tensor:
        dist = F.pairwise_distance(x1, x2, p=2)
        loss = label * dist.pow(2) + (1 - label) * F.relu(self.margin - dist).pow(2)
        return loss.mean()


class NTXentLoss(nn.Module):
    """
    Normalized Temperature-scaled Cross Entropy Loss (SimCLR)
    用于自监督对比学习
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        batch_size = z_i.shape[0]
        
        # Normalize embeddings
        z_i = F.normalize(z_i, dim=1)
        z_j = F.normalize(z_j, dim=1)
        
        # Concatenate embeddings
        z = torch.cat([z_i, z_j], dim=0)  # [2B, D]
        
        # Compute similarity matrix
        sim = torch.mm(z, z.t()) / self.temperature  # [2B, 2B]
        
        # Mask out self-similarity
        mask = torch.eye(2 * batch_size, device=z.device).bool()
        sim.masked_fill_(mask, float('-inf'))
        
        # Positive pairs: (i, i+B) and (i+B, i)
        pos_mask = torch.zeros(2 * batch_size, 2 * batch_size, device=z.device)
        pos_mask[:batch_size, batch_size:] = torch.eye(batch_size, device=z.device)
        pos_mask[batch_size:, :batch_size] = torch.eye(batch_size, device=z.device)
        
        # Cross entropy loss
        labels = pos_mask.argmax(dim=1)
        loss = F.cross_entropy(sim, labels)
        
        return loss


class ArcFaceLoss(nn.Module):
    """
    ArcFace Loss for enhanced angular margin
    """
    def __init__(self, num_classes: int, embedding_dim: int,
                 scale: float = 30.0, margin: float = 0.5):
        super().__init__()
        self.num_classes = num_classes
        self.scale = scale
        self.margin = margin
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
    
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # Normalize
        embeddings = F.normalize(embeddings, dim=1)
        weight = F.normalize(self.weight, dim=1)
        
        # Cosine similarity
        cos_theta = F.linear(embeddings, weight)
        cos_theta = cos_theta.clamp(-1 + 1e-7, 1 - 1e-7)
        
        # Arc margin
        theta = torch.acos(cos_theta)
        target_theta = theta + self.margin
        
        # One-hot encoding
        one_hot = torch.zeros_like(cos_theta)
        one_hot.scatter_(1, labels.view(-1, 1), 1)
        
        # Apply margin
        output = cos_theta * (1 - one_hot) + torch.cos(target_theta) * one_hot
        output *= self.scale
        
        return F.cross_entropy(output, labels)


class CenterLoss(nn.Module):
    """
    Center Loss - 最小化类内距离
    """
    def __init__(self, num_classes: int, embedding_dim: int):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, embedding_dim))
    
    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        centers_batch = self.centers[labels]
        loss = F.mse_loss(embeddings, centers_batch)
        return loss


# ==================== Datasets ====================

class CADDataset(Dataset):
    """
    CAD模型数据集
    支持分类和度量学习
    """
    def __init__(self, data_dir: str, split: str = 'train',
                 num_points: int = 2048, use_normals: bool = True,
                 augment: bool = True):
        self.data_dir = Path(data_dir)
        self.split = split
        self.num_points = num_points
        self.use_normals = use_normals
        self.augment = augment and split == 'train'
        
        self.sampler = PointSampler(num_points)
        self.augmentor = DataAugmentor() if self.augment else None
        
        self._load_data()
    
    def _load_data(self):
        """加载数据列表和标签"""
        self.samples = []
        self.labels = []
        self.class_to_idx = {}
        
        # 假设数据按类别存放在子文件夹中
        split_file = self.data_dir / f'{self.split}.txt'
        
        if split_file.exists():
            with open(split_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        filepath, label = parts[0], parts[1]
                        if label not in self.class_to_idx:
                            self.class_to_idx[label] = len(self.class_to_idx)
                        self.samples.append(self.data_dir / filepath)
                        self.labels.append(self.class_to_idx[label])
        else:
            # 自动扫描目录
            for class_dir in sorted(self.data_dir.iterdir()):
                if class_dir.is_dir():
                    class_name = class_dir.name
                    if class_name not in self.class_to_idx:
                        self.class_to_idx[class_name] = len(self.class_to_idx)
                    
                    for file_path in class_dir.glob('*'):
                        if file_path.suffix.lower() in ['.ply', '.obj', '.stl', '.off', '.npy']:
                            self.samples.append(file_path)
                            self.labels.append(self.class_to_idx[class_name])
        
        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        logging.info(f"Loaded {len(self.samples)} samples, {len(self.class_to_idx)} classes")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        filepath = self.samples[idx]
        label = self.labels[idx]
        
        # Load point cloud
        if filepath.suffix == '.npy':
            points = np.load(filepath)
        else:
            points = self.sampler.sample_from_mesh(str(filepath))
        
        # Ensure correct number of points
        if len(points) > self.num_points:
            indices = np.random.choice(len(points), self.num_points, replace=False)
            points = points[indices]
        elif len(points) < self.num_points:
            indices = np.random.choice(len(points), self.num_points, replace=True)
            points = points[indices]
        
        # Augmentation
        if self.augment and self.augmentor:
            points = self.augmentor.augment(points)
        
        # Normalize
        centroid = points[:, :3].mean(axis=0)
        points[:, :3] -= centroid
        max_dist = np.max(np.linalg.norm(points[:, :3], axis=1))
        points[:, :3] /= max_dist + 1e-8
        
        # Select channels
        if self.use_normals and points.shape[1] >= 6:
            points = points[:, :6]
        else:
            points = points[:, :3]
        
        return torch.FloatTensor(points), label


class TripletCADDataset(Dataset):
    """
    三元组数据集 - 用于Triplet Loss训练
    """
    def __init__(self, base_dataset: CADDataset):
        self.base = base_dataset
        
        # 建立类别索引
        self.class_indices = {}
        for idx, label in enumerate(self.base.labels):
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)
    
    def __len__(self):
        return len(self.base)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        anchor, anchor_label = self.base[idx]
        
        # Positive: same class
        pos_indices = self.class_indices[anchor_label]
        pos_idx = np.random.choice([i for i in pos_indices if i != idx])
        positive, _ = self.base[pos_idx]
        
        # Negative: different class
        neg_labels = [l for l in self.class_indices.keys() if l != anchor_label]
        neg_label = np.random.choice(neg_labels)
        neg_idx = np.random.choice(self.class_indices[neg_label])
        negative, _ = self.base[neg_idx]
        
        return anchor, positive, negative


class PairCADDataset(Dataset):
    """
    对比学习数据集 - 用于Contrastive Loss
    """
    def __init__(self, base_dataset: CADDataset, pairs_per_sample: int = 2):
        self.base = base_dataset
        self.pairs_per_sample = pairs_per_sample
        
        self.class_indices = {}
        for idx, label in enumerate(self.base.labels):
            if label not in self.class_indices:
                self.class_indices[label] = []
            self.class_indices[label].append(idx)
    
    def __len__(self):
        return len(self.base) * self.pairs_per_sample
    
    def __getitem__(self, idx: int):
        anchor_idx = idx // self.pairs_per_sample
        is_positive = (idx % self.pairs_per_sample) == 0
        
        anchor, anchor_label = self.base[anchor_idx]
        
        if is_positive:
            # Positive pair
            pos_indices = self.class_indices[anchor_label]
            pair_idx = np.random.choice([i for i in pos_indices if i != anchor_idx])
            pair, _ = self.base[pair_idx]
            label = 1.0
        else:
            # Negative pair
            neg_labels = [l for l in self.class_indices.keys() if l != anchor_label]
            neg_label = np.random.choice(neg_labels)
            pair_idx = np.random.choice(self.class_indices[neg_label])
            pair, _ = self.base[pair_idx]
            label = 0.0
        
        return anchor, pair, torch.tensor(label)


# ==================== Trainer ====================

class CADTrainer:
    """
    完整的训练管理器
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Setup logging
        self._setup_logging()
        
        # Initialize components
        self._init_model()
        self._init_datasets()
        self._init_criterion()
        self._init_optimizer()
        
        # Training state
        self.current_epoch = 0
        self.best_metric = 0.0
        self.scaler = GradScaler() if config.get('use_amp', True) else None
    
    def _setup_logging(self):
        """配置日志"""
        log_dir = Path(self.config.get('log_dir', 'logs'))
        log_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        log_file = log_dir / f'train_{timestamp}.log'
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def _init_model(self):
        """初始化模型"""
        model_config = self.config['model']
        self.model = create_model(
            model_type=model_config['type'],
            embedding_dim=model_config.get('embedding_dim', 512),
            input_channels=model_config.get('input_channels', 3),
            k=model_config.get('k', 20)
        )
        self.model = self.model.to(self.device)
        
        # Multi-GPU support
        if torch.cuda.device_count() > 1:
            self.logger.info(f"Using {torch.cuda.device_count()} GPUs")
            self.model = nn.DataParallel(self.model)
        
        # Load pretrained weights
        if self.config.get('pretrained'):
            self._load_checkpoint(self.config['pretrained'])
    
    def _init_datasets(self):
        """初始化数据集"""
        data_config = self.config['data']
        
        train_dataset = CADDataset(
            data_dir=data_config['train_dir'],
            split='train',
            num_points=data_config.get('num_points', 2048),
            use_normals=data_config.get('use_normals', True),
            augment=True
        )
        
        val_dataset = CADDataset(
            data_dir=data_config.get('val_dir', data_config['train_dir']),
            split='val',
            num_points=data_config.get('num_points', 2048),
            use_normals=data_config.get('use_normals', True),
            augment=False
        )
        
        # Wrap with triplet/pair dataset if needed
        loss_type = self.config['training'].get('loss_type', 'triplet')
        if loss_type == 'triplet':
            train_dataset = TripletCADDataset(train_dataset)
        elif loss_type == 'contrastive':
            train_dataset = PairCADDataset(train_dataset)
        
        self.train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=True,
            num_workers=self.config['training'].get('num_workers', 4),
            pin_memory=True,
            drop_last=True
        )
        
        self.val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['training']['batch_size'],
            shuffle=False,
            num_workers=self.config['training'].get('num_workers', 4),
            pin_memory=True
        )
        
        self.num_classes = len(val_dataset.class_to_idx) if hasattr(val_dataset, 'class_to_idx') \
                          else len(val_dataset.base.class_to_idx)
    
    def _init_criterion(self):
        """初始化损失函数"""
        loss_config = self.config['training']
        loss_type = loss_config.get('loss_type', 'triplet')
        
        if loss_type == 'triplet':
            self.criterion = TripletLoss(
                margin=loss_config.get('margin', 0.2),
                distance=loss_config.get('distance', 'euclidean')
            )
        elif loss_type == 'contrastive':
            self.criterion = ContrastiveLoss(
                margin=loss_config.get('margin', 1.0)
            )
        elif loss_type == 'ntxent':
            self.criterion = NTXentLoss(
                temperature=loss_config.get('temperature', 0.07)
            )
        elif loss_type == 'arcface':
            self.criterion = ArcFaceLoss(
                num_classes=self.num_classes,
                embedding_dim=self.config['model']['embedding_dim'],
                scale=loss_config.get('scale', 30.0),
                margin=loss_config.get('margin', 0.5)
            ).to(self.device)
        elif loss_type == 'center':
            self.criterion = CenterLoss(
                num_classes=self.num_classes,
                embedding_dim=self.config['model']['embedding_dim']
            ).to(self.device)
        else:
            self.criterion = nn.CrossEntropyLoss()
    
    def _init_optimizer(self):
        """初始化优化器和调度器"""
        opt_config = self.config['training']
        
        # Optimizer
        opt_type = opt_config.get('optimizer', 'adamw')
        lr = opt_config.get('lr', 0.001)
        weight_decay = opt_config.get('weight_decay', 0.0001)
        
        params = list(self.model.parameters())
        if hasattr(self.criterion, 'parameters'):
            params += list(self.criterion.parameters())
        
        if opt_type == 'adam':
            self.optimizer = Adam(params, lr=lr, weight_decay=weight_decay)
        elif opt_type == 'adamw':
            self.optimizer = AdamW(params, lr=lr, weight_decay=weight_decay)
        elif opt_type == 'sgd':
            self.optimizer = SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {opt_type}")
        
        # Scheduler
        sched_type = opt_config.get('scheduler', 'cosine')
        epochs = opt_config.get('epochs', 200)
        
        if sched_type == 'cosine':
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=epochs, eta_min=1e-6)
        elif sched_type == 'step':
            self.scheduler = StepLR(self.optimizer, step_size=50, gamma=0.1)
        elif sched_type == 'onecycle':
            self.scheduler = OneCycleLR(
                self.optimizer, max_lr=lr,
                epochs=epochs, steps_per_epoch=len(self.train_loader)
            )
        else:
            self.scheduler = None
    
    def train_epoch(self) -> Dict[str, float]:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        loss_type = self.config['training'].get('loss_type', 'triplet')
        
        for batch in self.train_loader:
            self.optimizer.zero_grad()
            
            if loss_type == 'triplet':
                anchor, positive, negative = batch
                anchor = anchor.to(self.device).transpose(1, 2)  # [B, C, N]
                positive = positive.to(self.device).transpose(1, 2)
                negative = negative.to(self.device).transpose(1, 2)
                
                with autocast(enabled=self.scaler is not None):
                    anchor_emb = self.model(anchor)
                    pos_emb = self.model(positive)
                    neg_emb = self.model(negative)
                    loss = self.criterion(anchor_emb, pos_emb, neg_emb)
            
            elif loss_type == 'contrastive':
                x1, x2, label = batch
                x1 = x1.to(self.device).transpose(1, 2)
                x2 = x2.to(self.device).transpose(1, 2)
                label = label.to(self.device)
                
                with autocast(enabled=self.scaler is not None):
                    emb1 = self.model(x1)
                    emb2 = self.model(x2)
                    loss = self.criterion(emb1, emb2, label)
            
            else:  # Classification-based
                points, labels = batch
                points = points.to(self.device).transpose(1, 2)
                labels = labels.to(self.device)
                
                with autocast(enabled=self.scaler is not None):
                    embeddings = self.model(points)
                    loss = self.criterion(embeddings, labels)
            
            # Backward
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            
            # OneCycle scheduler step per batch
            if isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()
        
        return {'loss': total_loss / num_batches}
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """验证模型"""
        self.model.eval()
        
        embeddings_list = []
        labels_list = []
        
        for batch in self.val_loader:
            points, labels = batch
            points = points.to(self.device).transpose(1, 2)
            
            emb = self.model(points)
            embeddings_list.append(emb.cpu())
            labels_list.append(labels)
        
        embeddings = torch.cat(embeddings_list, dim=0)
        labels = torch.cat(labels_list, dim=0)
        
        # Compute retrieval metrics
        metrics = self._compute_retrieval_metrics(embeddings, labels)
        
        return metrics
    
    def _compute_retrieval_metrics(self, embeddings: torch.Tensor, 
                                   labels: torch.Tensor) -> Dict[str, float]:
        """计算检索指标"""
        embeddings = F.normalize(embeddings, dim=1)
        
        # Compute similarity matrix
        sim_matrix = torch.mm(embeddings, embeddings.t())
        
        # For each sample, find top-K similar samples
        k_values = [1, 5, 10]
        recall_at_k = {f'R@{k}': 0.0 for k in k_values}
        map_score = 0.0
        
        n_samples = len(labels)
        
        for i in range(n_samples):
            # Exclude self
            sim_scores = sim_matrix[i].clone()
            sim_scores[i] = float('-inf')
            
            # Get sorted indices
            sorted_indices = torch.argsort(sim_scores, descending=True)
            
            # Check if same class
            query_label = labels[i]
            retrieved_labels = labels[sorted_indices]
            correct = (retrieved_labels == query_label)
            
            # Recall@K
            for k in k_values:
                if correct[:k].any():
                    recall_at_k[f'R@{k}'] += 1.0
            
            # Mean Average Precision
            num_relevant = (labels == query_label).sum().item() - 1
            if num_relevant > 0:
                precisions = []
                relevant_count = 0
                for j, is_correct in enumerate(correct[:num_relevant * 2]):
                    if is_correct:
                        relevant_count += 1
                        precisions.append(relevant_count / (j + 1))
                if precisions:
                    map_score += np.mean(precisions)
        
        for k in k_values:
            recall_at_k[f'R@{k}'] /= n_samples
        
        map_score /= n_samples
        
        return {**recall_at_k, 'mAP': map_score}
    
    def train(self):
        """完整训练流程"""
        epochs = self.config['training']['epochs']
        save_dir = Path(self.config.get('save_dir', 'checkpoints'))
        save_dir.mkdir(parents=True, exist_ok=True)
        
        self.logger.info(f"Starting training for {epochs} epochs")
        self.logger.info(f"Model: {self.config['model']['type']}")
        self.logger.info(f"Loss: {self.config['training'].get('loss_type', 'triplet')}")
        
        for epoch in range(self.current_epoch, epochs):
            self.current_epoch = epoch
            
            # Train
            train_metrics = self.train_epoch()
            
            # Validate
            val_metrics = self.validate()
            
            # Scheduler step
            if self.scheduler and not isinstance(self.scheduler, OneCycleLR):
                self.scheduler.step()
            
            # Logging
            lr = self.optimizer.param_groups[0]['lr']
            self.logger.info(
                f"Epoch {epoch+1}/{epochs} - "
                f"Loss: {train_metrics['loss']:.4f} - "
                f"R@1: {val_metrics['R@1']:.4f} - "
                f"mAP: {val_metrics['mAP']:.4f} - "
                f"LR: {lr:.6f}"
            )
            
            # Save checkpoint
            is_best = val_metrics['R@1'] > self.best_metric
            if is_best:
                self.best_metric = val_metrics['R@1']
            
            self._save_checkpoint(save_dir, is_best)
        
        self.logger.info(f"Training completed. Best R@1: {self.best_metric:.4f}")
    
    def _save_checkpoint(self, save_dir: Path, is_best: bool):
        """保存检查点"""
        model_state = self.model.module.state_dict() if isinstance(self.model, nn.DataParallel) \
                     else self.model.state_dict()
        
        checkpoint = {
            'epoch': self.current_epoch,
            'model_state_dict': model_state,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_metric': self.best_metric,
            'config': self.config
        }
        
        if self.scheduler:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # Save latest
        torch.save(checkpoint, save_dir / 'latest.pth')
        
        # Save best
        if is_best:
            torch.save(checkpoint, save_dir / 'best.pth')
        
        # Save periodic
        if (self.current_epoch + 1) % 20 == 0:
            torch.save(checkpoint, save_dir / f'epoch_{self.current_epoch + 1}.pth')
    
    def _load_checkpoint(self, path: str):
        """加载检查点"""
        checkpoint = torch.load(path, map_location=self.device)
        
        model = self.model.module if isinstance(self.model, nn.DataParallel) else self.model
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.current_epoch = checkpoint.get('epoch', 0)
        self.best_metric = checkpoint.get('best_metric', 0.0)
        
        self.logger.info(f"Loaded checkpoint from {path}, epoch {self.current_epoch}")


def main():
    parser = argparse.ArgumentParser(description='Train CAD matching model')
    parser.add_argument('--config', type=str, required=True, help='Config file path')
    parser.add_argument('--resume', type=str, default=None, help='Resume from checkpoint')
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    if args.resume:
        config['pretrained'] = args.resume
    
    # Train
    trainer = CADTrainer(config)
    trainer.train()


if __name__ == '__main__':
    main()
