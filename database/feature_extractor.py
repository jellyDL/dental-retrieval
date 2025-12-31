"""
特征提取器模块
从CAD模型数据库中批量提取特征向量
"""

import os
import sys
import argparse
import numpy as np
import torch
import h5py
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from tqdm import tqdm

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from models import get_model, DGCNN, PointNet2, PointNet
from preprocessing import PointSampler, MeshProcessor


class FeatureExtractor:
    """CAD模型特征提取器"""
    
    def __init__(self, 
                 model_type: str = 'dgcnn',
                 embedding_dim: int = 512,
                 num_points: int = 2048,
                 use_normals: bool = False,
                 checkpoint: str = None,
                 device: str = 'cuda'):
        """
        Args:
            model_type: 模型类型 ('pointnet', 'pointnet2', 'dgcnn')
            embedding_dim: 特征向量维度
            num_points: 每个模型采样的点数
            use_normals: 是否使用法向量
            checkpoint: 预训练模型路径
            device: 运行设备
        """
        self.model_type = model_type
        self.embedding_dim = embedding_dim
        self.num_points = num_points
        self.use_normals = use_normals
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        
        print("self.num_points: ", self.num_points)
        
        # 创建模型
        self._create_model()
        
        # 加载预训练权重
        if checkpoint:
            self._load_checkpoint(checkpoint)
        
        # 创建采样器和处理器
        self.sampler = PointSampler(
            num_points=num_points, 
            use_normals=use_normals, 
            normalize=True
        )
        self.processor = MeshProcessor()
        
        print(f"FeatureExtractor initialized:")
        print(f"  - Model: {model_type}")
        print(f"  - Embedding dim: {embedding_dim}")
        print(f"  - Num points: {num_points}")
        print(f"  - Device: {self.device}")

    def _create_model(self):
        """创建特征提取模型"""
        input_dim = 6 if self.use_normals else 3
        
        if self.model_type == 'pointnet':
            self.model = PointNet(
                embedding_dim=self.embedding_dim,
                feature_transform=True,
                input_dim=input_dim
            )
        elif self.model_type == 'pointnet2':
            self.model = PointNet2(
                embedding_dim=self.embedding_dim,
                use_normals=self.use_normals,
                use_msg=True
            )
        elif self.model_type == 'dgcnn':
            self.model = DGCNN(
                embedding_dim=self.embedding_dim,
                k=20,
                emb_dims=1024
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        self.model = self.model.to(self.device)
        self.model.eval()

    def _load_checkpoint(self, checkpoint: str):
        """加载预训练模型"""
        if not os.path.exists(checkpoint):
            print(f"Warning: Checkpoint not found: {checkpoint}")
            return
        
        state_dict = torch.load(checkpoint, map_location=self.device)
        if 'model_state_dict' in state_dict:
            state_dict = state_dict['model_state_dict']
        
        # 处理可能的key不匹配
        try:
            self.model.load_state_dict(state_dict)
            print(f"Loaded checkpoint: {checkpoint}")
        except Exception as e:
            print(f"Warning: Failed to load checkpoint: {e}")

    def extract_single(self, filepath: str) -> np.ndarray:
        """
        提取单个模型的特征向量
        Args:
            filepath: 模型文件路径
        Returns:
            embedding: 特征向量 [embedding_dim]
        """
        # 采样点云
        try:
            points, normals = self.sampler.sample_from_mesh(filepath)
        except Exception as e:
            print(f"Error sampling {filepath}: {e}")
            return None
        
        # 准备输入
        if self.use_normals and normals is not None:
            point_cloud = np.concatenate([points, normals], axis=1)
        else:
            point_cloud = points
        
        # 转换为tensor
        point_cloud = torch.from_numpy(point_cloud).float()
        point_cloud = point_cloud.transpose(0, 1).unsqueeze(0)  # [1, C, N]
        point_cloud = point_cloud.to(self.device)
        
        # 提取特征
        with torch.no_grad():
            embedding = self.model.get_embedding(point_cloud)
        
        return embedding.cpu().numpy().flatten()

    def extract_batch(self, filepaths: List[str], 
                      batch_size: int = 32) -> Tuple[np.ndarray, List[str]]:
        """
        批量提取特征向量
        Args:
            filepaths: 模型文件路径列表
            batch_size: 批处理大小
        Returns:
            embeddings: 特征向量矩阵 [N, embedding_dim]
            valid_files: 成功处理的文件列表
        """
        embeddings = []
        valid_files = []
        failed_files = []
        
        # 预处理所有点云
        point_clouds = []
        for filepath in tqdm(filepaths, desc="Preprocessing"):
            try:
                points, normals = self.sampler.sample_from_mesh(filepath)
                if self.use_normals and normals is not None:
                    pc = np.concatenate([points, normals], axis=1)
                else:
                    pc = points
                point_clouds.append(pc)
                valid_files.append(filepath)
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
                failed_files.append(filepath)
        
        # 批量提取特征
        num_samples = len(point_clouds)
        for i in tqdm(range(0, num_samples, batch_size), desc="Extracting features"):
            batch = point_clouds[i:i+batch_size]
            
            # 转换为tensor
            batch_tensor = torch.from_numpy(np.stack(batch)).float()
            batch_tensor = batch_tensor.transpose(1, 2)  # [B, C, N]
            batch_tensor = batch_tensor.to(self.device)
            
            # 提取特征
            with torch.no_grad():
                batch_embeddings = self.model.get_embedding(batch_tensor)
            
            embeddings.append(batch_embeddings.cpu().numpy())
        
        embeddings = np.vstack(embeddings)
        
        print(f"Extracted features for {len(valid_files)} models")
        if failed_files:
            print(f"Failed to process {len(failed_files)} models")
        
        return embeddings, valid_files

    def save_features(self, embeddings: np.ndarray, 
                      filenames: List[str], 
                      output_path: str):
        """
        保存特征到HDF5文件
        Args:
            embeddings: 特征向量矩阵 [N, embedding_dim]
            filenames: 对应的文件名列表
            output_path: 输出文件路径
        """
        with h5py.File(output_path, 'w') as f:
            # 保存特征向量
            f.create_dataset('embeddings', data=embeddings)
            
            # 保存文件名
            dt = h5py.special_dtype(vlen=str)
            filenames_ds = f.create_dataset('filenames', (len(filenames),), dtype=dt)
            for i, name in enumerate(filenames):
                filenames_ds[i] = name
            
            # 保存元信息
            f.attrs['model_type'] = self.model_type
            f.attrs['embedding_dim'] = self.embedding_dim
            f.attrs['num_points'] = self.num_points
            f.attrs['use_normals'] = self.use_normals
            f.attrs['num_samples'] = len(filenames)
        
        print(f"Features saved to: {output_path}")

    @staticmethod
    def load_features(filepath: str) -> Tuple[np.ndarray, List[str], Dict]:
        """
        加载特征文件
        Args:
            filepath: HDF5文件路径
        Returns:
            embeddings: 特征向量矩阵
            filenames: 文件名列表
            metadata: 元信息
        """
        with h5py.File(filepath, 'r') as f:
            embeddings = f['embeddings'][:]
            filenames = [f['filenames'][i].decode() if isinstance(f['filenames'][i], bytes) 
                        else f['filenames'][i] for i in range(len(f['filenames']))]
            
            metadata = {
                'model_type': f.attrs.get('model_type', 'unknown'),
                'embedding_dim': f.attrs.get('embedding_dim', embeddings.shape[1]),
                'num_points': f.attrs.get('num_points', 2048),
                'use_normals': f.attrs.get('use_normals', False),
                'num_samples': f.attrs.get('num_samples', len(filenames))
            }
        
        return embeddings, filenames, metadata


def find_model_files(directory: str, 
                     extensions: List[str] = None) -> List[str]:
    """
    查找目录中的所有模型文件
    Args:
        directory: 目录路径
        extensions: 支持的文件扩展名
    Returns:
        filepaths: 文件路径列表
    """
    if extensions is None:
        extensions = ['.obj', '.ply', '.stl', '.off', '.step', '.stp', '.iges', '.igs']
    
    filepaths = []
    for ext in extensions:
        filepaths.extend(Path(directory).rglob(f'*{ext}'))
        filepaths.extend(Path(directory).rglob(f'*{ext.upper()}'))
    
    return [str(p) for p in filepaths]


def main():
    parser = argparse.ArgumentParser(description='Extract features from CAD models')
    parser.add_argument('--cad_dir', type=str, required=True,
                        help='Directory containing CAD models')
    parser.add_argument('--output', type=str, default='features.h5',
                        help='Output HDF5 file path')
    parser.add_argument('--model_type', type=str, default='dgcnn',
                        choices=['pointnet', 'pointnet2', 'dgcnn'],
                        help='Feature extraction model type')
    parser.add_argument('--embedding_dim', type=int, default=1024,
                        help='Embedding dimension')
    parser.add_argument('--num_points', type=int, default=6144,
                        help='Number of points to sample')
    parser.add_argument('--use_normals', action='store_true',
                        help='Use point normals')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Pretrained model checkpoint')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='Batch size for feature extraction')
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # 查找模型文件
    print(f"Scanning directory: {args.cad_dir}")
    filepaths = find_model_files(args.cad_dir)
    print(f"Found {len(filepaths)} model files")
    
    if len(filepaths) == 0:
        print("No model files found!")
        return
    
    # 创建特征提取器
    extractor = FeatureExtractor(
        model_type=args.model_type,
        embedding_dim=args.embedding_dim,
        num_points=args.num_points,
        use_normals=args.use_normals,
        checkpoint=args.checkpoint,
        device=args.device
    )
    
    # 提取特征
    embeddings, valid_files = extractor.extract_batch(
        filepaths, 
        batch_size=args.batch_size
    )
    
    # 保存特征
    extractor.save_features(embeddings, valid_files, args.output)


if __name__ == "__main__":
    main()
