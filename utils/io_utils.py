"""
IO工具模块
文件读写、格式转换等功能
"""

import os
import json
import pickle
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, List, Any, Optional, Union, Tuple
import warnings

try:
    import h5py
    HAS_H5PY = True
except ImportError:
    HAS_H5PY = False

try:
    import trimesh
    HAS_TRIMESH = True
except ImportError:
    HAS_TRIMESH = False

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False


class ConfigLoader:
    """配置文件加载器"""
    
    @staticmethod
    def load_yaml(path: str) -> Dict[str, Any]:
        """加载YAML配置文件"""
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def save_yaml(config: Dict[str, Any], path: str):
        """保存YAML配置文件"""
        with open(path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True)
    
    @staticmethod
    def load_json(path: str) -> Dict[str, Any]:
        """加载JSON配置文件"""
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    
    @staticmethod
    def save_json(config: Dict[str, Any], path: str, indent: int = 2):
        """保存JSON配置文件"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(config, f, indent=indent, ensure_ascii=False)


class PointCloudIO:
    """点云数据IO"""
    
    @staticmethod
    def load_points(path: str) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        加载点云文件
        
        Args:
            path: 文件路径 (支持 .ply, .pcd, .xyz, .npy, .npz, .txt)
            
        Returns:
            (points, colors, normals) - 颜色和法线可能为None
        """
        ext = Path(path).suffix.lower()
        
        points = None
        colors = None
        normals = None
        
        if ext == '.npy':
            data = np.load(path)
            if data.shape[1] >= 3:
                points = data[:, :3]
            if data.shape[1] >= 6:
                normals = data[:, 3:6]
            if data.shape[1] >= 9:
                colors = data[:, 6:9]
                
        elif ext == '.npz':
            data = np.load(path)
            points = data.get('points', data.get('xyz', None))
            normals = data.get('normals', None)
            colors = data.get('colors', None)
            
        elif ext == '.txt' or ext == '.xyz':
            data = np.loadtxt(path)
            points = data[:, :3]
            if data.shape[1] >= 6:
                normals = data[:, 3:6]
                
        elif ext in ['.ply', '.pcd', '.obj', '.stl', '.off']:
            if HAS_OPEN3D:
                if ext == '.pcd':
                    pcd = o3d.io.read_point_cloud(path)
                else:
                    mesh = o3d.io.read_triangle_mesh(path)
                    pcd = mesh.sample_points_uniformly(number_of_points=10000)
                
                points = np.asarray(pcd.points)
                if pcd.has_colors():
                    colors = np.asarray(pcd.colors)
                if pcd.has_normals():
                    normals = np.asarray(pcd.normals)
                    
            elif HAS_TRIMESH:
                mesh = trimesh.load(path)
                if hasattr(mesh, 'vertices'):
                    points = np.array(mesh.vertices)
                else:
                    points = np.array(mesh.points) if hasattr(mesh, 'points') else None
            else:
                raise ImportError("需要安装open3d或trimesh来加载此格式")
        
        else:
            raise ValueError(f"不支持的文件格式: {ext}")
        
        return points, colors, normals
    
    @staticmethod
    def save_points(
        path: str,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None
    ):
        """
        保存点云文件
        
        Args:
            path: 输出路径
            points: 点坐标 (N, 3)
            colors: 颜色 (N, 3)
            normals: 法线 (N, 3)
        """
        ext = Path(path).suffix.lower()
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        if ext == '.npy':
            data = points
            if normals is not None:
                data = np.hstack([data, normals])
            if colors is not None:
                data = np.hstack([data, colors])
            np.save(path, data)
            
        elif ext == '.npz':
            save_dict = {'points': points}
            if normals is not None:
                save_dict['normals'] = normals
            if colors is not None:
                save_dict['colors'] = colors
            np.savez(path, **save_dict)
            
        elif ext == '.txt' or ext == '.xyz':
            data = points
            if normals is not None:
                data = np.hstack([data, normals])
            np.savetxt(path, data, fmt='%.6f')
            
        elif ext == '.ply' or ext == '.pcd':
            if HAS_OPEN3D:
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(points)
                if colors is not None:
                    pcd.colors = o3d.utility.Vector3dVector(colors)
                if normals is not None:
                    pcd.normals = o3d.utility.Vector3dVector(normals)
                o3d.io.write_point_cloud(path, pcd)
            else:
                raise ImportError("需要安装open3d来保存PLY/PCD格式")
        
        else:
            raise ValueError(f"不支持的输出格式: {ext}")


class FeatureIO:
    """特征向量IO"""
    
    @staticmethod
    def save_features_h5(
        path: str,
        features: np.ndarray,
        filenames: List[str],
        metadata: Optional[Dict[str, Any]] = None
    ):
        """
        保存特征到HDF5文件
        
        Args:
            path: 输出路径
            features: 特征矩阵 (N, D)
            filenames: 文件名列表
            metadata: 额外的元数据
        """
        if not HAS_H5PY:
            raise ImportError("需要安装h5py: pip install h5py")
        
        with h5py.File(path, 'w') as f:
            f.create_dataset('features', data=features, compression='gzip')
            f.create_dataset('filenames', data=np.array(filenames, dtype='S'))
            
            if metadata:
                for key, value in metadata.items():
                    if isinstance(value, (int, float, str)):
                        f.attrs[key] = value
                    elif isinstance(value, dict):
                        f.attrs[key] = json.dumps(value)
    
    @staticmethod
    def load_features_h5(path: str) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """
        从HDF5文件加载特征
        
        Returns:
            (features, filenames, metadata)
        """
        if not HAS_H5PY:
            raise ImportError("需要安装h5py: pip install h5py")
        
        with h5py.File(path, 'r') as f:
            features = f['features'][:]
            filenames = [fn.decode() if isinstance(fn, bytes) else fn 
                        for fn in f['filenames'][:]]
            
            metadata = {}
            for key, value in f.attrs.items():
                try:
                    metadata[key] = json.loads(value)
                except (json.JSONDecodeError, TypeError):
                    metadata[key] = value
        
        return features, filenames, metadata
    
    @staticmethod
    def save_features_npz(
        path: str,
        features: np.ndarray,
        filenames: List[str],
        **kwargs
    ):
        """保存特征到NPZ文件"""
        np.savez(
            path,
            features=features,
            filenames=np.array(filenames, dtype=object),
            **kwargs
        )
    
    @staticmethod
    def load_features_npz(path: str) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
        """从NPZ文件加载特征"""
        data = np.load(path, allow_pickle=True)
        features = data['features']
        filenames = list(data['filenames'])
        
        metadata = {k: data[k] for k in data.files if k not in ['features', 'filenames']}
        
        return features, filenames, metadata


class CheckpointIO:
    """模型检查点IO"""
    
    @staticmethod
    def save_checkpoint(
        path: str,
        model_state: Dict,
        optimizer_state: Optional[Dict] = None,
        epoch: int = 0,
        metrics: Optional[Dict[str, float]] = None,
        config: Optional[Dict] = None
    ):
        """
        保存训练检查点
        
        Args:
            path: 保存路径
            model_state: 模型状态字典
            optimizer_state: 优化器状态
            epoch: 当前epoch
            metrics: 评估指标
            config: 配置信息
        """
        import torch
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model_state,
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        if metrics is not None:
            checkpoint['metrics'] = metrics
        if config is not None:
            checkpoint['config'] = config
        
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        torch.save(checkpoint, path)
    
    @staticmethod
    def load_checkpoint(path: str, map_location: str = 'cpu') -> Dict[str, Any]:
        """
        加载训练检查点
        
        Args:
            path: 检查点路径
            map_location: 设备映射
            
        Returns:
            检查点字典
        """
        import torch
        return torch.load(path, map_location=map_location)


class DatasetIO:
    """数据集IO"""
    
    @staticmethod
    def scan_directory(
        root_dir: str,
        extensions: List[str] = ['.ply', '.obj', '.stl', '.pcd', '.off']
    ) -> Dict[str, List[str]]:
        """
        扫描目录获取所有3D模型文件
        
        Args:
            root_dir: 根目录
            extensions: 支持的扩展名
            
        Returns:
            {类别: [文件路径列表]}
        """
        result = {}
        root_path = Path(root_dir)
        
        # 检查是否有子目录（类别）
        subdirs = [d for d in root_path.iterdir() if d.is_dir()]
        
        if subdirs:
            # 有类别子目录
            for subdir in subdirs:
                category = subdir.name
                files = []
                for ext in extensions:
                    files.extend(subdir.glob(f'*{ext}'))
                    files.extend(subdir.glob(f'*{ext.upper()}'))
                
                if files:
                    result[category] = [str(f) for f in sorted(files)]
        else:
            # 没有子目录，所有文件为一类
            files = []
            for ext in extensions:
                files.extend(root_path.glob(f'*{ext}'))
                files.extend(root_path.glob(f'*{ext.upper()}'))
            
            if files:
                result['default'] = [str(f) for f in sorted(files)]
        
        return result
    
    @staticmethod
    def create_train_val_split(
        files_by_category: Dict[str, List[str]],
        val_ratio: float = 0.2,
        seed: int = 42
    ) -> Tuple[List[str], List[str], List[int], List[int]]:
        """
        创建训练/验证集划分
        
        Args:
            files_by_category: 按类别组织的文件
            val_ratio: 验证集比例
            seed: 随机种子
            
        Returns:
            (train_files, val_files, train_labels, val_labels)
        """
        np.random.seed(seed)
        
        train_files = []
        val_files = []
        train_labels = []
        val_labels = []
        
        for label_idx, (category, files) in enumerate(sorted(files_by_category.items())):
            n_files = len(files)
            n_val = max(1, int(n_files * val_ratio))
            
            indices = np.random.permutation(n_files)
            val_indices = indices[:n_val]
            train_indices = indices[n_val:]
            
            for idx in train_indices:
                train_files.append(files[idx])
                train_labels.append(label_idx)
            
            for idx in val_indices:
                val_files.append(files[idx])
                val_labels.append(label_idx)
        
        return train_files, val_files, train_labels, val_labels
    
    @staticmethod
    def create_manifest(
        files_by_category: Dict[str, List[str]],
        output_path: str
    ):
        """
        创建数据集清单文件
        
        Args:
            files_by_category: 按类别组织的文件
            output_path: 输出路径
        """
        manifest = {
            'categories': list(files_by_category.keys()),
            'num_categories': len(files_by_category),
            'total_files': sum(len(files) for files in files_by_category.values()),
            'files_by_category': {
                cat: {
                    'count': len(files),
                    'files': files
                }
                for cat, files in files_by_category.items()
            }
        }
        
        ConfigLoader.save_json(manifest, output_path)


def ensure_dir(path: str):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def get_file_hash(path: str, algorithm: str = 'md5') -> str:
    """计算文件哈希"""
    import hashlib
    
    hash_func = getattr(hashlib, algorithm)()
    
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            hash_func.update(chunk)
    
    return hash_func.hexdigest()


def find_files(
    root_dir: str,
    pattern: str = '*',
    recursive: bool = True
) -> List[str]:
    """
    查找匹配模式的文件
    
    Args:
        root_dir: 根目录
        pattern: 文件名模式
        recursive: 是否递归搜索
        
    Returns:
        文件路径列表
    """
    root_path = Path(root_dir)
    
    if recursive:
        files = list(root_path.rglob(pattern))
    else:
        files = list(root_path.glob(pattern))
    
    return [str(f) for f in sorted(files) if f.is_file()]


if __name__ == "__main__":
    # 测试IO功能
    print("测试IO工具...")
    
    # 测试点云IO
    print("\n1. 测试点云IO")
    points = np.random.randn(100, 3)
    normals = np.random.randn(100, 3)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    
    # 保存为NPY
    PointCloudIO.save_points('/tmp/test_cloud.npy', points, normals=normals)
    loaded_points, _, loaded_normals = PointCloudIO.load_points('/tmp/test_cloud.npy')
    print(f"NPY: 保存 {points.shape} -> 加载 {loaded_points.shape}")
    
    # 保存为NPZ
    PointCloudIO.save_points('/tmp/test_cloud.npz', points, normals=normals)
    loaded_points, _, loaded_normals = PointCloudIO.load_points('/tmp/test_cloud.npz')
    print(f"NPZ: 保存 {points.shape} -> 加载 {loaded_points.shape}")
    
    # 测试特征IO
    print("\n2. 测试特征IO")
    features = np.random.randn(50, 512).astype(np.float32)
    filenames = [f'model_{i:03d}.ply' for i in range(50)]
    
    FeatureIO.save_features_npz('/tmp/test_features.npz', features, filenames)
    loaded_features, loaded_names, _ = FeatureIO.load_features_npz('/tmp/test_features.npz')
    print(f"特征: 保存 {features.shape} -> 加载 {loaded_features.shape}")
    
    # 测试配置IO
    print("\n3. 测试配置IO")
    config = {
        'model': {'type': 'dgcnn', 'embedding_dim': 512},
        'training': {'batch_size': 32, 'lr': 0.001}
    }
    
    ConfigLoader.save_yaml(config, '/tmp/test_config.yaml')
    loaded_config = ConfigLoader.load_yaml('/tmp/test_config.yaml')
    print(f"配置: {loaded_config}")
    
    print("\nIO工具测试完成!")
