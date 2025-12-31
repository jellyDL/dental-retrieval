"""
点云采样模块
从网格表面或点云中采样固定数量的点
"""

import numpy as np
from typing import Tuple, Optional, Union
from pathlib import Path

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


class PointSampler:
    """点云采样器"""
    
    def __init__(self, num_points: int = 2048, 
                 use_normals: bool = True,
                 normalize: bool = True):
        """
        Args:
            num_points: 采样点数
            use_normals: 是否包含法向量
            normalize: 是否归一化到单位球
        """
        self.num_points = num_points
        self.use_normals = use_normals
        self.normalize = normalize

    def sample_from_mesh(self, mesh: Union[str, Path, 'Mesh'], 
                         method: str = 'uniform') -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        从网格表面采样点
        Args:
            mesh: 网格对象或文件路径
            method: 采样方法 ('uniform', 'poisson', 'fps')
        Returns:
            points: 点坐标 [N, 3]
            normals: 法向量 [N, 3] (如果use_normals=True)
        """
        # 加载网格
        if isinstance(mesh, (str, Path)):
            mesh = self._load_mesh(str(mesh))
        
        # 采样
        if method == 'uniform':
            points, normals = self._uniform_sample(mesh)
        elif method == 'poisson':
            points, normals = self._poisson_sample(mesh)
        elif method == 'fps':
            points, normals = self._fps_sample(mesh)
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        
        # 归一化
        if self.normalize:
            points = self._normalize_points(points)
        
        if self.use_normals:
            return points, normals
        return points, None

    def sample_from_pointcloud(self, points: np.ndarray, 
                               normals: Optional[np.ndarray] = None,
                               method: str = 'fps') -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        从点云中采样
        Args:
            points: 原始点云 [M, 3]
            normals: 法向量 [M, 3]
            method: 采样方法 ('random', 'fps', 'voxel')
        Returns:
            sampled_points: 采样后的点 [N, 3]
            sampled_normals: 采样后的法向量 [N, 3]
        """
        if method == 'random':
            indices = self._random_sample_indices(len(points))
        elif method == 'fps':
            indices = self._farthest_point_sample(points)
        elif method == 'voxel':
            return self._voxel_downsample(points, normals)
        else:
            raise ValueError(f"Unknown sampling method: {method}")
        
        sampled_points = points[indices]
        sampled_normals = normals[indices] if normals is not None else None
        
        if self.normalize:
            sampled_points = self._normalize_points(sampled_points)
        
        return sampled_points, sampled_normals

    def _load_mesh(self, filepath: str):
        """加载网格"""
        if HAS_TRIMESH:
            return trimesh.load(filepath, force='mesh')
        elif HAS_OPEN3D:
            return o3d.io.read_triangle_mesh(filepath)
        else:
            raise ImportError("Please install trimesh or open3d")

    def _uniform_sample(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """均匀采样"""
        if HAS_TRIMESH and isinstance(mesh, trimesh.Trimesh):
            points, face_indices = trimesh.sample.sample_surface(mesh, self.num_points)
            normals = mesh.face_normals[face_indices]
            return np.array(points), np.array(normals)
        elif HAS_OPEN3D:
            pcd = mesh.sample_points_uniformly(self.num_points)
            points = np.asarray(pcd.points)
            pcd.estimate_normals()
            normals = np.asarray(pcd.normals)
            return points, normals

    def _poisson_sample(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """泊松盘采样"""
        if HAS_OPEN3D:
            pcd = mesh.sample_points_poisson_disk(self.num_points)
            points = np.asarray(pcd.points)
            pcd.estimate_normals()
            normals = np.asarray(pcd.normals)
            return points, normals
        else:
            # 退回到均匀采样
            return self._uniform_sample(mesh)

    def _fps_sample(self, mesh) -> Tuple[np.ndarray, np.ndarray]:
        """最远点采样"""
        # 首先进行大量均匀采样
        points, normals = self._uniform_sample(mesh)
        if len(points) <= self.num_points:
            return points, normals
        
        # 然后进行FPS
        indices = self._farthest_point_sample(points)
        return points[indices], normals[indices]

    def _random_sample_indices(self, n_points: int) -> np.ndarray:
        """随机采样索引"""
        if n_points <= self.num_points:
            # 如果点数不足,重复采样
            indices = np.random.choice(n_points, self.num_points, replace=True)
        else:
            indices = np.random.choice(n_points, self.num_points, replace=False)
        return indices

    def _farthest_point_sample(self, points: np.ndarray) -> np.ndarray:
        """
        最远点采样 (Farthest Point Sampling)
        Args:
            points: 输入点云 [N, 3]
        Returns:
            indices: 采样点索引 [num_points]
        """
        n_points = len(points)
        
        if n_points <= self.num_points:
            # 如果点数不足,返回所有点的索引加上重复
            indices = np.arange(n_points)
            extra = np.random.choice(n_points, self.num_points - n_points, replace=True)
            return np.concatenate([indices, extra])
        
        # FPS算法
        indices = np.zeros(self.num_points, dtype=np.int64)
        distances = np.ones(n_points) * np.inf
        
        # 随机选择第一个点
        indices[0] = np.random.randint(n_points)
        
        for i in range(1, self.num_points):
            # 计算到最新选中点的距离
            current = points[indices[i-1]]
            dist = np.sum((points - current) ** 2, axis=1)
            distances = np.minimum(distances, dist)
            
            # 选择距离最远的点
            indices[i] = np.argmax(distances)
        
        return indices

    def _voxel_downsample(self, points: np.ndarray, 
                          normals: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """体素下采样"""
        if not HAS_OPEN3D:
            # 退回到FPS
            indices = self._farthest_point_sample(points)
            sampled_normals = normals[indices] if normals is not None else None
            return points[indices], sampled_normals
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        if normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(normals)
        
        # 计算体素大小
        bbox = pcd.get_axis_aligned_bounding_box()
        extent = np.max(bbox.get_extent())
        voxel_size = extent / (self.num_points ** (1/3))
        
        # 体素下采样
        downsampled = pcd.voxel_down_sample(voxel_size)
        
        sampled_points = np.asarray(downsampled.points)
        sampled_normals = np.asarray(downsampled.normals) if downsampled.has_normals() else None
        
        # 如果点数不足或过多,调整
        if len(sampled_points) != self.num_points:
            indices = self._random_sample_indices(len(sampled_points))
            sampled_points = sampled_points[indices]
            if sampled_normals is not None:
                sampled_normals = sampled_normals[indices]
        
        return sampled_points, sampled_normals

    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        """归一化到单位球"""
        centroid = np.mean(points, axis=0)
        points = points - centroid
        max_dist = np.max(np.linalg.norm(points, axis=1))
        if max_dist > 0:
            points = points / max_dist
        return points


class DataAugmentor:
    """点云数据增强"""
    
    def __init__(self, 
                 random_rotation: bool = True,
                 random_jitter: bool = True,
                 jitter_std: float = 0.01,
                 random_scale: Tuple[float, float] = (0.8, 1.2),
                 random_dropout: float = 0.1,
                 random_shift: float = 0.1):
        """
        Args:
            random_rotation: 是否随机旋转
            random_jitter: 是否添加噪声
            jitter_std: 噪声标准差
            random_scale: 缩放范围
            random_dropout: 随机丢弃比例
            random_shift: 随机平移范围
        """
        self.random_rotation = random_rotation
        self.random_jitter = random_jitter
        self.jitter_std = jitter_std
        self.random_scale = random_scale
        self.random_dropout = random_dropout
        self.random_shift = random_shift

    def __call__(self, points: np.ndarray, 
                 normals: Optional[np.ndarray] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        应用数据增强
        Args:
            points: 点坐标 [N, 3]
            normals: 法向量 [N, 3]
        Returns:
            augmented_points: 增强后的点 [N, 3]
            augmented_normals: 增强后的法向量 [N, 3]
        """
        # 随机旋转
        if self.random_rotation:
            points, normals = self._rotate(points, normals)
        
        # 随机缩放
        if self.random_scale is not None:
            points = self._scale(points)
        
        # 随机平移
        if self.random_shift > 0:
            points = self._shift(points)
        
        # 随机添加噪声
        if self.random_jitter:
            points = self._jitter(points)
        
        # 随机丢弃点
        if self.random_dropout > 0:
            points, normals = self._dropout(points, normals)
        
        return points, normals

    def _rotate(self, points: np.ndarray, 
                normals: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """随机旋转"""
        # 随机旋转角度
        angle = np.random.uniform(0, 2 * np.pi)
        axis = np.random.choice(3)  # 随机选择旋转轴
        
        # 构建旋转矩阵
        cos_a, sin_a = np.cos(angle), np.sin(angle)
        if axis == 0:  # X轴
            R = np.array([[1, 0, 0], [0, cos_a, -sin_a], [0, sin_a, cos_a]])
        elif axis == 1:  # Y轴
            R = np.array([[cos_a, 0, sin_a], [0, 1, 0], [-sin_a, 0, cos_a]])
        else:  # Z轴
            R = np.array([[cos_a, -sin_a, 0], [sin_a, cos_a, 0], [0, 0, 1]])
        
        points = points @ R.T
        if normals is not None:
            normals = normals @ R.T
        
        return points, normals

    def _scale(self, points: np.ndarray) -> np.ndarray:
        """随机缩放"""
        scale = np.random.uniform(self.random_scale[0], self.random_scale[1])
        return points * scale

    def _shift(self, points: np.ndarray) -> np.ndarray:
        """随机平移"""
        shift = np.random.uniform(-self.random_shift, self.random_shift, 3)
        return points + shift

    def _jitter(self, points: np.ndarray) -> np.ndarray:
        """添加高斯噪声"""
        noise = np.random.normal(0, self.jitter_std, points.shape)
        return points + noise

    def _dropout(self, points: np.ndarray, 
                 normals: Optional[np.ndarray]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """随机丢弃点"""
        n_points = len(points)
        n_keep = int(n_points * (1 - self.random_dropout))
        
        indices = np.random.choice(n_points, n_keep, replace=False)
        
        # 如果需要补足点数
        if n_keep < n_points:
            extra = np.random.choice(indices, n_points - n_keep, replace=True)
            indices = np.concatenate([indices, extra])
        
        points = points[indices]
        if normals is not None:
            normals = normals[indices]
        
        return points, normals


def prepare_point_cloud(filepath: Union[str, Path],
                        num_points: int = 2048,
                        use_normals: bool = True,
                        augment: bool = False) -> np.ndarray:
    """
    完整的点云准备流程
    Args:
        filepath: 网格文件路径
        num_points: 采样点数
        use_normals: 是否包含法向量
        augment: 是否进行数据增强
    Returns:
        point_cloud: 准备好的点云 [N, 3] 或 [N, 6]
    """
    # 采样
    sampler = PointSampler(num_points=num_points, use_normals=use_normals)
    points, normals = sampler.sample_from_mesh(filepath)
    
    # 数据增强
    if augment:
        augmentor = DataAugmentor()
        points, normals = augmentor(points, normals)
    
    # 组合
    if use_normals and normals is not None:
        point_cloud = np.concatenate([points, normals], axis=1)
    else:
        point_cloud = points
    
    return point_cloud


if __name__ == "__main__":
    # 测试代码
    # 创建随机点云
    points = np.random.randn(10000, 3)
    normals = np.random.randn(10000, 3)
    normals = normals / np.linalg.norm(normals, axis=1, keepdims=True)
    
    # 测试采样器
    sampler = PointSampler(num_points=2048, use_normals=True)
    sampled_points, sampled_normals = sampler.sample_from_pointcloud(
        points, normals, method='fps'
    )
    print(f"Sampled points: {sampled_points.shape}")
    print(f"Sampled normals: {sampled_normals.shape}")
    
    # 测试数据增强
    augmentor = DataAugmentor()
    aug_points, aug_normals = augmentor(sampled_points, sampled_normals)
    print(f"Augmented points: {aug_points.shape}")
