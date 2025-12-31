"""
网格预处理模块
用于处理扫描得到的网格数据,进行清洗、归一化等操作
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


class MeshProcessor:
    """网格处理器"""
    
    def __init__(self, target_faces: int = None):
        """
        Args:
            target_faces: 目标面数(用于网格简化)
        """
        self.target_faces = target_faces
        
        if not HAS_TRIMESH and not HAS_OPEN3D:
            raise ImportError("Please install trimesh or open3d: pip install trimesh open3d")

    def load_mesh(self, filepath: Union[str, Path]) -> 'Mesh':
        """
        加载网格文件
        支持格式: .obj, .ply, .stl, .off, .step, .iges等
        """
        filepath = Path(filepath)
        
        if HAS_TRIMESH:
            mesh = trimesh.load(str(filepath), force='mesh')
            return TrimeshWrapper(mesh)
        elif HAS_OPEN3D:
            mesh = o3d.io.read_triangle_mesh(str(filepath))
            return Open3DWrapper(mesh)

    def clean_mesh(self, mesh: 'Mesh') -> 'Mesh':
        """
        清洗网格
        - 去除重复顶点
        - 去除退化面
        - 修复非流形边
        - 去除孤立顶点
        """
        return mesh.clean()

    def normalize_mesh(self, mesh: 'Mesh', 
                       center: bool = True, 
                       scale: bool = True) -> Tuple['Mesh', dict]:
        """
        几何归一化
        Args:
            mesh: 输入网格
            center: 是否中心化
            scale: 是否缩放到单位球
        Returns:
            normalized_mesh: 归一化后的网格
            transform_info: 变换信息(用于逆变换)
        """
        vertices = mesh.get_vertices()
        transform_info = {}
        
        if center:
            centroid = np.mean(vertices, axis=0)
            vertices = vertices - centroid
            transform_info['centroid'] = centroid
        
        if scale:
            max_dist = np.max(np.linalg.norm(vertices, axis=1))
            if max_dist > 0:
                vertices = vertices / max_dist
                transform_info['scale'] = max_dist
        
        mesh.set_vertices(vertices)
        return mesh, transform_info

    def simplify_mesh(self, mesh: 'Mesh', target_faces: int = None) -> 'Mesh':
        """
        网格简化
        Args:
            mesh: 输入网格
            target_faces: 目标面数
        Returns:
            simplified_mesh: 简化后的网格
        """
        target = target_faces or self.target_faces
        if target is None:
            return mesh
        
        return mesh.simplify(target)

    def compute_normals(self, mesh: 'Mesh') -> np.ndarray:
        """
        计算顶点法向量
        Returns:
            normals: 法向量 [N, 3]
        """
        return mesh.compute_vertex_normals()

    def process(self, filepath: Union[str, Path], 
                normalize: bool = True,
                simplify: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        完整处理流程
        Args:
            filepath: 网格文件路径
            normalize: 是否归一化
            simplify: 是否简化
        Returns:
            vertices: 顶点坐标 [N, 3]
            normals: 法向量 [N, 3] (如果可用)
        """
        # 加载
        mesh = self.load_mesh(filepath)
        
        # 清洗
        mesh = self.clean_mesh(mesh)
        
        # 简化
        if simplify:
            mesh = self.simplify_mesh(mesh)
        
        # 归一化
        if normalize:
            mesh, _ = self.normalize_mesh(mesh)
        
        # 获取顶点和法向量
        vertices = mesh.get_vertices()
        
        try:
            normals = mesh.compute_vertex_normals()
        except:
            normals = None
        
        return vertices, normals


class TrimeshWrapper:
    """Trimesh包装器"""
    
    def __init__(self, mesh):
        self.mesh = mesh

    def get_vertices(self) -> np.ndarray:
        return np.array(self.mesh.vertices)

    def set_vertices(self, vertices: np.ndarray):
        self.mesh.vertices = vertices

    def get_faces(self) -> np.ndarray:
        return np.array(self.mesh.faces)

    def clean(self) -> 'TrimeshWrapper':
        """清洗网格"""
        # 合并重复顶点
        self.mesh.merge_vertices()
        # 移除退化面
        self.mesh.remove_degenerate_faces()
        # 移除无限值顶点
        self.mesh.remove_infinite_values()
        # 移除未引用顶点
        self.mesh.remove_unreferenced_vertices()
        return self

    def simplify(self, target_faces: int) -> 'TrimeshWrapper':
        """简化网格"""
        simplified = self.mesh.simplify_quadric_decimation(target_faces)
        return TrimeshWrapper(simplified)

    def compute_vertex_normals(self) -> np.ndarray:
        """计算顶点法向量"""
        return np.array(self.mesh.vertex_normals)

    def sample_points(self, n_points: int) -> Tuple[np.ndarray, np.ndarray]:
        """
        从表面均匀采样点
        Returns:
            points: 点坐标 [n_points, 3]
            normals: 法向量 [n_points, 3]
        """
        points, face_indices = trimesh.sample.sample_surface(self.mesh, n_points)
        normals = self.mesh.face_normals[face_indices]
        return points, normals


class Open3DWrapper:
    """Open3D包装器"""
    
    def __init__(self, mesh):
        self.mesh = mesh

    def get_vertices(self) -> np.ndarray:
        return np.asarray(self.mesh.vertices)

    def set_vertices(self, vertices: np.ndarray):
        self.mesh.vertices = o3d.utility.Vector3dVector(vertices)

    def get_faces(self) -> np.ndarray:
        return np.asarray(self.mesh.triangles)

    def clean(self) -> 'Open3DWrapper':
        """清洗网格"""
        self.mesh.remove_duplicated_vertices()
        self.mesh.remove_duplicated_triangles()
        self.mesh.remove_degenerate_triangles()
        self.mesh.remove_unreferenced_vertices()
        return self

    def simplify(self, target_faces: int) -> 'Open3DWrapper':
        """简化网格"""
        simplified = self.mesh.simplify_quadric_decimation(target_faces)
        return Open3DWrapper(simplified)

    def compute_vertex_normals(self) -> np.ndarray:
        """计算顶点法向量"""
        self.mesh.compute_vertex_normals()
        return np.asarray(self.mesh.vertex_normals)

    def sample_points(self, n_points: int) -> Tuple[np.ndarray, np.ndarray]:
        """从表面均匀采样点"""
        pcd = self.mesh.sample_points_uniformly(n_points)
        points = np.asarray(pcd.points)
        # 估计法向量
        pcd.estimate_normals()
        normals = np.asarray(pcd.normals)
        return points, normals


class CADProcessor(MeshProcessor):
    """
    CAD模型处理器
    专门处理工程CAD模型
    """
    
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def load_step(self, filepath: Union[str, Path]) -> 'Mesh':
        """
        加载STEP格式的CAD文件
        需要安装: pip install cadquery
        """
        try:
            import cadquery as cq
            result = cq.importers.importStep(str(filepath))
            # 转换为网格
            mesh = result.val().tessellate(tolerance=0.1)
            vertices = np.array(mesh[0])
            faces = np.array(mesh[1])
            
            if HAS_TRIMESH:
                tm = trimesh.Trimesh(vertices=vertices, faces=faces)
                return TrimeshWrapper(tm)
        except ImportError:
            # 尝试使用其他方法
            return self.load_mesh(filepath)

    def extract_features(self, mesh: 'Mesh') -> dict:
        """
        提取几何特征
        Returns:
            features: 几何特征字典
        """
        vertices = mesh.get_vertices()
        
        features = {
            'num_vertices': len(vertices),
            'num_faces': len(mesh.get_faces()),
            'bounding_box': self._compute_bbox(vertices),
            'volume': self._compute_volume(mesh),
            'surface_area': self._compute_surface_area(mesh),
            'center_of_mass': np.mean(vertices, axis=0)
        }
        
        return features

    def _compute_bbox(self, vertices: np.ndarray) -> dict:
        """计算边界框"""
        min_bound = np.min(vertices, axis=0)
        max_bound = np.max(vertices, axis=0)
        return {
            'min': min_bound,
            'max': max_bound,
            'size': max_bound - min_bound
        }

    def _compute_volume(self, mesh: 'Mesh') -> float:
        """计算体积"""
        if isinstance(mesh, TrimeshWrapper):
            return mesh.mesh.volume
        return 0.0

    def _compute_surface_area(self, mesh: 'Mesh') -> float:
        """计算表面积"""
        if isinstance(mesh, TrimeshWrapper):
            return mesh.mesh.area
        return 0.0


if __name__ == "__main__":
    # 测试代码
    processor = MeshProcessor()
    
    # 创建一个简单的测试网格
    if HAS_TRIMESH:
        # 创建一个立方体
        mesh = trimesh.creation.box()
        wrapper = TrimeshWrapper(mesh)
        
        # 测试清洗
        wrapper = wrapper.clean()
        print(f"Vertices: {wrapper.get_vertices().shape}")
        print(f"Faces: {wrapper.get_faces().shape}")
        
        # 测试采样
        points, normals = wrapper.sample_points(1000)
        print(f"Sampled points: {points.shape}")
        print(f"Sampled normals: {normals.shape}")
