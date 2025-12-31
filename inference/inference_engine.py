"""
CAD模型匹配推理引擎
统一的端到端推理接口
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import warnings
import time

# 添加父目录到路径
sys.path.append(str(Path(__file__).parent.parent))

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False
    warnings.warn("PyTorch未安装，深度学习功能不可用")


class CADMatchingEngine:
    """
    CAD模型匹配推理引擎
    
    提供端到端的扫描网格 -> CAD模型匹配功能
    """
    
    def __init__(
        self,
        model_path: str,
        index_path: str,
        config_path: Optional[str] = None,
        device: str = 'auto'
    ):
        """
        初始化推理引擎
        
        Args:
            model_path: 训练好的模型检查点路径
            index_path: FAISS索引路径
            config_path: 配置文件路径
            device: 计算设备 ('auto', 'cuda', 'cpu')
        """
        self.model_path = model_path
        self.index_path = index_path
        
        # 设置设备
        if device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = device
        
        print(f"使用设备: {self.device}")
        
        # 加载配置
        self.config = self._load_config(config_path)
        
        # 加载模型
        self.model = self._load_model()
        
        # 加载索引
        self.index, self.index_metadata = self._load_index()
        
        # 初始化预处理器
        self._init_preprocessors()
        
        print("推理引擎初始化完成!")
    
    def _load_config(self, config_path: Optional[str]) -> Dict:
        """加载配置"""
        default_config = {
            'model': {
                'type': 'dgcnn',
                'embedding_dim': 512,
                'k': 20,
                'use_normals': False
            },
            'data': {
                'num_points': 2048,
                'normalize': True
            },
            'retrieval': {
                'top_k': 10,
                'nprobe': 10
            }
        }
        
        if config_path and os.path.exists(config_path):
            from utils.io_utils import ConfigLoader
            loaded_config = ConfigLoader.load_yaml(config_path)
            # 合并配置
            for key in loaded_config:
                if key in default_config:
                    default_config[key].update(loaded_config[key])
                else:
                    default_config[key] = loaded_config[key]
        
        return default_config
    
    def _load_model(self):
        """加载深度学习模型"""
        from models import create_model
        
        model_config = self.config['model']
        
        # 创建模型
        model = create_model(
            model_type=model_config['type'],
            embedding_dim=model_config['embedding_dim'],
            use_normals=model_config.get('use_normals', False),
            k=model_config.get('k', 20)
        )
        
        # 加载权重
        if os.path.exists(self.model_path):
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            
            print(f"加载模型权重: {self.model_path}")
        else:
            warnings.warn(f"模型文件不存在: {self.model_path}，使用随机初始化")
        
        model.to(self.device)
        model.eval()
        
        return model
    
    def _load_index(self) -> Tuple:
        """加载FAISS索引"""
        try:
            import faiss
            
            # 加载索引
            index = faiss.read_index(self.index_path)
            print(f"加载FAISS索引: {index.ntotal} 个向量")
            
            # 加载元数据
            metadata_path = self.index_path.replace('.faiss', '_metadata.json')
            metadata = {}
            
            if os.path.exists(metadata_path):
                from utils.io_utils import ConfigLoader
                metadata = ConfigLoader.load_json(metadata_path)
            
            return index, metadata
            
        except ImportError:
            warnings.warn("FAISS未安装，使用NumPy后备方案")
            return self._load_numpy_index()
        except Exception as e:
            warnings.warn(f"加载FAISS索引失败: {e}，使用NumPy后备方案")
            return self._load_numpy_index()
    
    def _load_numpy_index(self) -> Tuple:
        """NumPy后备索引"""
        npz_path = self.index_path.replace('.faiss', '.npz')
        
        if os.path.exists(npz_path):
            data = np.load(npz_path, allow_pickle=True)
            features = data['features']
            filenames = list(data['filenames'])
            
            # 创建简单索引
            index = NumpyIndex(features)
            metadata = {'filenames': filenames}
            
            return index, metadata
        
        return None, {}
    
    def _init_preprocessors(self):
        """初始化预处理器"""
        from preprocessing.mesh_processor import MeshProcessor
        from preprocessing.point_sampler import PointSampler
        
        self.mesh_processor = MeshProcessor()
        self.point_sampler = PointSampler(
            num_points=self.config['data']['num_points']
        )
    
    def preprocess(
        self,
        input_path: str
    ) -> np.ndarray:
        """
        预处理输入文件
        
        Args:
            input_path: 输入文件路径（网格或点云）
            
        Returns:
            处理后的点云 (N, 3) 或 (N, 6)
        """
        ext = Path(input_path).suffix.lower()
        
        # 根据文件类型处理
        if ext in ['.ply', '.pcd', '.xyz', '.npy', '.npz']:
            # 直接作为点云处理
            from utils.io_utils import PointCloudIO
            points, colors, normals = PointCloudIO.load_points(input_path)
        else:
            # 作为网格处理
            mesh = self.mesh_processor.load_mesh(input_path)
            mesh = self.mesh_processor.clean_mesh(mesh)
            mesh = self.mesh_processor.normalize_mesh(mesh)
            points = self.mesh_processor.mesh_to_point_cloud(
                mesh, 
                num_points=self.config['data']['num_points']
            )
            normals = None
        
        # 采样到固定点数
        if len(points) != self.config['data']['num_points']:
            points = self.point_sampler.fps_sampling(
                points, 
                self.config['data']['num_points']
            )
        
        # 归一化
        if self.config['data']['normalize']:
            centroid = np.mean(points, axis=0)
            points = points - centroid
            scale = np.max(np.linalg.norm(points, axis=1))
            points = points / scale
        
        return points
    
    @torch.no_grad()
    def extract_features(
        self,
        points: np.ndarray
    ) -> np.ndarray:
        """
        提取特征向量
        
        Args:
            points: 点云数据 (N, 3)
            
        Returns:
            特征向量 (D,)
        """
        # 转换为张量
        points_tensor = torch.from_numpy(points).float()
        points_tensor = points_tensor.unsqueeze(0)  # (1, N, 3)
        points_tensor = points_tensor.transpose(2, 1)  # (1, 3, N)
        points_tensor = points_tensor.to(self.device)
        
        # 前向传播
        features = self.model(points_tensor)
        
        # L2归一化
        features = F.normalize(features, p=2, dim=1)
        
        return features.cpu().numpy().squeeze()
    
    def search(
        self,
        query_features: np.ndarray,
        top_k: int = None
    ) -> List[Dict]:
        """
        在索引中搜索最相似的CAD模型
        
        Args:
            query_features: 查询特征向量
            top_k: 返回数量
            
        Returns:
            匹配结果列表
        """
        if top_k is None:
            top_k = self.config['retrieval']['top_k']
        
        # 确保是2D数组
        if query_features.ndim == 1:
            query_features = query_features.reshape(1, -1)
        
        # 搜索
        if hasattr(self.index, 'search'):
            distances, indices = self.index.search(
                query_features.astype(np.float32), 
                top_k
            )
        else:
            raise RuntimeError("索引未正确加载")
        
        # 构建结果
        results = []
        filenames = self.index_metadata.get('filenames', [])
        
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            if idx == -1:  # FAISS返回-1表示无效结果
                continue
            
            # 计算相似度
            similarity = 1.0 / (1.0 + dist)
            
            result = {
                'rank': i + 1,
                'index': int(idx),
                'filename': filenames[idx] if idx < len(filenames) else f'model_{idx}',
                'distance': float(dist),
                'similarity': float(similarity)
            }
            results.append(result)
        
        return results
    
    def match(
        self,
        input_path: str,
        top_k: int = None,
        return_features: bool = False
    ) -> Dict:
        """
        端到端匹配接口
        
        Args:
            input_path: 输入文件路径
            top_k: 返回数量
            return_features: 是否返回特征向量
            
        Returns:
            匹配结果字典
        """
        start_time = time.time()
        
        # 预处理
        preprocess_start = time.time()
        points = self.preprocess(input_path)
        preprocess_time = time.time() - preprocess_start
        
        # 特征提取
        extract_start = time.time()
        features = self.extract_features(points)
        extract_time = time.time() - extract_start
        
        # 搜索
        search_start = time.time()
        matches = self.search(features, top_k)
        search_time = time.time() - search_start
        
        total_time = time.time() - start_time
        
        result = {
            'input_file': input_path,
            'num_points': len(points),
            'matches': matches,
            'timing': {
                'preprocess_ms': preprocess_time * 1000,
                'extract_ms': extract_time * 1000,
                'search_ms': search_time * 1000,
                'total_ms': total_time * 1000
            }
        }
        
        if return_features:
            result['features'] = features
        
        return result
    
    def batch_match(
        self,
        input_paths: List[str],
        top_k: int = None,
        show_progress: bool = True
    ) -> List[Dict]:
        """
        批量匹配
        
        Args:
            input_paths: 输入文件路径列表
            top_k: 每个查询返回数量
            show_progress: 是否显示进度
            
        Returns:
            匹配结果列表
        """
        results = []
        
        if show_progress:
            try:
                from tqdm import tqdm
                iterator = tqdm(input_paths, desc="Matching")
            except ImportError:
                iterator = input_paths
        else:
            iterator = input_paths
        
        for path in iterator:
            try:
                result = self.match(path, top_k)
                results.append(result)
            except Exception as e:
                results.append({
                    'input_file': path,
                    'error': str(e),
                    'matches': []
                })
        
        return results
    
    def print_results(self, result: Dict):
        """打印匹配结果"""
        print("\n" + "=" * 60)
        print(f"输入文件: {result['input_file']}")
        print(f"点数: {result.get('num_points', 'N/A')}")
        print("-" * 60)
        
        if result.get('matches'):
            print(f"Top-{len(result['matches'])} 匹配结果:")
            print("-" * 60)
            print(f"{'排名':<6} {'文件名':<30} {'相似度':<10} {'距离':<10}")
            print("-" * 60)
            
            for match in result['matches']:
                print(f"{match['rank']:<6} {match['filename'][:28]:<30} "
                      f"{match['similarity']:.4f}    {match['distance']:.4f}")
        else:
            print("未找到匹配结果")
        
        print("-" * 60)
        timing = result.get('timing', {})
        print(f"耗时: 预处理={timing.get('preprocess_ms', 0):.1f}ms, "
              f"特征提取={timing.get('extract_ms', 0):.1f}ms, "
              f"搜索={timing.get('search_ms', 0):.1f}ms, "
              f"总计={timing.get('total_ms', 0):.1f}ms")
        print("=" * 60)


class NumpyIndex:
    """NumPy后备索引（用于没有FAISS时）"""
    
    def __init__(self, features: np.ndarray):
        self.features = features.astype(np.float32)
        # L2归一化
        norms = np.linalg.norm(self.features, axis=1, keepdims=True)
        self.features_normalized = self.features / (norms + 1e-8)
    
    @property
    def ntotal(self) -> int:
        return len(self.features)
    
    def search(
        self,
        query: np.ndarray,
        k: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """暴力搜索"""
        query = query.astype(np.float32)
        query_norm = query / (np.linalg.norm(query, axis=1, keepdims=True) + 1e-8)
        
        # 计算余弦相似度
        similarities = np.dot(query_norm, self.features_normalized.T)
        
        # 转换为距离
        distances = 1 - similarities
        
        # 获取top-k
        indices = np.argsort(distances, axis=1)[:, :k]
        distances = np.take_along_axis(distances, indices, axis=1)
        
        return distances, indices


def main():
    """命令行接口"""
    import argparse
    
    parser = argparse.ArgumentParser(description='CAD模型匹配推理')
    parser.add_argument('--input', '-i', required=True, help='输入文件路径')
    parser.add_argument('--model', '-m', required=True, help='模型检查点路径')
    parser.add_argument('--index', '-x', required=True, help='FAISS索引路径')
    parser.add_argument('--config', '-c', help='配置文件路径')
    parser.add_argument('--top_k', '-k', type=int, default=10, help='返回数量')
    parser.add_argument('--device', '-d', default='auto', help='计算设备')
    parser.add_argument('--output', '-o', help='输出JSON文件')
    
    args = parser.parse_args()
    
    # 创建推理引擎
    engine = CADMatchingEngine(
        model_path=args.model,
        index_path=args.index,
        config_path=args.config,
        device=args.device
    )
    
    # 执行匹配
    result = engine.match(args.input, top_k=args.top_k)
    
    # 打印结果
    engine.print_results(result)
    
    # 保存结果
    if args.output:
        from utils.io_utils import ConfigLoader
        ConfigLoader.save_json(result, args.output)
        print(f"\n结果已保存到: {args.output}")


if __name__ == "__main__":
    main()
