"""
索引构建器模块
使用FAISS构建高效的向量检索索引
"""

import os
import sys
import argparse
import numpy as np
import pickle
from pathlib import Path
from typing import List, Dict, Tuple, Optional

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False
    print("Warning: FAISS not installed. Install with: pip install faiss-cpu")

sys.path.append(str(Path(__file__).parent.parent))
from database.feature_extractor import FeatureExtractor


class VectorIndex:
    """向量索引基类"""
    
    def __init__(self, dimension: int):
        self.dimension = dimension
        self.index = None
        self.filenames = []
        
    def add(self, vectors: np.ndarray, filenames: List[str]):
        """添加向量到索引"""
        raise NotImplementedError
    
    def search(self, query: np.ndarray, k: int) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """搜索最相似的k个向量"""
        raise NotImplementedError
    
    def save(self, filepath: str):
        """保存索引"""
        raise NotImplementedError
    
    def load(self, filepath: str):
        """加载索引"""
        raise NotImplementedError


class FaissIndex(VectorIndex):
    """基于FAISS的向量索引"""
    
    def __init__(self, dimension: int, 
                 index_type: str = 'Flat',
                 metric: str = 'L2',
                 nlist: int = 100):
        """
        Args:
            dimension: 向量维度
            index_type: 索引类型 ('Flat', 'IVF', 'HNSW', 'PQ')
            metric: 距离度量 ('L2', 'IP' for inner product)
            nlist: IVF聚类中心数
        """
        super().__init__(dimension)
        
        if not HAS_FAISS:
            raise ImportError("FAISS is required. Install with: pip install faiss-cpu")
        
        self.index_type = index_type
        self.metric = metric
        self.nlist = nlist
        self.is_trained = False
        
        self._create_index()
    
    def _create_index(self):
        """创建FAISS索引"""
        if self.metric == 'L2':
            if self.index_type == 'Flat':
                self.index = faiss.IndexFlatL2(self.dimension)
            elif self.index_type == 'IVF':
                quantizer = faiss.IndexFlatL2(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 
                                                 self.nlist, faiss.METRIC_L2)
            elif self.index_type == 'HNSW':
                self.index = faiss.IndexHNSWFlat(self.dimension, 32)
            elif self.index_type == 'PQ':
                self.index = faiss.IndexPQ(self.dimension, 8, 8)
        elif self.metric == 'IP':
            if self.index_type == 'Flat':
                self.index = faiss.IndexFlatIP(self.dimension)
            elif self.index_type == 'IVF':
                quantizer = faiss.IndexFlatIP(self.dimension)
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, 
                                                 self.nlist, faiss.METRIC_INNER_PRODUCT)
    
    def train(self, vectors: np.ndarray):
        """训练索引(对于需要训练的索引类型)"""
        vectors = np.ascontiguousarray(vectors.astype('float32'))
        
        if self.index_type in ['IVF', 'PQ']:
            if not self.index.is_trained:
                print(f"Training {self.index_type} index with {len(vectors)} vectors...")
                self.index.train(vectors)
        
        self.is_trained = True
    
    def add(self, vectors: np.ndarray, filenames: List[str]):
        """
        添加向量到索引
        Args:
            vectors: 特征向量矩阵 [N, D]
            filenames: 对应的文件名列表
        """
        vectors = np.ascontiguousarray(vectors.astype('float32'))
        
        # 训练(如果需要)
        if not self.is_trained and self.index_type in ['IVF', 'PQ']:
            self.train(vectors)
        
        # 添加向量
        self.index.add(vectors)
        self.filenames.extend(filenames)
        
        print(f"Added {len(filenames)} vectors. Total: {self.index.ntotal}")
    
    def search(self, query: np.ndarray, k: int = 10, 
               nprobe: int = 10) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        搜索最相似的k个向量
        Args:
            query: 查询向量 [D] 或 [M, D]
            k: 返回的结果数量
            nprobe: IVF搜索时探测的聚类数
        Returns:
            distances: 距离 [M, k]
            indices: 索引 [M, k]
            filenames: 对应的文件名列表
        """
        # 确保query是2D
        if query.ndim == 1:
            query = query.reshape(1, -1)
        
        query = np.ascontiguousarray(query.astype('float32'))
        
        # 设置搜索参数
        if self.index_type == 'IVF':
            self.index.nprobe = nprobe
        
        # 搜索
        distances, indices = self.index.search(query, k)
        
        # 获取文件名
        result_filenames = []
        for query_indices in indices:
            query_files = [self.filenames[i] if i >= 0 else None 
                          for i in query_indices]
            result_filenames.append(query_files)
        
        return distances, indices, result_filenames
    
    def save(self, filepath: str):
        """保存索引"""
        # 保存FAISS索引
        faiss.write_index(self.index, filepath)
        
        # 保存元数据
        meta_path = filepath + '.meta'
        metadata = {
            'dimension': self.dimension,
            'index_type': self.index_type,
            'metric': self.metric,
            'nlist': self.nlist,
            'filenames': self.filenames
        }
        with open(meta_path, 'wb') as f:
            pickle.dump(metadata, f)
        
        print(f"Index saved to: {filepath}")
        print(f"Metadata saved to: {meta_path}")
    
    def load(self, filepath: str):
        """加载索引"""
        # 加载FAISS索引
        self.index = faiss.read_index(filepath)
        
        # 加载元数据
        meta_path = filepath + '.meta'
        with open(meta_path, 'rb') as f:
            metadata = pickle.load(f)
        
        self.dimension = metadata['dimension']
        self.index_type = metadata['index_type']
        self.metric = metadata['metric']
        self.nlist = metadata['nlist']
        self.filenames = metadata['filenames']
        self.is_trained = True
        
        print(f"Index loaded from: {filepath}")
        print(f"Total vectors: {self.index.ntotal}")


class NumpyIndex(VectorIndex):
    """
    基于NumPy的简单向量索引
    适用于小规模数据或无法安装FAISS的环境
    """
    
    def __init__(self, dimension: int, metric: str = 'cosine'):
        """
        Args:
            dimension: 向量维度
            metric: 距离度量 ('cosine', 'L2', 'IP')
        """
        super().__init__(dimension)
        self.metric = metric
        self.vectors = None
    
    def add(self, vectors: np.ndarray, filenames: List[str]):
        """添加向量"""
        if self.vectors is None:
            self.vectors = vectors
        else:
            self.vectors = np.vstack([self.vectors, vectors])
        
        self.filenames.extend(filenames)
        print(f"Added {len(filenames)} vectors. Total: {len(self.filenames)}")
    
    def search(self, query: np.ndarray, k: int = 10, 
               **kwargs) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """搜索最相似的k个向量"""
        if query.ndim == 1:
            query = query.reshape(1, -1)
        
        # 计算距离
        if self.metric == 'cosine':
            # 余弦相似度
            query_norm = query / np.linalg.norm(query, axis=1, keepdims=True)
            vectors_norm = self.vectors / np.linalg.norm(self.vectors, axis=1, keepdims=True)
            distances = 1 - np.dot(query_norm, vectors_norm.T)
        elif self.metric == 'L2':
            # 欧氏距离
            distances = np.sqrt(np.sum((query[:, None] - self.vectors[None, :]) ** 2, axis=2))
        elif self.metric == 'IP':
            # 内积(负数,因为我们要找最大的)
            distances = -np.dot(query, self.vectors.T)
        
        # 获取Top-K
        k = min(k, len(self.filenames))
        indices = np.argsort(distances, axis=1)[:, :k]
        
        sorted_distances = np.take_along_axis(distances, indices, axis=1)
        
        # 获取文件名
        result_filenames = []
        for query_indices in indices:
            query_files = [self.filenames[i] for i in query_indices]
            result_filenames.append(query_files)
        
        return sorted_distances, indices, result_filenames
    
    def save(self, filepath: str):
        """保存索引"""
        data = {
            'dimension': self.dimension,
            'metric': self.metric,
            'vectors': self.vectors,
            'filenames': self.filenames
        }
        np.save(filepath, data, allow_pickle=True)
        print(f"Index saved to: {filepath}")
    
    def load(self, filepath: str):
        """加载索引"""
        data = np.load(filepath, allow_pickle=True).item()
        self.dimension = data['dimension']
        self.metric = data['metric']
        self.vectors = data['vectors']
        self.filenames = data['filenames']
        print(f"Index loaded from: {filepath}")
        print(f"Total vectors: {len(self.filenames)}")


def create_index(index_type: str, dimension: int, **kwargs) -> VectorIndex:
    """
    工厂函数: 创建索引
    Args:
        index_type: 索引类型 ('Flat', 'IVF', 'HNSW', 'numpy')
        dimension: 向量维度
    Returns:
        index: 索引实例
    """
    if index_type == 'numpy' or not HAS_FAISS:
        return NumpyIndex(dimension, metric=kwargs.get('metric', 'cosine'))
    else:
        return FaissIndex(dimension, index_type=index_type, **kwargs)


def main():
    parser = argparse.ArgumentParser(description='Build vector index from features')
    parser.add_argument('--features', type=str, required=True,
                        help='Path to features HDF5 file')
    parser.add_argument('--index', type=str, default='cad_index.faiss',
                        help='Output index file path')
    parser.add_argument('--index_type', type=str, default='IVF',
                        choices=['Flat', 'IVF', 'HNSW', 'PQ', 'numpy'],
                        help='Index type')
    parser.add_argument('--metric', type=str, default='L2',
                        choices=['L2', 'IP', 'cosine'],
                        help='Distance metric')
    parser.add_argument('--nlist', type=int, default=71,
                        help='Number of clusters for IVF')
    
    args = parser.parse_args()
    
    # 加载特征
    embeddings, filenames, metadata = FeatureExtractor.load_features(args.features)
    print(f"Loaded {len(filenames)} feature vectors")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    
    # 创建索引
    dimension = embeddings.shape[1]
    index = create_index(
        args.index_type, 
        dimension, 
        metric=args.metric,
        nlist=args.nlist
    )
    
    # 添加向量
    index.add(embeddings, filenames)
    
    # 保存索引
    index.save(args.index)


if __name__ == "__main__":
    main()
