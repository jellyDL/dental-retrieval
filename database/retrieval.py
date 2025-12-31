"""
检索模块
提供CAD模型检索功能
"""

import os
import sys
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional

sys.path.append(str(Path(__file__).parent.parent))

from database.feature_extractor import FeatureExtractor
from database.index_builder import VectorIndex, FaissIndex, NumpyIndex, create_index

try:
    import faiss
    HAS_FAISS = True
except ImportError:
    HAS_FAISS = False


class CADRetriever:
    """CAD模型检索器"""
    
    def __init__(self, 
                 index_path: str,
                 model_type: str = 'dgcnn',
                 embedding_dim: int = 512,
                 num_points: int = 2048,
                 checkpoint: str = None,
                 device: str = 'cuda'):
        """
        Args:
            index_path: 索引文件路径
            model_type: 特征提取模型类型
            embedding_dim: 特征向量维度
            num_points: 采样点数
            checkpoint: 模型检查点路径
            device: 运行设备
        """
        self.device = device
        
        # 创建特征提取器
        self.extractor = FeatureExtractor(
            model_type=model_type,
            embedding_dim=embedding_dim,
            num_points=num_points,
            checkpoint=checkpoint,
            device=device
        )
        
        # 加载索引
        self.index = self._load_index(index_path, embedding_dim)
        
        print(f"CADRetriever initialized")
        print(f"Index contains {len(self.index.filenames)} models")

    def _load_index(self, index_path: str, dimension: int) -> VectorIndex:
        """加载索引"""
        if index_path.endswith('.faiss'):
            if not HAS_FAISS:
                raise ImportError("FAISS required for .faiss index files")
            index = FaissIndex(dimension)
        else:
            index = NumpyIndex(dimension)
        
        index.load(index_path)
        return index

    def search(self, query_path: str, k: int = 10, 
               nprobe: int = 10) -> List[Dict]:
        """
        搜索与查询模型最相似的CAD模型
        Args:
            query_path: 查询模型文件路径
            k: 返回的结果数量
            nprobe: IVF搜索时探测的聚类数
        Returns:
            results: 检索结果列表,每个结果包含:
                - filename: 匹配的CAD文件名
                - distance: 距离
                - similarity: 相似度分数
        """
        # 提取查询特征
        query_embedding = self.extractor.extract_single(query_path)
        
        if query_embedding is None:
            print(f"Failed to extract features from: {query_path}")
            return []
        
        # 搜索
        distances, indices, filenames = self.index.search(
            query_embedding, k=k, nprobe=nprobe
        )
        
        # 格式化结果
        results = []
        for i in range(k):
            if filenames[0][i] is not None:
                # 计算相似度(从距离转换)
                dist = distances[0][i]
                similarity = 1.0 / (1.0 + dist)  # 简单的距离到相似度转换
                
                results.append({
                    'rank': i + 1,
                    'filename': filenames[0][i],
                    'distance': float(dist),
                    'similarity': float(similarity)
                })
        
        return results

    def search_batch(self, query_paths: List[str], k: int = 10) -> List[List[Dict]]:
        """
        批量搜索
        Args:
            query_paths: 查询模型文件路径列表
            k: 每个查询返回的结果数量
        Returns:
            results: 每个查询的检索结果列表
        """
        all_results = []
        for query_path in query_paths:
            results = self.search(query_path, k)
            all_results.append(results)
        return all_results

    def search_by_embedding(self, embedding: np.ndarray, k: int = 10,
                            nprobe: int = 10) -> List[Dict]:
        """
        使用预计算的特征向量搜索
        Args:
            embedding: 特征向量 [D]
            k: 返回的结果数量
        Returns:
            results: 检索结果列表
        """
        distances, indices, filenames = self.index.search(
            embedding, k=k, nprobe=nprobe
        )
        
        results = []
        for i in range(k):
            if filenames[0][i] is not None:
                dist = distances[0][i]
                similarity = 1.0 / (1.0 + dist)
                
                results.append({
                    'rank': i + 1,
                    'filename': filenames[0][i],
                    'distance': float(dist),
                    'similarity': float(similarity)
                })
        
        return results


class SimilarityMatcher:
    """
    相似度匹配器
    提供更详细的相似度分析功能
    """
    
    def __init__(self, retriever: CADRetriever):
        """
        Args:
            retriever: CAD检索器实例
        """
        self.retriever = retriever

    def match(self, query_path: str, 
              threshold: float = 0.7,
              max_results: int = 10) -> Dict:
        """
        匹配查询模型
        Args:
            query_path: 查询模型路径
            threshold: 相似度阈值
            max_results: 最大返回结果数
        Returns:
            match_result: 匹配结果
        """
        # 检索
        results = self.retriever.search(query_path, k=max_results)
        
        # 过滤低于阈值的结果
        filtered_results = [r for r in results if r['similarity'] >= threshold]
        
        # 构建匹配结果
        match_result = {
            'query': query_path,
            'num_matches': len(filtered_results),
            'threshold': threshold,
            'best_match': filtered_results[0] if filtered_results else None,
            'all_matches': filtered_results
        }
        
        return match_result

    def find_exact_match(self, query_path: str, 
                         similarity_threshold: float = 0.95) -> Optional[Dict]:
        """
        查找精确匹配
        Args:
            query_path: 查询模型路径
            similarity_threshold: 精确匹配的相似度阈值
        Returns:
            match: 精确匹配结果或None
        """
        results = self.retriever.search(query_path, k=1)
        
        if results and results[0]['similarity'] >= similarity_threshold:
            return results[0]
        return None

    def find_similar_models(self, query_path: str,
                           min_similarity: float = 0.5,
                           max_results: int = 100) -> List[Dict]:
        """
        查找所有相似模型
        Args:
            query_path: 查询模型路径
            min_similarity: 最低相似度
            max_results: 最大返回数量
        Returns:
            similar_models: 相似模型列表
        """
        results = self.retriever.search(query_path, k=max_results)
        return [r for r in results if r['similarity'] >= min_similarity]

    def compute_similarity_matrix(self, model_paths: List[str]) -> np.ndarray:
        """
        计算模型间的相似度矩阵
        Args:
            model_paths: 模型路径列表
        Returns:
            similarity_matrix: 相似度矩阵 [N, N]
        """
        n = len(model_paths)
        similarity_matrix = np.zeros((n, n))
        
        # 提取所有特征
        embeddings = []
        for path in model_paths:
            emb = self.retriever.extractor.extract_single(path)
            if emb is not None:
                embeddings.append(emb)
            else:
                embeddings.append(np.zeros(self.retriever.extractor.embedding_dim))
        
        embeddings = np.array(embeddings)
        
        # 计算余弦相似度
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms[norms == 0] = 1  # 避免除以零
        normalized = embeddings / norms
        similarity_matrix = np.dot(normalized, normalized.T)
        
        return similarity_matrix


def print_results(results: List[Dict], query_path: str = None):
    """
    打印检索结果
    Args:
        results: 检索结果列表
        query_path: 查询文件路径(可选)
    """
    if query_path:
        print(f"\nQuery: {query_path}")
    
    print(f"Found {len(results)} matches:")
    print("-" * 80)
    print(f"{'Rank':<6} {'Similarity':<12} {'Distance':<12} {'Filename'}")
    print("-" * 80)
    
    for result in results:
        print(f"{result['rank']:<6} {result['similarity']:<12.4f} {result['distance']:<12.4f} {result['filename']}")
    
    print("-" * 80)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='CAD model retrieval')
    parser.add_argument('--query', type=str, required=True,
                        help='Query model file path')
    parser.add_argument('--index', type=str, required=True,
                        help='Index file path')
    parser.add_argument('--top_k', type=int, default=10,
                        help='Number of results to return')
    parser.add_argument('--model_type', type=str, default='dgcnn',
                        help='Feature extraction model type')
    parser.add_argument('--embedding_dim', type=int, default=1024,
                        help='Embedding dimension')
    parser.add_argument('--num_points', type=int, default=6144,
                        help='Number of points to sample')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='Model checkpoint path')
    
    args = parser.parse_args()
    
    print("args.checkpoint: ", args.checkpoint)
    
    # 创建检索器
    retriever = CADRetriever(
        index_path=args.index,
        model_type=args.model_type,
        embedding_dim=args.embedding_dim,
        num_points=args.num_points,
        checkpoint=args.checkpoint
    )
    
    # 检索
    results = retriever.search(args.query, k=args.top_k)
    
    # 打印结果
    print_results(results, args.query)
