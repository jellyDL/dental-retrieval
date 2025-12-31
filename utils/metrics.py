"""
评估指标模块
用于评估CAD模型检索系统的性能
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


def precision_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    计算Precision@K
    
    Args:
        retrieved: 检索结果列表（按相关性排序）
        relevant: 真实相关项列表
        k: 截断位置
        
    Returns:
        P@K值
    """
    if k <= 0:
        return 0.0
    
    retrieved_k = retrieved[:k]
    relevant_set = set(relevant)
    
    hits = sum(1 for item in retrieved_k if item in relevant_set)
    return hits / k


def recall_at_k(retrieved: List[str], relevant: List[str], k: int) -> float:
    """
    计算Recall@K
    
    Args:
        retrieved: 检索结果列表
        relevant: 真实相关项列表
        k: 截断位置
        
    Returns:
        R@K值
    """
    if not relevant:
        return 0.0
    
    retrieved_k = set(retrieved[:k])
    relevant_set = set(relevant)
    
    hits = len(retrieved_k & relevant_set)
    return hits / len(relevant_set)


def average_precision(retrieved: List[str], relevant: List[str]) -> float:
    """
    计算平均精度(AP)
    
    Args:
        retrieved: 检索结果列表
        relevant: 真实相关项列表
        
    Returns:
        AP值
    """
    if not relevant:
        return 0.0
    
    relevant_set = set(relevant)
    hits = 0
    sum_precision = 0.0
    
    for i, item in enumerate(retrieved):
        if item in relevant_set:
            hits += 1
            precision = hits / (i + 1)
            sum_precision += precision
    
    return sum_precision / len(relevant_set)


def mean_average_precision(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]]
) -> float:
    """
    计算平均精度均值(mAP)
    
    Args:
        all_retrieved: 所有查询的检索结果
        all_relevant: 所有查询的真实相关项
        
    Returns:
        mAP值
    """
    if len(all_retrieved) != len(all_relevant):
        raise ValueError("检索结果和相关项数量不匹配")
    
    aps = [average_precision(r, rel) for r, rel in zip(all_retrieved, all_relevant)]
    return np.mean(aps) if aps else 0.0


def ndcg_at_k(
    retrieved: List[str],
    relevance_scores: Dict[str, float],
    k: int
) -> float:
    """
    计算NDCG@K（归一化折损累积增益）
    
    Args:
        retrieved: 检索结果列表
        relevance_scores: 每个项的相关性分数
        k: 截断位置
        
    Returns:
        NDCG@K值
    """
    def dcg(scores: List[float], k: int) -> float:
        scores_k = scores[:k]
        return sum(
            (2 ** score - 1) / np.log2(i + 2)
            for i, score in enumerate(scores_k)
        )
    
    # 实际DCG
    actual_scores = [relevance_scores.get(item, 0.0) for item in retrieved]
    actual_dcg = dcg(actual_scores, k)
    
    # 理想DCG
    ideal_scores = sorted(relevance_scores.values(), reverse=True)
    ideal_dcg = dcg(ideal_scores, k)
    
    return actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0


def mean_reciprocal_rank(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]]
) -> float:
    """
    计算平均倒数排名(MRR)
    
    Args:
        all_retrieved: 所有查询的检索结果
        all_relevant: 所有查询的真实相关项
        
    Returns:
        MRR值
    """
    reciprocal_ranks = []
    
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        relevant_set = set(relevant)
        
        for i, item in enumerate(retrieved):
            if item in relevant_set:
                reciprocal_ranks.append(1.0 / (i + 1))
                break
        else:
            reciprocal_ranks.append(0.0)
    
    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def hit_rate_at_k(
    all_retrieved: List[List[str]],
    all_relevant: List[List[str]],
    k: int
) -> float:
    """
    计算命中率@K
    
    Args:
        all_retrieved: 所有查询的检索结果
        all_relevant: 所有查询的真实相关项
        k: 截断位置
        
    Returns:
        HR@K值
    """
    hits = 0
    
    for retrieved, relevant in zip(all_retrieved, all_relevant):
        retrieved_k = set(retrieved[:k])
        relevant_set = set(relevant)
        
        if retrieved_k & relevant_set:
            hits += 1
    
    return hits / len(all_retrieved) if all_retrieved else 0.0


class RetrievalMetrics:
    """检索评估指标计算器"""
    
    def __init__(self):
        self.results = defaultdict(list)
    
    def add_query_result(
        self,
        query_id: str,
        retrieved: List[str],
        relevant: List[str],
        relevance_scores: Optional[Dict[str, float]] = None
    ):
        """
        添加单个查询的结果
        
        Args:
            query_id: 查询ID
            retrieved: 检索结果
            relevant: 真实相关项
            relevance_scores: 相关性分数（用于NDCG）
        """
        self.results['query_ids'].append(query_id)
        self.results['retrieved'].append(retrieved)
        self.results['relevant'].append(relevant)
        self.results['relevance_scores'].append(relevance_scores or {})
    
    def compute_all_metrics(
        self,
        k_values: List[int] = [1, 5, 10, 20]
    ) -> Dict[str, float]:
        """
        计算所有评估指标
        
        Args:
            k_values: K值列表
            
        Returns:
            指标字典
        """
        all_retrieved = self.results['retrieved']
        all_relevant = self.results['relevant']
        all_relevance_scores = self.results['relevance_scores']
        
        metrics = {}
        
        # 计算各K值的指标
        for k in k_values:
            # Precision@K
            p_at_k = np.mean([
                precision_at_k(r, rel, k)
                for r, rel in zip(all_retrieved, all_relevant)
            ])
            metrics[f'P@{k}'] = p_at_k
            
            # Recall@K
            r_at_k = np.mean([
                recall_at_k(r, rel, k)
                for r, rel in zip(all_retrieved, all_relevant)
            ])
            metrics[f'R@{k}'] = r_at_k
            
            # NDCG@K
            ndcg_k = np.mean([
                ndcg_at_k(r, scores, k)
                for r, scores in zip(all_retrieved, all_relevance_scores)
            ])
            metrics[f'NDCG@{k}'] = ndcg_k
            
            # Hit Rate@K
            metrics[f'HR@{k}'] = hit_rate_at_k(all_retrieved, all_relevant, k)
        
        # 计算全局指标
        metrics['mAP'] = mean_average_precision(all_retrieved, all_relevant)
        metrics['MRR'] = mean_reciprocal_rank(all_retrieved, all_relevant)
        
        return metrics
    
    def print_metrics(self, metrics: Dict[str, float] = None):
        """打印评估指标"""
        if metrics is None:
            metrics = self.compute_all_metrics()
        
        print("\n" + "=" * 50)
        print("检索性能评估结果")
        print("=" * 50)
        
        # 分组打印
        print("\n精度指标 (Precision):")
        for k, v in sorted(metrics.items()):
            if k.startswith('P@'):
                print(f"  {k}: {v:.4f}")
        
        print("\n召回指标 (Recall):")
        for k, v in sorted(metrics.items()):
            if k.startswith('R@'):
                print(f"  {k}: {v:.4f}")
        
        print("\n排序指标 (Ranking):")
        for k, v in metrics.items():
            if k.startswith('NDCG'):
                print(f"  {k}: {v:.4f}")
        
        print("\n综合指标:")
        print(f"  mAP: {metrics.get('mAP', 0):.4f}")
        print(f"  MRR: {metrics.get('MRR', 0):.4f}")
        
        print("\n命中率 (Hit Rate):")
        for k, v in sorted(metrics.items()):
            if k.startswith('HR@'):
                print(f"  {k}: {v:.4f}")
        
        print("=" * 50)
    
    def clear(self):
        """清除所有结果"""
        self.results = defaultdict(list)


class EmbeddingMetrics:
    """嵌入向量质量评估"""
    
    @staticmethod
    def compute_intra_class_distance(
        embeddings: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        计算类内距离（同类样本之间的平均距离）
        
        Args:
            embeddings: 特征向量 (N, D)
            labels: 类别标签 (N,)
            
        Returns:
            平均类内距离
        """
        unique_labels = np.unique(labels)
        intra_distances = []
        
        for label in unique_labels:
            mask = labels == label
            class_embeddings = embeddings[mask]
            
            if len(class_embeddings) < 2:
                continue
            
            # 计算类内所有样本对的距离
            for i in range(len(class_embeddings)):
                for j in range(i + 1, len(class_embeddings)):
                    dist = np.linalg.norm(class_embeddings[i] - class_embeddings[j])
                    intra_distances.append(dist)
        
        return np.mean(intra_distances) if intra_distances else 0.0
    
    @staticmethod
    def compute_inter_class_distance(
        embeddings: np.ndarray,
        labels: np.ndarray,
        n_samples: int = 1000
    ) -> float:
        """
        计算类间距离（不同类样本之间的平均距离）
        
        Args:
            embeddings: 特征向量 (N, D)
            labels: 类别标签 (N,)
            n_samples: 采样数量
            
        Returns:
            平均类间距离
        """
        unique_labels = np.unique(labels)
        
        if len(unique_labels) < 2:
            return 0.0
        
        inter_distances = []
        
        # 随机采样不同类的样本对
        for _ in range(n_samples):
            label1, label2 = np.random.choice(unique_labels, 2, replace=False)
            
            idx1 = np.random.choice(np.where(labels == label1)[0])
            idx2 = np.random.choice(np.where(labels == label2)[0])
            
            dist = np.linalg.norm(embeddings[idx1] - embeddings[idx2])
            inter_distances.append(dist)
        
        return np.mean(inter_distances)
    
    @staticmethod
    def compute_silhouette_score(
        embeddings: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        计算轮廓系数
        
        Args:
            embeddings: 特征向量
            labels: 类别标签
            
        Returns:
            轮廓系数 [-1, 1]
        """
        try:
            from sklearn.metrics import silhouette_score
            return silhouette_score(embeddings, labels)
        except ImportError:
            print("警告: sklearn未安装，无法计算轮廓系数")
            return 0.0
    
    @classmethod
    def evaluate_embeddings(
        cls,
        embeddings: np.ndarray,
        labels: np.ndarray
    ) -> Dict[str, float]:
        """
        全面评估嵌入向量质量
        
        Args:
            embeddings: 特征向量
            labels: 类别标签
            
        Returns:
            评估指标字典
        """
        intra_dist = cls.compute_intra_class_distance(embeddings, labels)
        inter_dist = cls.compute_inter_class_distance(embeddings, labels)
        silhouette = cls.compute_silhouette_score(embeddings, labels)
        
        # 类内/类间距离比（越小越好）
        ratio = intra_dist / inter_dist if inter_dist > 0 else float('inf')
        
        return {
            'intra_class_distance': intra_dist,
            'inter_class_distance': inter_dist,
            'distance_ratio': ratio,
            'silhouette_score': silhouette
        }


if __name__ == "__main__":
    # 测试评估指标
    print("测试检索评估指标...")
    
    # 模拟检索结果
    metrics_calc = RetrievalMetrics()
    
    # 添加几个查询结果
    metrics_calc.add_query_result(
        "query1",
        retrieved=["a", "b", "c", "d", "e"],
        relevant=["a", "c", "f"],
        relevance_scores={"a": 3.0, "b": 0.0, "c": 2.0, "d": 0.0, "e": 0.0, "f": 1.0}
    )
    
    metrics_calc.add_query_result(
        "query2",
        retrieved=["x", "y", "z", "w", "v"],
        relevant=["y", "w"],
        relevance_scores={"x": 0.0, "y": 2.0, "z": 0.0, "w": 1.0, "v": 0.0}
    )
    
    # 计算并打印指标
    all_metrics = metrics_calc.compute_all_metrics(k_values=[1, 3, 5])
    metrics_calc.print_metrics(all_metrics)
    
    # 测试嵌入向量评估
    print("\n测试嵌入向量评估...")
    
    # 生成模拟数据
    np.random.seed(42)
    n_classes = 5
    n_per_class = 20
    dim = 128
    
    embeddings = []
    labels = []
    
    for i in range(n_classes):
        center = np.random.randn(dim) * 5
        class_embeddings = center + np.random.randn(n_per_class, dim) * 0.5
        embeddings.append(class_embeddings)
        labels.extend([i] * n_per_class)
    
    embeddings = np.vstack(embeddings)
    labels = np.array(labels)
    
    # 评估
    embed_metrics = EmbeddingMetrics.evaluate_embeddings(embeddings, labels)
    
    print("\n嵌入向量质量评估:")
    for k, v in embed_metrics.items():
        print(f"  {k}: {v:.4f}")
