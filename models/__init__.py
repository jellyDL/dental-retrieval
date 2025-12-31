"""
模型模块
"""

from .pointnet import PointNet, PointNetEncoder, feature_transform_regularizer
from .pointnet2 import PointNet2, PointNetSetAbstraction, PointNetSetAbstractionMsg
from .dgcnn import DGCNN, DGCNNPart, get_graph_feature, knn
from .siamese import (
    SiameseNetwork, 
    TripletNetwork, 
    ContrastiveNetwork, 
    MetricLearningModel,
    ArcFaceHead
)

__all__ = [
    'PointNet',
    'PointNetEncoder',
    'PointNet2',
    'PointNetSetAbstraction',
    'PointNetSetAbstractionMsg',
    'DGCNN',
    'DGCNNPart',
    'SiameseNetwork',
    'TripletNetwork',
    'ContrastiveNetwork',
    'MetricLearningModel',
    'ArcFaceHead',
    'feature_transform_regularizer',
    'get_graph_feature',
    'knn',
    'create_model',
    'get_model'
]


def create_model(model_type: str, **kwargs):
    """
    工厂函数: 根据类型创建模型
    
    Args:
        model_type: 模型类型 ('pointnet', 'pointnet2', 'dgcnn', 'siamese', 'triplet', 'contrastive', 'metric')
        **kwargs: 模型参数
            - embedding_dim: 嵌入维度 (默认 512)
            - input_channels: 输入通道数 (默认 3)
            - k: DGCNN的K近邻数 (默认 20)
            
    Returns:
        model: 模型实例
        
    Example:
        model = create_model('dgcnn', embedding_dim=512, k=20)
    """
    model_map = {
        'pointnet': PointNet,
        'pointnet2': PointNet2,
        'dgcnn': DGCNN,
        'siamese': SiameseNetwork,
        'triplet': TripletNetwork,
        'contrastive': ContrastiveNetwork,
        'metric': MetricLearningModel
    }
    
    if model_type not in model_map:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(model_map.keys())}")
    
    # 过滤掉模型不接受的参数
    invalid_keys = ['num_points', 'num_workers', 'data_dir', 'batch_size', 
                    'epochs', 'lr', 'margin', 'save_dir', 'normalize']
    filtered_kwargs = {k: v for k, v in kwargs.items() if k not in invalid_keys}
    
    return model_map[model_type](**filtered_kwargs)


# 别名，保持向后兼容
get_model = create_model