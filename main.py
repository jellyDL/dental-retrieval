#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CAD模型匹配系统 - 主程序入口
================================

基于深度学习的扫描网格到CAD模型匹配系统

功能:
    - 预处理: 网格清理、点云采样、归一化
    - 特征提取: PointNet/PointNet++/DGCNN深度学习模型
    - 索引构建: FAISS高效向量检索
    - 模型匹配: Top-K相似CAD模型检索

使用方法:
    # 训练模型
    python main.py train --config config.yaml --data_dir data/cad_database
    
    # 构建索引
    python main.py build_index --data_dir data/cad_database --output index/cad.faiss
    
    # 查询匹配
    python main.py match --query scan.ply --index index/cad.faiss --top_k 10
    
    # 批量评估
    python main.py evaluate --queries data/queries --index index/cad.faiss

作者: CAD Matching System
版本: 1.0.0
"""

import os
import sys
import argparse
import warnings
from pathlib import Path

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))


def cmd_train(args):
    """训练模型"""
    print("=" * 60)
    print("开始训练模型")
    print("=" * 60)
    
    from train.trainer import CADMatchingTrainer
    from utils.io_utils import ConfigLoader
    
    # 加载配置
    if args.config:
        config = ConfigLoader.load_yaml(args.config)
    else:
        config = {}
    
    # 覆盖命令行参数
    if args.data_dir:
        config.setdefault('data', {})['data_dir'] = args.data_dir
    if args.model_type:
        config.setdefault('model', {})['type'] = args.model_type
    if args.epochs:
        config.setdefault('training', {})['epochs'] = args.epochs
    if args.batch_size:
        config.setdefault('training', {})['batch_size'] = args.batch_size
    if args.lr:
        config.setdefault('training', {})['lr'] = args.lr
    
    # 创建训练器
    trainer = CADMatchingTrainer(config)
    
    # 开始训练
    trainer.train()
    
    print("\n训练完成!")


def cmd_build_index(args):
    """构建FAISS索引"""
    print("=" * 60)
    print("构建特征索引")
    print("=" * 60)
    
    from database.feature_extractor import FeatureExtractor
    from database.index_builder import IndexBuilder
    
    # 1. 提取特征
    print("\n[1/2] 提取特征向量...")
    
    extractor = FeatureExtractor(
        model_type=args.model_type,
        checkpoint_path=args.checkpoint,
        embedding_dim=args.embedding_dim,
        device=args.device
    )
    
    features_path = args.output.replace('.faiss', '_features.h5')
    features, filenames = extractor.extract_from_directory(
        args.data_dir,
        output_path=features_path,
        num_points=args.num_points,
        batch_size=args.batch_size
    )
    
    print(f"提取完成: {len(filenames)} 个模型, 特征维度 {features.shape[1]}")
    
    # 2. 构建索引
    print("\n[2/2] 构建FAISS索引...")
    
    builder = IndexBuilder(
        embedding_dim=features.shape[1],
        index_type=args.index_type
    )
    
    builder.build(features, filenames)
    builder.save(args.output)
    
    print(f"\n索引已保存: {args.output}")
    print("=" * 60)


def cmd_match(args):
    """查询匹配"""
    print("=" * 60)
    print("CAD模型匹配")
    print("=" * 60)
    
    from inference.inference_engine import CADMatchingEngine
    
    # 创建推理引擎
    engine = CADMatchingEngine(
        model_path=args.checkpoint,
        index_path=args.index,
        config_path=args.config,
        device=args.device
    )
    
    # 执行匹配
    result = engine.match(args.query, top_k=args.top_k)
    
    # 打印结果
    engine.print_results(result)
    
    # 保存结果
    if args.output:
        from utils.io_utils import ConfigLoader
        ConfigLoader.save_json(result, args.output)
        print(f"\n结果已保存: {args.output}")


def cmd_evaluate(args):
    """评估系统性能"""
    print("=" * 60)
    print("系统性能评估")
    print("=" * 60)
    
    from inference.inference_engine import CADMatchingEngine
    from utils.metrics import RetrievalMetrics
    from utils.io_utils import ConfigLoader, find_files
    
    # 创建推理引擎
    engine = CADMatchingEngine(
        model_path=args.checkpoint,
        index_path=args.index,
        config_path=args.config,
        device=args.device
    )
    
    # 获取查询文件
    query_files = find_files(
        args.queries,
        pattern='*.ply',
        recursive=True
    )
    
    if not query_files:
        query_files = find_files(args.queries, pattern='*.obj', recursive=True)
    
    print(f"找到 {len(query_files)} 个查询文件")
    
    # 加载ground truth（如果有）
    gt_path = os.path.join(args.queries, 'ground_truth.json')
    ground_truth = {}
    if os.path.exists(gt_path):
        ground_truth = ConfigLoader.load_json(gt_path)
        print(f"加载ground truth: {len(ground_truth)} 条")
    
    # 批量匹配
    results = engine.batch_match(query_files, top_k=args.top_k)
    
    # 计算指标
    if ground_truth:
        metrics_calc = RetrievalMetrics()
        
        for result in results:
            query_name = Path(result['input_file']).stem
            if query_name in ground_truth:
                retrieved = [m['filename'] for m in result.get('matches', [])]
                relevant = ground_truth[query_name]
                metrics_calc.add_query_result(query_name, retrieved, relevant)
        
        metrics = metrics_calc.compute_all_metrics(k_values=[1, 5, 10])
        metrics_calc.print_metrics(metrics)
        
        # 保存指标
        if args.output:
            ConfigLoader.save_json(metrics, args.output)
    else:
        print("\n警告: 未提供ground truth，无法计算检索指标")
        print("请在查询目录下创建 ground_truth.json 文件")
    
    # 统计
    total_time = sum(r.get('timing', {}).get('total_ms', 0) for r in results)
    avg_time = total_time / len(results) if results else 0
    
    print(f"\n性能统计:")
    print(f"  总查询数: {len(results)}")
    print(f"  平均耗时: {avg_time:.1f} ms/query")
    print("=" * 60)


def cmd_demo(args):
    """运行演示"""
    print("=" * 60)
    print("CAD模型匹配系统演示")
    print("=" * 60)
    
    import numpy as np
    
    # 检查依赖
    print("\n[1] 检查依赖...")
    
    deps = {
        'torch': False,
        'numpy': False,
        'open3d': False,
        'trimesh': False,
        'faiss': False,
        'h5py': False
    }
    
    try:
        import torch
        deps['torch'] = True
        print(f"  ✓ PyTorch {torch.__version__}")
    except ImportError:
        print("  ✗ PyTorch 未安装")
    
    try:
        import numpy as np
        deps['numpy'] = True
        print(f"  ✓ NumPy {np.__version__}")
    except ImportError:
        print("  ✗ NumPy 未安装")
    
    try:
        import open3d as o3d
        deps['open3d'] = True
        print(f"  ✓ Open3D {o3d.__version__}")
    except ImportError:
        print("  ✗ Open3D 未安装 (可选)")
    
    try:
        import trimesh
        deps['trimesh'] = True
        print(f"  ✓ Trimesh {trimesh.__version__}")
    except ImportError:
        print("  ✗ Trimesh 未安装 (可选)")
    
    try:
        import faiss
        deps['faiss'] = True
        print(f"  ✓ FAISS 已安装")
    except ImportError:
        print("  ✗ FAISS 未安装 (将使用NumPy后备)")
    
    try:
        import h5py
        deps['h5py'] = True
        print(f"  ✓ h5py {h5py.__version__}")
    except ImportError:
        print("  ✗ h5py 未安装")
    
    # 测试模型
    if deps['torch']:
        print("\n[2] 测试深度学习模型...")
        
        from models import create_model
        
        for model_type in ['pointnet', 'pointnet2', 'dgcnn']:
            try:
                model = create_model(model_type, embedding_dim=512)
                
                # 测试前向传播
                x = torch.randn(2, 3, 2048)
                with torch.no_grad():
                    output = model(x)
                
                print(f"  ✓ {model_type.upper()}: 输入 {x.shape} -> 输出 {output.shape}")
            except Exception as e:
                print(f"  ✗ {model_type.upper()}: {e}")
    
    # 测试预处理
    print("\n[3] 测试预处理模块...")
    
    from preprocessing.point_sampler import PointSampler
    
    # 生成测试点云
    points = np.random.randn(5000, 3)
    sampler = PointSampler(num_points=2048)
    
    sampled = sampler.fps_sampling(points, 2048)
    print(f"  ✓ FPS采样: {points.shape} -> {sampled.shape}")
    
    # 测试索引
    print("\n[4] 测试索引模块...")
    
    features = np.random.randn(100, 512).astype(np.float32)
    
    try:
        import faiss
        index = faiss.IndexFlatL2(512)
        index.add(features)
        
        query = np.random.randn(1, 512).astype(np.float32)
        D, I = index.search(query, 5)
        
        print(f"  ✓ FAISS索引: 100个向量, Top-5检索 -> {I[0]}")
    except ImportError:
        from inference.inference_engine import NumpyIndex
        index = NumpyIndex(features)
        
        query = np.random.randn(1, 512).astype(np.float32)
        D, I = index.search(query, 5)
        
        print(f"  ✓ NumPy索引: 100个向量, Top-5检索 -> {I[0]}")
    
    print("\n" + "=" * 60)
    print("演示完成! 系统已准备就绪。")
    print("=" * 60)
    print("\n使用指南:")
    print("  1. 准备CAD模型数据集到 data/cad_database/")
    print("  2. 训练模型: python main.py train --data_dir data/cad_database")
    print("  3. 构建索引: python main.py build_index --data_dir data/cad_database --output index/cad.faiss")
    print("  4. 查询匹配: python main.py match --query scan.ply --index index/cad.faiss")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='CAD模型匹配系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  %(prog)s demo                                    # 运行演示
  %(prog)s train --config config.yaml              # 训练模型
  %(prog)s build_index --data_dir ./cad_models     # 构建索引
  %(prog)s match --query scan.ply --index cad.faiss  # 查询匹配
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='子命令')
    
    # train 命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', '-c', help='配置文件')
    train_parser.add_argument('--data_dir', '-d', help='数据目录')
    train_parser.add_argument('--model_type', '-m', default='dgcnn',
                             choices=['pointnet', 'pointnet2', 'dgcnn'])
    train_parser.add_argument('--epochs', '-e', type=int, help='训练轮数')
    train_parser.add_argument('--batch_size', '-b', type=int, help='批大小')
    train_parser.add_argument('--lr', type=float, help='学习率')
    train_parser.add_argument('--device', default='auto', help='计算设备')
    
    # build_index 命令
    index_parser = subparsers.add_parser('build_index', help='构建索引')
    index_parser.add_argument('--data_dir', '-d', required=True, help='CAD模型目录')
    index_parser.add_argument('--output', '-o', required=True, help='输出索引路径')
    index_parser.add_argument('--checkpoint', '-ckpt', help='模型检查点')
    index_parser.add_argument('--model_type', '-m', default='dgcnn',
                             choices=['pointnet', 'pointnet2', 'dgcnn'])
    index_parser.add_argument('--embedding_dim', type=int, default=512)
    index_parser.add_argument('--num_points', type=int, default=2048)
    index_parser.add_argument('--batch_size', '-b', type=int, default=32)
    index_parser.add_argument('--index_type', default='IVF',
                             choices=['Flat', 'IVF', 'HNSW', 'PQ'])
    index_parser.add_argument('--device', default='auto')
    
    # match 命令
    match_parser = subparsers.add_parser('match', help='查询匹配')
    match_parser.add_argument('--query', '-q', required=True, help='查询文件')
    match_parser.add_argument('--index', '-x', required=True, help='索引路径')
    match_parser.add_argument('--checkpoint', '-ckpt', help='模型检查点')
    match_parser.add_argument('--config', '-c', help='配置文件')
    match_parser.add_argument('--top_k', '-k', type=int, default=10)
    match_parser.add_argument('--output', '-o', help='输出JSON')
    match_parser.add_argument('--device', default='auto')
    
    # evaluate 命令
    eval_parser = subparsers.add_parser('evaluate', help='评估性能')
    eval_parser.add_argument('--queries', '-q', required=True, help='查询目录')
    eval_parser.add_argument('--index', '-x', required=True, help='索引路径')
    eval_parser.add_argument('--checkpoint', '-ckpt', help='模型检查点')
    eval_parser.add_argument('--config', '-c', help='配置文件')
    eval_parser.add_argument('--top_k', '-k', type=int, default=10)
    eval_parser.add_argument('--output', '-o', help='输出指标JSON')
    eval_parser.add_argument('--device', default='auto')
    
    # demo 命令
    demo_parser = subparsers.add_parser('demo', help='运行演示')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        return
    
    # 执行命令
    if args.command == 'train':
        cmd_train(args)
    elif args.command == 'build_index':
        cmd_build_index(args)
    elif args.command == 'match':
        cmd_match(args)
    elif args.command == 'evaluate':
        cmd_evaluate(args)
    elif args.command == 'demo':
        cmd_demo(args)


if __name__ == '__main__':
    main()
