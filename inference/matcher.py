#!/usr/bin/env python3
"""
CAD Model Matching - Inference Module
提供简单易用的推理接口，支持单个查询和批量处理
"""

import os
import sys
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass
import json

import numpy as np
import torch
import torch.nn.functional as F

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

from models import create_model
from preprocessing.mesh_processor import MeshProcessor
from preprocessing.point_sampler import PointSampler

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MatchResult:
    """匹配结果数据类"""
    query_path: str
    matches: List[Dict[str, Any]]
    query_embedding: Optional[np.ndarray] = None
    processing_time: float = 0.0
    
    def to_dict(self) -> Dict:
        return {
            'query_path': self.query_path,
            'matches': self.matches,
            'processing_time': self.processing_time
        }
    
    def __repr__(self) -> str:
        top_match = self.matches[0] if self.matches else None
        return f"MatchResult(query='{Path(self.query_path).name}', " \
               f"top_match='{top_match['filename'] if top_match else None}', " \
               f"similarity={top_match['similarity']:.4f if top_match else 0:.4f})"


class CADMatcher:
    """
    CAD模型匹配器 - 主要推理接口
    
    使用示例:
    ```python
    matcher = CADMatcher(
        model_path='checkpoints/best.pth',
        index_path='index/cad_index.faiss',
        model_type='dgcnn'
    )
    
    # 单个查询
    result = matcher.match('query.ply', top_k=5)
    print(result)
    
    # 批量查询
    results = matcher.match_batch(['query1.ply', 'query2.ply'])
    ```
    """
    
    def __init__(
        self,
        model_path: str,
        index_path: str,
        model_type: str = 'dgcnn',
        embedding_dim: int = 512,
        num_points: int = 2048,
        use_normals: bool = True,
        device: Optional[str] = None
    ):
        """
        初始化匹配器
        
        Args:
            model_path: 模型权重路径
            index_path: FAISS索引路径
            model_type: 模型类型 ('pointnet', 'pointnet2', 'dgcnn')
            embedding_dim: 嵌入维度
            num_points: 点数
            use_normals: 是否使用法向量
            device: 计算设备
        """
        self.device = torch.device(
            device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        )
        self.num_points = num_points
        self.use_normals = use_normals
        self.embedding_dim = embedding_dim
        
        # Initialize components
        self.mesh_processor = MeshProcessor()
        self.point_sampler = PointSampler(num_points)
        
        # Load model
        self._load_model(model_path, model_type, embedding_dim)
        
        # Load index
        self._load_index(index_path)
        
        logger.info(f"CADMatcher initialized on {self.device}")
        logger.info(f"Database contains {len(self.filenames)} CAD models")
    
    def _load_model(self, model_path: str, model_type: str, embedding_dim: int):
        """加载训练好的模型"""
        input_channels = 6 if self.use_normals else 3
        
        self.model = create_model(
            model_type=model_type,
            embedding_dim=embedding_dim,
            input_channels=input_channels
        )
        
        # Load weights
        checkpoint = torch.load(model_path, map_location=self.device)
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # Handle DataParallel weights
        new_state_dict = {}
        for k, v in state_dict.items():
            name = k.replace('module.', '')
            new_state_dict[name] = v
        
        self.model.load_state_dict(new_state_dict)
        self.model = self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Loaded model from {model_path}")
    
    def _load_index(self, index_path: str):
        """加载FAISS索引"""
        index_path = Path(index_path)
        
        # Try FAISS first
        try:
            import faiss
            self.index = faiss.read_index(str(index_path))
            self.use_faiss = True
        except ImportError:
            # Fallback to numpy
            data = np.load(index_path.with_suffix('.npz'))
            self.index = data['embeddings']
            self.use_faiss = False
            logger.warning("FAISS not available, using NumPy fallback")
        
        # Load metadata
        meta_path = index_path.with_suffix('.json')
        if meta_path.exists():
            with open(meta_path, 'r') as f:
                metadata = json.load(f)
            self.filenames = metadata.get('filenames', [])
            self.categories = metadata.get('categories', [])
        else:
            # Try pickle fallback
            import pickle
            pkl_path = index_path.with_suffix('.pkl')
            if pkl_path.exists():
                with open(pkl_path, 'rb') as f:
                    metadata = pickle.load(f)
                self.filenames = metadata.get('filenames', [])
                self.categories = metadata.get('categories', [])
            else:
                self.filenames = [f"model_{i}" for i in range(
                    self.index.ntotal if self.use_faiss else len(self.index)
                )]
                self.categories = []
        
        logger.info(f"Loaded index from {index_path}")
    
    def preprocess(self, mesh_path: str) -> torch.Tensor:
        """
        预处理网格文件
        
        Args:
            mesh_path: 网格文件路径
            
        Returns:
            预处理后的点云张量 [1, C, N]
        """
        mesh_path = Path(mesh_path)
        
        # Load and process mesh
        if mesh_path.suffix.lower() in ['.step', '.stp', '.iges', '.igs']:
            mesh = self.mesh_processor.load_cad_file(str(mesh_path))
        else:
            mesh = self.mesh_processor.load_mesh(str(mesh_path))
        
        if mesh is None:
            raise ValueError(f"Failed to load mesh: {mesh_path}")
        
        # Clean mesh
        mesh = self.mesh_processor.clean_mesh(mesh)
        
        # Normalize
        mesh = self.mesh_processor.normalize_mesh(mesh)
        
        # Sample points
        points = self.point_sampler.sample_uniform(mesh, self.num_points)
        
        # Add normals if needed
        if self.use_normals:
            normals = self.point_sampler.estimate_normals(points)
            points = np.hstack([points, normals])
        
        # Convert to tensor
        points = torch.FloatTensor(points).unsqueeze(0)  # [1, N, C]
        points = points.transpose(1, 2)  # [1, C, N]
        
        return points.to(self.device)
    
    @torch.no_grad()
    def extract_embedding(self, points: torch.Tensor) -> np.ndarray:
        """
        提取嵌入特征
        
        Args:
            points: 点云张量 [B, C, N]
            
        Returns:
            嵌入向量 [B, D]
        """
        embedding = self.model(points)
        embedding = F.normalize(embedding, dim=1)
        return embedding.cpu().numpy()
    
    def search(self, embedding: np.ndarray, top_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        在索引中搜索相似模型
        
        Args:
            embedding: 查询嵌入 [1, D]
            top_k: 返回数量
            
        Returns:
            (distances, indices)
        """
        if self.use_faiss:
            distances, indices = self.index.search(embedding.astype(np.float32), top_k)
        else:
            # NumPy fallback
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            similarities = np.dot(self.index, embedding.T).squeeze()
            indices = np.argsort(similarities)[::-1][:top_k]
            distances = 1 - similarities[indices]  # Convert to distance
            indices = indices.reshape(1, -1)
            distances = distances.reshape(1, -1)
        
        return distances, indices
    
    def match(
        self,
        query_path: str,
        top_k: int = 10,
        return_embedding: bool = False
    ) -> MatchResult:
        """
        匹配单个查询
        
        Args:
            query_path: 查询网格路径
            top_k: 返回数量
            return_embedding: 是否返回嵌入向量
            
        Returns:
            MatchResult对象
        """
        import time
        start_time = time.time()
        
        # Preprocess
        points = self.preprocess(query_path)
        
        # Extract embedding
        embedding = self.extract_embedding(points)
        
        # Search
        distances, indices = self.search(embedding, top_k)
        
        # Format results
        matches = []
        for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
            similarity = 1.0 / (1.0 + dist)
            match_info = {
                'rank': i + 1,
                'index': int(idx),
                'filename': self.filenames[idx] if idx < len(self.filenames) else f"model_{idx}",
                'distance': float(dist),
                'similarity': float(similarity)
            }
            if self.categories and idx < len(self.categories):
                match_info['category'] = self.categories[idx]
            matches.append(match_info)
        
        processing_time = time.time() - start_time
        
        return MatchResult(
            query_path=str(query_path),
            matches=matches,
            query_embedding=embedding if return_embedding else None,
            processing_time=processing_time
        )
    
    def match_batch(
        self,
        query_paths: List[str],
        top_k: int = 10,
        batch_size: int = 32
    ) -> List[MatchResult]:
        """
        批量匹配
        
        Args:
            query_paths: 查询路径列表
            top_k: 每个查询返回数量
            batch_size: 批处理大小
            
        Returns:
            MatchResult列表
        """
        results = []
        
        for i in range(0, len(query_paths), batch_size):
            batch_paths = query_paths[i:i + batch_size]
            
            # Preprocess batch
            points_list = []
            valid_paths = []
            
            for path in batch_paths:
                try:
                    points = self.preprocess(path)
                    points_list.append(points)
                    valid_paths.append(path)
                except Exception as e:
                    logger.warning(f"Failed to process {path}: {e}")
                    results.append(MatchResult(
                        query_path=str(path),
                        matches=[],
                        processing_time=0.0
                    ))
            
            if not points_list:
                continue
            
            # Batch inference
            points_batch = torch.cat(points_list, dim=0)
            embeddings = self.extract_embedding(points_batch)
            
            # Search for each query
            for j, path in enumerate(valid_paths):
                distances, indices = self.search(embeddings[j:j+1], top_k)
                
                matches = []
                for k, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                    similarity = 1.0 / (1.0 + dist)
                    matches.append({
                        'rank': k + 1,
                        'index': int(idx),
                        'filename': self.filenames[idx] if idx < len(self.filenames) else f"model_{idx}",
                        'distance': float(dist),
                        'similarity': float(similarity)
                    })
                
                results.append(MatchResult(
                    query_path=str(path),
                    matches=matches
                ))
        
        return results
    
    def find_exact_match(
        self,
        query_path: str,
        threshold: float = 0.95
    ) -> Optional[Dict[str, Any]]:
        """
        查找精确匹配
        
        Args:
            query_path: 查询路径
            threshold: 相似度阈值
            
        Returns:
            如果找到精确匹配返回匹配信息，否则返回None
        """
        result = self.match(query_path, top_k=1)
        
        if result.matches and result.matches[0]['similarity'] >= threshold:
            return result.matches[0]
        
        return None
    
    def compute_similarity(
        self,
        mesh_path1: str,
        mesh_path2: str
    ) -> float:
        """
        计算两个网格的相似度
        
        Args:
            mesh_path1: 第一个网格路径
            mesh_path2: 第二个网格路径
            
        Returns:
            相似度分数 [0, 1]
        """
        points1 = self.preprocess(mesh_path1)
        points2 = self.preprocess(mesh_path2)
        
        emb1 = self.extract_embedding(points1)
        emb2 = self.extract_embedding(points2)
        
        similarity = np.dot(emb1, emb2.T).item()
        
        return float(similarity)


class CADMatcherAsync:
    """
    异步版本的CAD匹配器 - 用于高并发场景
    """
    
    def __init__(self, *args, **kwargs):
        self.matcher = CADMatcher(*args, **kwargs)
    
    async def match_async(self, query_path: str, top_k: int = 10) -> MatchResult:
        """异步匹配"""
        import asyncio
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self.matcher.match(query_path, top_k)
        )
        return result
    
    async def match_batch_async(
        self,
        query_paths: List[str],
        top_k: int = 10
    ) -> List[MatchResult]:
        """异步批量匹配"""
        import asyncio
        tasks = [self.match_async(path, top_k) for path in query_paths]
        results = await asyncio.gather(*tasks)
        return list(results)


# ==================== REST API ====================

def create_api_server(matcher: CADMatcher, host: str = '0.0.0.0', port: int = 8000):
    """
    创建REST API服务器
    
    需要安装: pip install fastapi uvicorn python-multipart
    """
    try:
        from fastapi import FastAPI, File, UploadFile, HTTPException
        from fastapi.responses import JSONResponse
        import uvicorn
        import tempfile
        import shutil
    except ImportError:
        logger.error("FastAPI not installed. Run: pip install fastapi uvicorn python-multipart")
        return
    
    app = FastAPI(
        title="CAD Model Matching API",
        description="Deep learning based CAD model matching service",
        version="1.0.0"
    )
    
    @app.get("/health")
    async def health_check():
        return {"status": "healthy", "models": len(matcher.filenames)}
    
    @app.post("/match")
    async def match_mesh(
        file: UploadFile = File(...),
        top_k: int = 10
    ):
        """上传网格文件进行匹配"""
        # Save uploaded file
        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
        
        try:
            result = matcher.match(tmp_path, top_k=top_k)
            return JSONResponse(content=result.to_dict())
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            os.unlink(tmp_path)
    
    @app.post("/similarity")
    async def compute_similarity(
        file1: UploadFile = File(...),
        file2: UploadFile = File(...)
    ):
        """计算两个网格的相似度"""
        # Save files
        paths = []
        for f in [file1, file2]:
            suffix = Path(f.filename).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                shutil.copyfileobj(f.file, tmp)
                paths.append(tmp.name)
        
        try:
            similarity = matcher.compute_similarity(paths[0], paths[1])
            return {"similarity": similarity}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
        finally:
            for p in paths:
                os.unlink(p)
    
    @app.get("/database/stats")
    async def database_stats():
        """获取数据库统计信息"""
        return {
            "total_models": len(matcher.filenames),
            "embedding_dim": matcher.embedding_dim,
            "index_type": "FAISS" if matcher.use_faiss else "NumPy"
        }
    
    uvicorn.run(app, host=host, port=port)


# ==================== CLI ====================

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='CAD Model Matching Inference')
    parser.add_argument('--model', type=str, required=True, help='Model checkpoint path')
    parser.add_argument('--index', type=str, required=True, help='FAISS index path')
    parser.add_argument('--model_type', type=str, default='dgcnn', 
                       choices=['pointnet', 'pointnet2', 'dgcnn'])
    parser.add_argument('--embedding_dim', type=int, default=512)
    parser.add_argument('--num_points', type=int, default=2048)
    
    subparsers = parser.add_subparsers(dest='command')
    
    # Match command
    match_parser = subparsers.add_parser('match', help='Match a query mesh')
    match_parser.add_argument('--query', type=str, required=True, help='Query mesh path')
    match_parser.add_argument('--top_k', type=int, default=10)
    match_parser.add_argument('--output', type=str, default=None, help='Output JSON path')
    
    # Batch command
    batch_parser = subparsers.add_parser('batch', help='Batch matching')
    batch_parser.add_argument('--input_dir', type=str, required=True)
    batch_parser.add_argument('--output', type=str, required=True)
    batch_parser.add_argument('--top_k', type=int, default=10)
    
    # Server command
    server_parser = subparsers.add_parser('server', help='Start API server')
    server_parser.add_argument('--host', type=str, default='0.0.0.0')
    server_parser.add_argument('--port', type=int, default=8000)
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Initialize matcher
    matcher = CADMatcher(
        model_path=args.model,
        index_path=args.index,
        model_type=args.model_type,
        embedding_dim=args.embedding_dim,
        num_points=args.num_points
    )
    
    if args.command == 'match':
        result = matcher.match(args.query, top_k=args.top_k)
        
        print(f"\nQuery: {args.query}")
        print(f"Processing time: {result.processing_time:.3f}s")
        print("\nTop matches:")
        for m in result.matches:
            print(f"  {m['rank']}. {m['filename']} (similarity: {m['similarity']:.4f})")
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result.to_dict(), f, indent=2)
            print(f"\nResults saved to {args.output}")
    
    elif args.command == 'batch':
        input_dir = Path(args.input_dir)
        query_paths = list(input_dir.glob('*.ply')) + list(input_dir.glob('*.obj')) + \
                     list(input_dir.glob('*.stl'))
        
        print(f"Processing {len(query_paths)} queries...")
        results = matcher.match_batch([str(p) for p in query_paths], top_k=args.top_k)
        
        output_data = [r.to_dict() for r in results]
        with open(args.output, 'w') as f:
            json.dump(output_data, f, indent=2)
        
        print(f"Results saved to {args.output}")
    
    elif args.command == 'server':
        print(f"Starting API server on {args.host}:{args.port}")
        create_api_server(matcher, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
