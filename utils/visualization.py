"""
可视化工具模块
支持点云、匹配结果的可视化
"""

import numpy as np
from typing import List, Optional, Tuple, Union
import warnings

try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False

try:
    import open3d as o3d
    HAS_OPEN3D = True
except ImportError:
    HAS_OPEN3D = False

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


class PointCloudVisualizer:
    """点云可视化器"""
    
    def __init__(self, backend: str = 'auto'):
        """
        初始化可视化器
        
        Args:
            backend: 可视化后端 ('matplotlib', 'open3d', 'plotly', 'auto')
        """
        if backend == 'auto':
            if HAS_OPEN3D:
                self.backend = 'open3d'
            elif HAS_PLOTLY:
                self.backend = 'plotly'
            elif HAS_MATPLOTLIB:
                self.backend = 'matplotlib'
            else:
                raise ImportError("未找到可用的可视化库")
        else:
            self.backend = backend
    
    def visualize_point_cloud(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray] = None,
        normals: Optional[np.ndarray] = None,
        title: str = "Point Cloud",
        point_size: float = 2.0,
        save_path: Optional[str] = None
    ):
        """
        可视化单个点云
        
        Args:
            points: 点云坐标 (N, 3)
            colors: 点云颜色 (N, 3) 范围 [0, 1]
            normals: 点云法线 (N, 3)
            title: 标题
            point_size: 点大小
            save_path: 保存路径
        """
        if self.backend == 'matplotlib':
            self._vis_matplotlib(points, colors, title, point_size, save_path)
        elif self.backend == 'open3d':
            self._vis_open3d(points, colors, normals, title, point_size, save_path)
        elif self.backend == 'plotly':
            self._vis_plotly(points, colors, title, point_size, save_path)
    
    def _vis_matplotlib(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray],
        title: str,
        point_size: float,
        save_path: Optional[str]
    ):
        """Matplotlib后端"""
        fig = plt.figure(figsize=(10, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        if colors is None:
            colors = points[:, 2]  # 使用z坐标作为颜色
        
        scatter = ax.scatter(
            points[:, 0], points[:, 1], points[:, 2],
            c=colors, s=point_size, cmap='viridis'
        )
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(title)
        
        # 设置等比例坐标轴
        max_range = np.max(np.abs(points))
        ax.set_xlim([-max_range, max_range])
        ax.set_ylim([-max_range, max_range])
        ax.set_zlim([-max_range, max_range])
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    def _vis_open3d(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray],
        normals: Optional[np.ndarray],
        title: str,
        point_size: float,
        save_path: Optional[str]
    ):
        """Open3D后端"""
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        
        if colors is not None:
            pcd.colors = o3d.utility.Vector3dVector(colors)
        else:
            # 使用高度着色
            z_norm = (points[:, 2] - points[:, 2].min()) / (points[:, 2].max() - points[:, 2].min() + 1e-8)
            colors = plt.cm.viridis(z_norm)[:, :3] if HAS_MATPLOTLIB else np.column_stack([z_norm]*3)
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        if normals is not None:
            pcd.normals = o3d.utility.Vector3dVector(normals)
        
        if save_path:
            o3d.io.write_point_cloud(save_path.replace('.png', '.ply'), pcd)
        
        o3d.visualization.draw_geometries(
            [pcd],
            window_name=title,
            point_show_normal=normals is not None
        )
    
    def _vis_plotly(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray],
        title: str,
        point_size: float,
        save_path: Optional[str]
    ):
        """Plotly后端（支持交互）"""
        if colors is None:
            colors = points[:, 2]
        
        fig = go.Figure(data=[go.Scatter3d(
            x=points[:, 0],
            y=points[:, 1],
            z=points[:, 2],
            mode='markers',
            marker=dict(
                size=point_size,
                color=colors if colors.ndim == 1 else None,
                colorscale='Viridis',
                opacity=0.8
            )
        )])
        
        fig.update_layout(
            title=title,
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Z',
                aspectmode='data'
            )
        )
        
        if save_path:
            fig.write_html(save_path.replace('.png', '.html'))
        fig.show()
    
    def visualize_comparison(
        self,
        query_points: np.ndarray,
        matched_points: np.ndarray,
        query_name: str = "Query",
        matched_name: str = "Matched",
        save_path: Optional[str] = None
    ):
        """
        可视化查询与匹配结果对比
        
        Args:
            query_points: 查询点云
            matched_points: 匹配的CAD模型点云
            query_name: 查询名称
            matched_name: 匹配名称
            save_path: 保存路径
        """
        if self.backend == 'plotly' and HAS_PLOTLY:
            fig = make_subplots(
                rows=1, cols=2,
                specs=[[{'type': 'scatter3d'}, {'type': 'scatter3d'}]],
                subplot_titles=[query_name, matched_name]
            )
            
            # 查询点云
            fig.add_trace(
                go.Scatter3d(
                    x=query_points[:, 0],
                    y=query_points[:, 1],
                    z=query_points[:, 2],
                    mode='markers',
                    marker=dict(size=2, color='blue'),
                    name=query_name
                ),
                row=1, col=1
            )
            
            # 匹配点云
            fig.add_trace(
                go.Scatter3d(
                    x=matched_points[:, 0],
                    y=matched_points[:, 1],
                    z=matched_points[:, 2],
                    mode='markers',
                    marker=dict(size=2, color='red'),
                    name=matched_name
                ),
                row=1, col=2
            )
            
            fig.update_layout(title="Query vs Matched CAD Model")
            
            if save_path:
                fig.write_html(save_path)
            fig.show()
        
        elif HAS_MATPLOTLIB:
            fig = plt.figure(figsize=(16, 8))
            
            ax1 = fig.add_subplot(121, projection='3d')
            ax1.scatter(query_points[:, 0], query_points[:, 1], query_points[:, 2],
                       c='blue', s=1)
            ax1.set_title(query_name)
            
            ax2 = fig.add_subplot(122, projection='3d')
            ax2.scatter(matched_points[:, 0], matched_points[:, 1], matched_points[:, 2],
                       c='red', s=1)
            ax2.set_title(matched_name)
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.show()
    
    def visualize_retrieval_results(
        self,
        query_points: np.ndarray,
        results: List[Tuple[str, np.ndarray, float]],
        save_path: Optional[str] = None
    ):
        """
        可视化检索结果
        
        Args:
            query_points: 查询点云
            results: 检索结果列表 [(名称, 点云, 相似度), ...]
            save_path: 保存路径
        """
        n_results = len(results)
        
        if HAS_PLOTLY:
            cols = min(4, n_results + 1)
            rows = (n_results + 1 + cols - 1) // cols
            
            specs = [[{'type': 'scatter3d'} for _ in range(cols)] for _ in range(rows)]
            titles = ["Query"] + [f"{r[0]} (sim: {r[2]:.3f})" for r in results]
            
            fig = make_subplots(rows=rows, cols=cols, specs=specs, subplot_titles=titles)
            
            # 添加查询点云
            fig.add_trace(
                go.Scatter3d(
                    x=query_points[:, 0], y=query_points[:, 1], z=query_points[:, 2],
                    mode='markers', marker=dict(size=2, color='blue')
                ),
                row=1, col=1
            )
            
            # 添加匹配结果
            for i, (name, points, sim) in enumerate(results):
                row = (i + 1) // cols + 1
                col = (i + 1) % cols + 1
                
                color = 'green' if sim > 0.9 else 'orange' if sim > 0.7 else 'red'
                fig.add_trace(
                    go.Scatter3d(
                        x=points[:, 0], y=points[:, 1], z=points[:, 2],
                        mode='markers', marker=dict(size=2, color=color)
                    ),
                    row=row, col=col
                )
            
            fig.update_layout(title="CAD Retrieval Results", showlegend=False)
            
            if save_path:
                fig.write_html(save_path)
            fig.show()


class EmbeddingVisualizer:
    """特征向量可视化器（降维可视化）"""
    
    def __init__(self, method: str = 'tsne'):
        """
        初始化
        
        Args:
            method: 降维方法 ('tsne', 'pca', 'umap')
        """
        self.method = method
    
    def visualize_embeddings(
        self,
        embeddings: np.ndarray,
        labels: Optional[np.ndarray] = None,
        names: Optional[List[str]] = None,
        title: str = "Feature Embeddings",
        save_path: Optional[str] = None
    ):
        """
        可视化高维特征向量
        
        Args:
            embeddings: 特征向量 (N, D)
            labels: 类别标签 (N,)
            names: 样本名称
            title: 标题
            save_path: 保存路径
        """
        # 降维
        if self.method == 'tsne':
            from sklearn.manifold import TSNE
            reducer = TSNE(n_components=2, perplexity=min(30, len(embeddings)-1), random_state=42)
        elif self.method == 'pca':
            from sklearn.decomposition import PCA
            reducer = PCA(n_components=2)
        elif self.method == 'umap':
            try:
                import umap
                reducer = umap.UMAP(n_components=2, random_state=42)
            except ImportError:
                warnings.warn("UMAP未安装，使用t-SNE替代")
                from sklearn.manifold import TSNE
                reducer = TSNE(n_components=2, random_state=42)
        
        embeddings_2d = reducer.fit_transform(embeddings)
        
        # 可视化
        if HAS_PLOTLY:
            if labels is not None:
                fig = go.Figure(data=go.Scatter(
                    x=embeddings_2d[:, 0],
                    y=embeddings_2d[:, 1],
                    mode='markers',
                    marker=dict(color=labels, colorscale='Viridis', size=8),
                    text=names if names else None,
                    hoverinfo='text' if names else 'none'
                ))
            else:
                fig = go.Figure(data=go.Scatter(
                    x=embeddings_2d[:, 0],
                    y=embeddings_2d[:, 1],
                    mode='markers',
                    marker=dict(size=8),
                    text=names if names else None
                ))
            
            fig.update_layout(title=f"{title} ({self.method.upper()})")
            
            if save_path:
                fig.write_html(save_path)
            fig.show()
        
        elif HAS_MATPLOTLIB:
            plt.figure(figsize=(10, 10))
            scatter = plt.scatter(
                embeddings_2d[:, 0],
                embeddings_2d[:, 1],
                c=labels if labels is not None else 'blue',
                cmap='viridis',
                s=50,
                alpha=0.7
            )
            
            if labels is not None:
                plt.colorbar(scatter)
            
            plt.title(f"{title} ({self.method.upper()})")
            plt.xlabel("Component 1")
            plt.ylabel("Component 2")
            
            if save_path:
                plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.show()


def plot_training_curves(
    train_losses: List[float],
    val_losses: Optional[List[float]] = None,
    train_accs: Optional[List[float]] = None,
    val_accs: Optional[List[float]] = None,
    save_path: Optional[str] = None
):
    """
    绘制训练曲线
    
    Args:
        train_losses: 训练损失
        val_losses: 验证损失
        train_accs: 训练准确率
        val_accs: 验证准确率
        save_path: 保存路径
    """
    if not HAS_MATPLOTLIB:
        warnings.warn("Matplotlib未安装，无法绘制训练曲线")
        return
    
    n_plots = 1 + (train_accs is not None)
    fig, axes = plt.subplots(1, n_plots, figsize=(6*n_plots, 5))
    
    if n_plots == 1:
        axes = [axes]
    
    # 损失曲线
    axes[0].plot(train_losses, label='Train Loss')
    if val_losses:
        axes[0].plot(val_losses, label='Val Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Training Loss')
    axes[0].legend()
    axes[0].grid(True)
    
    # 准确率曲线
    if train_accs is not None:
        axes[1].plot(train_accs, label='Train Acc')
        if val_accs:
            axes[1].plot(val_accs, label='Val Acc')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].set_title('Training Accuracy')
        axes[1].legend()
        axes[1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    # 测试可视化
    print("测试点云可视化...")
    
    # 生成测试点云
    n_points = 1000
    theta = np.random.uniform(0, 2*np.pi, n_points)
    phi = np.random.uniform(0, np.pi, n_points)
    r = 1.0
    
    x = r * np.sin(phi) * np.cos(theta)
    y = r * np.sin(phi) * np.sin(theta)
    z = r * np.cos(phi)
    
    points = np.column_stack([x, y, z])
    
    # 可视化
    visualizer = PointCloudVisualizer(backend='auto')
    print(f"使用后端: {visualizer.backend}")
    visualizer.visualize_point_cloud(points, title="Test Sphere Point Cloud")
