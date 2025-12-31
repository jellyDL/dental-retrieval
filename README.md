# 扫描网格与CAD模型深度学习匹配系统

## 完整技术方案

### 1. 系统概述

本系统实现了基于深度学习的扫描网格(Scanned Mesh)与CAD模型数据库匹配功能。核心思想是利用深度神经网络提取3D形状的特征向量,然后通过特征向量相似度进行检索匹配。

### 2. 系统架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        系统整体架构                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐   │
│  │  扫描网格输入  │───▶│  预处理模块   │───▶│   点云采样模块    │   │
│  │  (Mesh/PLY)  │    │  (清洗/归一化) │    │  (均匀采样N点)   │   │
│  └──────────────┘    └──────────────┘    └────────┬─────────┘   │
│                                                    │             │
│                                                    ▼             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              深度学习特征提取网络                           │   │
│  │  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐   │   │
│  │  │  PointNet++ │  │   DGCNN     │  │  Siamese Net    │   │   │
│  │  │  (层级特征)  │  │ (动态图卷积) │  │   (度量学习)     │   │   │
│  │  └─────────────┘  └─────────────┘  └─────────────────┘   │   │
│  └────────────────────────────────┬─────────────────────────┘   │
│                               │                                  │
│                               ▼                                  │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              特征向量 (512/1024维)                         │   │
│  └────────────────────────────┬─────────────────────────────┘   │
│                               │                                  │
│         ┌─────────────────────┴─────────────────────┐           │
│         ▼                                           ▼           │
│  ┌──────────────┐                         ┌──────────────────┐  │
│  │  FAISS索引   │                         │  CAD特征数据库    │  │
│  │  (向量检索)   │◀────────────────────────│  (离线预计算)    │  │
│  └──────┬───────┘                         └──────────────────┘  │
│         │                                                        │
│         ▼                                                        │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              Top-K 匹配结果                                │   │
│  └──────────────────────────────────────────────────────────┘   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 3. 核心技术方案

#### 3.1 数据预处理流程

1. **网格清洗**: 去除重复顶点、非流形边、孤立顶点
2. **几何归一化**: 中心化 + 尺度归一化到单位球
3. **点云采样**: 从网格表面均匀采样固定数量点(通常2048或4096点)
4. **数据增强**: 随机旋转、抖动、dropout

#### 3.2 特征提取网络选择

| 网络架构 | 优点 | 缺点 | 推荐场景 |
|---------|------|------|---------|
| PointNet | 简单高效、置换不变 | 忽略局部结构 | 快速原型验证 |
| PointNet++ | 层级特征学习、多尺度 | 计算开销较大 | 精度要求高 |
| DGCNN | 动态图、边特征丰富 | 内存占用大 | 复杂形状 |
| Point Transformer | 注意力机制、全局感知 | 训练成本高 | SOTA精度 |

#### 3.3 度量学习策略

- **Triplet Loss**: 拉近同类、推远异类
- **Contrastive Loss**: 成对样本约束
- **ArcFace/CosFace**: 角度边界增强

### 4. 参考开源项目

| 项目名称 | GitHub地址 | 说明 |
|---------|-----------|------|
| PointNet | https://github.com/charlesq34/pointnet | 官方TensorFlow实现 |
| PointNet++ | https://github.com/charlesq34/pointnet2 | 官方TensorFlow实现 |
| Pointnet_Pointnet2_pytorch | https://github.com/yanx27/Pointnet_Pointnet2_pytorch | PyTorch实现 |
| DGCNN | https://github.com/WangYueFt/dgcnn | 官方实现 |
| DGCNN PyTorch | https://github.com/antao97/dgcnn.pytorch | PyTorch实现 |
| learning3d | https://github.com/vinits5/learning3d | 3D深度学习工具包 |
| Open3D-PointNet | https://github.com/isl-org/Open3D-PointNet | Open3D集成 |

### 5. 数据集

- **ModelNet40**: 40类3D模型,12,311个CAD模型
- **ShapeNet**: 大规模3D模型数据集,55个类别
- **ABC Dataset**: 100万CAD模型,工业级
- **ESB/DSB**: 工程零件基准数据集

### 6. 使用流程

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 预处理CAD数据库,提取特征
python database/feature_extractor.py --cad_dir data/cad_database --output features.h5

# 3. 构建FAISS索引
python database/index_builder.py --features features.h5 --index cad_index.faiss

# 4. 训练特征提取网络(可选)
python train/train_triplet.py --config config.yaml

# 5. 运行匹配
python inference/matcher.py --query scan.ply --index cad_index.faiss --top_k 5
```


```
## 训练
# 基础训练
python train/train_scan2cad.py \
    --cad_dir data/cad \
    --scan_dir data/scan \
    --model dgcnn \
    --epochs 100 \
    --batch_size 32 \
    --lr 0.001

# 使用难负样本挖掘（推荐，效果更好）
python train/train_scan2cad.py \
    --cad_dir data/cad \
    --scan_dir data/scan \
    --model dgcnn \
    --epochs 100 \
    --hard_negative

# 指定验证集
python train/train_scan2cad.py \
    --cad_dir data/train/cad \
    --scan_dir data/train/scan \
    --val_cad_dir data/val/cad \
    --val_scan_dir data/val/scan \
    --epochs 100
```

### 三元组采样逻辑
```
Anchor:   scan/tooth_001.ply    (扫描数据)
Positive: cad/tooth_001.ply     (同名CAD模型 ✓)
Negative: cad/tooth_XXX.ply     (随机不同名CAD模型 ✗)

```