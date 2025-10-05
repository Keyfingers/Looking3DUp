"""
统一解码器模块 - 自动驾驶道路异常检测的核心创新
实现同时重构图像和点云的统一解码器
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, repeat
import math

class UnifiedDecoder(nn.Module):
    """
    统一解码器：从融合特征中并行重构图像和点云
    这是道路异常检测系统的核心创新模块
    """
    
    def __init__(self, 
                 input_dim=128,  # 融合特征维度
                 image_channels=3,  # 图像通道数
                 point_cloud_dim=4,  # 点云维度 (x,y,z,intensity)
                 hidden_dim=256,
                 num_layers=4):
        super(UnifiedDecoder, self).__init__()
        
        self.input_dim = input_dim
        self.image_channels = image_channels
        self.point_cloud_dim = point_cloud_dim
        self.hidden_dim = hidden_dim
        
        # 共享的特征处理层
        self.shared_processor = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        
        # 图像重构分支
        self.image_branch = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, image_channels * 16 * 16),  # 重构为16x16图像
            nn.Sigmoid()  # 确保像素值在[0,1]范围内
        )
        
        # 点云重构分支
        self.point_cloud_branch = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, point_cloud_dim * 1024),  # 重构为1024个点
            nn.Tanh()  # 点云坐标在[-1,1]范围内
        )
        
        # 注意力机制用于特征选择
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=8,
            batch_first=True
        )
        
        # 位置编码
        self.pos_encoding = PositionalEncoding(hidden_dim)
        
    def forward(self, fused_features):
        """
        前向传播：从融合特征重构图像和点云
        
        Args:
            fused_features: 融合后的特征 [B, H*W, C]
            
        Returns:
            reconstructed_image: 重构的图像 [B, 3, 16, 16]
            reconstructed_point_cloud: 重构的点云 [B, N, 4]
        """
        B, seq_len, C = fused_features.shape
        
        # 添加位置编码
        fused_features = self.pos_encoding(fused_features)
        
        # 共享特征处理
        shared_features = self.shared_processor(fused_features)  # [B, seq_len, hidden_dim]
        
        # 自注意力机制
        attended_features, _ = self.attention(
            shared_features, shared_features, shared_features
        )
        
        # 全局特征聚合
        global_features = torch.mean(attended_features, dim=1)  # [B, hidden_dim]
        
        # 图像重构
        image_features = self.image_branch(global_features)  # [B, 3*16*16]
        reconstructed_image = image_features.view(B, self.image_channels, 16, 16)
        
        # 点云重构
        point_cloud_features = self.point_cloud_branch(global_features)  # [B, 4*1024]
        reconstructed_point_cloud = point_cloud_features.view(B, 1024, self.point_cloud_dim)
        
        return reconstructed_image, reconstructed_point_cloud


class PositionalEncoding(nn.Module):
    """位置编码模块"""
    
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
        
    def forward(self, x):
        return x + self.pe[:x.size(1), :].transpose(0, 1)


class AnomalyScorer(nn.Module):
    """
    异常评分模块：基于重构误差计算异常分数
    """
    
    def __init__(self, 
                 image_weight=0.6,  # 图像重构误差权重
                 point_cloud_weight=0.4):  # 点云重构误差权重
        super(AnomalyScorer, self).__init__()
        
        self.image_weight = image_weight
        self.point_cloud_weight = point_cloud_weight
        
        # 图像重构误差计算
        self.image_mse = nn.MSELoss(reduction='none')
        
        # 点云重构误差计算（Chamfer Distance）
        self.point_cloud_mse = nn.MSELoss(reduction='none')
        
    def chamfer_distance(self, pred_points, gt_points):
        """
        计算Chamfer距离
        Args:
            pred_points: 预测点云 [B, N, 3]
            gt_points: 真实点云 [B, M, 3]
        Returns:
            chamfer_dist: Chamfer距离
        """
        B, N, _ = pred_points.shape
        M = gt_points.shape[1]
        
        # 计算所有点对之间的距离
        pred_expanded = pred_points.unsqueeze(2).expand(B, N, M, 3)
        gt_expanded = gt_points.unsqueeze(1).expand(B, N, M, 3)
        
        distances = torch.sum((pred_expanded - gt_expanded) ** 2, dim=3)  # [B, N, M]
        
        # 计算Chamfer距离
        min_dist_pred_to_gt = torch.min(distances, dim=2)[0]  # [B, N]
        min_dist_gt_to_pred = torch.min(distances, dim=1)[0]  # [B, M]
        
        chamfer_dist = torch.mean(min_dist_pred_to_gt, dim=1) + torch.mean(min_dist_gt_to_pred, dim=1)
        
        return chamfer_dist
    
    def forward(self, 
                reconstructed_image, original_image,
                reconstructed_point_cloud, original_point_cloud):
        """
        计算异常分数
        
        Args:
            reconstructed_image: 重构图像 [B, 3, H, W]
            original_image: 原始图像 [B, 3, H, W]
            reconstructed_point_cloud: 重构点云 [B, N, 4]
            original_point_cloud: 原始点云 [B, M, 4]
            
        Returns:
            anomaly_score: 异常分数 [B]
            image_error: 图像重构误差 [B]
            point_cloud_error: 点云重构误差 [B]
        """
        # 调整图像尺寸以匹配
        if reconstructed_image.shape != original_image.shape:
            reconstructed_image = F.interpolate(
                reconstructed_image, 
                size=original_image.shape[2:], 
                mode='bilinear', 
                align_corners=False
            )
        
        # 计算图像重构误差
        image_error = self.image_mse(reconstructed_image, original_image)
        image_error = torch.mean(image_error.view(image_error.shape[0], -1), dim=1)  # [B]
        
        # 计算点云重构误差（使用Chamfer距离）
        # 只使用xyz坐标计算距离，忽略强度信息
        pred_xyz = reconstructed_point_cloud[:, :, :3]  # [B, N, 3]
        gt_xyz = original_point_cloud[:, :, :3]  # [B, M, 3]
        
        point_cloud_error = self.chamfer_distance(pred_xyz, gt_xyz)  # [B]
        
        # 计算最终异常分数
        anomaly_score = (self.image_weight * image_error + 
                        self.point_cloud_weight * point_cloud_error)
        
        return anomaly_score, image_error, point_cloud_error


class RoadAnomalyDetector(nn.Module):
    """
    道路异常检测器：整合统一解码器和异常评分器
    """
    
    def __init__(self, 
                 input_dim=128,
                 image_channels=3,
                 point_cloud_dim=4,
                 hidden_dim=256,
                 image_weight=0.6,
                 point_cloud_weight=0.4):
        super(RoadAnomalyDetector, self).__init__()
        
        self.unified_decoder = UnifiedDecoder(
            input_dim=input_dim,
            image_channels=image_channels,
            point_cloud_dim=point_cloud_dim,
            hidden_dim=hidden_dim
        )
        
        self.anomaly_scorer = AnomalyScorer(
            image_weight=image_weight,
            point_cloud_weight=point_cloud_weight
        )
        
    def forward(self, fused_features, original_image, original_point_cloud):
        """
        前向传播：检测道路异常
        
        Args:
            fused_features: 融合特征 [B, H*W, C]
            original_image: 原始图像 [B, 3, H, W]
            original_point_cloud: 原始点云 [B, N, 4]
            
        Returns:
            anomaly_score: 异常分数 [B]
            reconstructed_image: 重构图像 [B, 3, H, W]
            reconstructed_point_cloud: 重构点云 [B, N, 4]
            image_error: 图像重构误差 [B]
            point_cloud_error: 点云重构误差 [B]
        """
        # 使用统一解码器重构图像和点云
        reconstructed_image, reconstructed_point_cloud = self.unified_decoder(fused_features)
        
        # 计算异常分数
        anomaly_score, image_error, point_cloud_error = self.anomaly_scorer(
            reconstructed_image, original_image,
            reconstructed_point_cloud, original_point_cloud
        )
        
        return {
            'anomaly_score': anomaly_score,
            'reconstructed_image': reconstructed_image,
            'reconstructed_point_cloud': reconstructed_point_cloud,
            'image_error': image_error,
            'point_cloud_error': point_cloud_error
        }


if __name__ == "__main__":
    # 测试统一解码器
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试数据
    batch_size = 2
    seq_len = 256  # 16x16特征图
    input_dim = 128
    
    fused_features = torch.randn(batch_size, seq_len, input_dim).to(device)
    original_image = torch.randn(batch_size, 3, 256, 256).to(device)
    original_point_cloud = torch.randn(batch_size, 2048, 4).to(device)
    
    # 创建模型
    detector = RoadAnomalyDetector().to(device)
    
    # 前向传播
    with torch.no_grad():
        results = detector(fused_features, original_image, original_point_cloud)
    
    print("测试结果:")
    print(f"异常分数形状: {results['anomaly_score'].shape}")
    print(f"重构图像形状: {results['reconstructed_image'].shape}")
    print(f"重构点云形状: {results['reconstructed_point_cloud'].shape}")
    print(f"图像误差形状: {results['image_error'].shape}")
    print(f"点云误差形状: {results['point_cloud_error'].shape}")
    
    print("统一解码器测试完成！")
