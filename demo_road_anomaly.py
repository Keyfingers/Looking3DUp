"""
道路异常检测演示脚本
基于Looking3D架构改造的自动驾驶道路异常检测系统演示
"""

import os
import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torchvision.transforms as transforms
import albumentations as A
from typing import Dict, List, Tuple, Optional
import json
import glob

from train_road_anomaly import build_road_anomaly_network, forward_road_anomaly_detection
from data.road_dataset import RoadAnomalyDataset
from models.unified_decoder import RoadAnomalyDetector


class RoadAnomalyDemo:
    """
    道路异常检测演示类
    """
    
    def __init__(self, 
                 model_path: str,
                 device: str = 'cuda',
                 image_size: int = 256,
                 point_cloud_size: int = 2048):
        """
        初始化演示系统
        
        Args:
            model_path: 模型路径
            device: 设备
            image_size: 图像尺寸
            point_cloud_size: 点云大小
        """
        self.device = device
        self.image_size = image_size
        self.point_cloud_size = point_cloud_size
        
        # 加载模型
        self.models = self._load_model(model_path)
        
        # 设置图像变换
        self._setup_transforms()
        
        # 异常类型映射
        self.anomaly_types = {
            'pothole': '坑洞',
            'crack': '裂缝', 
            'obstacle': '障碍物',
            'damage': '路面损坏',
            'debris': '碎片',
            'normal': '正常'
        }
        
        # 严重程度映射
        self.severity_levels = {
            0.0: '正常',
            0.2: '轻微',
            0.4: '中等',
            0.6: '严重',
            0.8: '非常严重',
            1.0: '危险'
        }
    
    def _load_model(self, model_path: str):
        """加载训练好的模型"""
        print(f"加载模型: {model_path}")
        
        # 构建网络
        models = build_road_anomaly_network(
            batch_size=1,
            device=self.device,
            distributed=False,
            resume_ckpt=model_path,
            local_rank=0
        )
        
        # 设置为评估模式
        for model in models:
            model.eval()
        
        print("模型加载完成")
        return models
    
    def _setup_transforms(self):
        """设置图像变换"""
        self.image_transform = A.Compose([
            A.Resize(self.image_size, self.image_size),
            A.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    
    def _generate_synthetic_point_cloud(self) -> np.ndarray:
        """生成合成点云数据"""
        n_points = self.point_cloud_size
        
        # 道路平面点云
        road_points = np.random.uniform(-10, 10, (n_points//2, 2))
        road_z = np.zeros((n_points//2, 1))
        road_intensity = np.random.uniform(0.3, 0.7, (n_points//2, 1))
        
        # 周围环境点云
        env_points = np.random.uniform(-20, 20, (n_points//2, 2))
        env_z = np.random.uniform(0, 5, (n_points//2, 1))
        env_intensity = np.random.uniform(0.1, 0.9, (n_points//2, 1))
        
        # 合并点云
        road_cloud = np.concatenate([road_points, road_z, road_intensity], axis=1)
        env_cloud = np.concatenate([env_points, env_z, env_intensity], axis=1)
        
        point_cloud = np.concatenate([road_cloud, env_cloud], axis=0)
        np.random.shuffle(point_cloud)
        
        return point_cloud[:self.point_cloud_size]
    
    def _generate_multiview_images(self, image: np.ndarray) -> List[np.ndarray]:
        """生成多视角图像"""
        multiview_images = []
        
        for i in range(5):  # 生成5个视角
            # 随机变换
            angle = np.random.uniform(-15, 15)
            scale = np.random.uniform(0.9, 1.1)
            
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # 旋转和缩放
            M = cv2.getRotationMatrix2D(center, angle, scale)
            transformed_image = cv2.warpAffine(image, M, (w, h))
            
            # 应用变换
            transformed = self.image_transform(image=transformed_image)
            transformed_tensor = torch.from_numpy(transformed['image']).permute(2, 0, 1).float()
            multiview_images.append(transformed_tensor)
        
        return multiview_images
    
    def _generate_3d_position_encoding(self) -> torch.Tensor:
        """生成3D位置编码"""
        pos_enc3d_list = []
        
        for i in range(5):
            pos_enc = np.random.randn(32, 32, 3)
            pos_enc3d_list.append(pos_enc)
        
        return torch.from_numpy(np.stack(pos_enc3d_list, axis=0)).float()
    
    def predict_single_image(self, 
                           image_path: str,
                           point_cloud_path: Optional[str] = None,
                           calibration_path: Optional[str] = None) -> Dict:
        """
        对单张图像进行道路异常检测
        
        Args:
            image_path: 图像路径
            point_cloud_path: 点云路径（可选）
            calibration_path: 标定文件路径（可选）
            
        Returns:
            result: 检测结果字典
        """
        
        # 加载图像
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        
        # 应用变换
        transformed = self.image_transform(image=image)
        image_tensor = torch.from_numpy(transformed['image']).permute(2, 0, 1).float().unsqueeze(0).to(self.device)
        
        # 加载或生成点云
        if point_cloud_path and os.path.exists(point_cloud_path):
            # 这里可以添加真实的点云加载逻辑
            point_cloud = self._generate_synthetic_point_cloud()
        else:
            point_cloud = self._generate_synthetic_point_cloud()
        
        point_cloud_tensor = torch.from_numpy(point_cloud).float().unsqueeze(0).to(self.device)
        
        # 生成多视角图像
        multiview_images = self._generate_multiview_images(image)
        multiview_tensor = torch.stack(multiview_images, dim=0).unsqueeze(0).to(self.device)
        
        # 生成3D位置编码
        pos_enc3d = self._generate_3d_position_encoding().unsqueeze(0).to(self.device)
        
        # 创建批次数据
        batch = {
            'query_imgs': image_tensor,
            'mesh_images': multiview_tensor,
            'mesh_pos_enc3d': pos_enc3d,
            'point_cloud': point_cloud_tensor,
            'labels': torch.tensor([0]).to(self.device),  # 虚拟标签
            'bbox': torch.tensor([0, 0, 0, 0]).to(self.device),  # 虚拟边界框
        }
        
        # 前向传播
        with torch.no_grad():
            output = forward_road_anomaly_detection(
                batch, self.models, is_train=False, topk=100
            )
        
        # 处理结果
        anomaly_score = output['anomaly_score'].item()
        is_anomaly = anomaly_score > 0.5
        
        # 确定异常类型和严重程度
        if is_anomaly:
            if anomaly_score < 0.6:
                anomaly_type = 'crack'
                severity = 0.2
            elif anomaly_score < 0.7:
                anomaly_type = 'damage'
                severity = 0.4
            elif anomaly_score < 0.8:
                anomaly_type = 'pothole'
                severity = 0.6
            else:
                anomaly_type = 'obstacle'
                severity = 0.8
        else:
            anomaly_type = 'normal'
            severity = 0.0
        
        result = {
            'image_path': image_path,
            'anomaly_score': anomaly_score,
            'is_anomaly': is_anomaly,
            'anomaly_type': anomaly_type,
            'anomaly_type_chinese': self.anomaly_types.get(anomaly_type, '未知'),
            'severity': severity,
            'severity_level': self.severity_levels.get(severity, '未知'),
            'confidence': abs(anomaly_score - 0.5) * 2,  # 置信度
            'reconstructed_image': output['reconstructed_image'],
            'reconstructed_point_cloud': output['reconstructed_point_cloud'],
            'image_error': output['image_error'].item(),
            'point_cloud_error': output['point_cloud_error'].item()
        }
        
        return result
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        """
        批量预测
        
        Args:
            image_paths: 图像路径列表
            
        Returns:
            results: 预测结果列表
        """
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_single_image(image_path)
                results.append(result)
            except Exception as e:
                print(f"处理图像 {image_path} 时出错: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return results
    
    def visualize_result(self, result: Dict, save_path: Optional[str] = None):
        """
        可视化检测结果
        
        Args:
            result: 检测结果
            save_path: 保存路径（可选）
        """
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle(f'道路异常检测结果 - {result["image_path"]}', fontsize=16)
        
        # 原始图像
        original_image = cv2.cvtColor(cv2.imread(result['image_path']), cv2.COLOR_BGR2RGB)
        axes[0, 0].imshow(original_image)
        axes[0, 0].set_title('原始图像')
        axes[0, 0].axis('off')
        
        # 重构图像
        reconstructed_image = result['reconstructed_image'].squeeze().cpu().permute(1, 2, 0).numpy()
        reconstructed_image = (reconstructed_image + 1) / 2  # 反归一化
        reconstructed_image = np.clip(reconstructed_image, 0, 1)
        axes[0, 1].imshow(reconstructed_image)
        axes[0, 1].set_title('重构图像')
        axes[0, 1].axis('off')
        
        # 点云可视化（2D投影）
        point_cloud = result['reconstructed_point_cloud'].squeeze().cpu().numpy()
        axes[1, 0].scatter(point_cloud[:, 0], point_cloud[:, 1], 
                          c=point_cloud[:, 3], cmap='viridis', alpha=0.6)
        axes[1, 0].set_title('重构点云 (2D投影)')
        axes[1, 0].set_xlabel('X')
        axes[1, 0].set_ylabel('Y')
        
        # 检测结果信息
        axes[1, 1].axis('off')
        info_text = f"""
检测结果:
异常分数: {result['anomaly_score']:.4f}
是否异常: {'是' if result['is_anomaly'] else '否'}
异常类型: {result['anomaly_type_chinese']}
严重程度: {result['severity_level']}
置信度: {result['confidence']:.2%}

重构误差:
图像误差: {result['image_error']:.6f}
点云误差: {result['point_cloud_error']:.6f}
        """
        axes[1, 1].text(0.1, 0.9, info_text, transform=axes[1, 1].transAxes, 
                        fontsize=12, verticalalignment='top',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"结果已保存到: {save_path}")
        
        plt.show()
    
    def generate_report(self, results: List[Dict], save_path: str):
        """
        生成检测报告
        
        Args:
            results: 检测结果列表
            save_path: 报告保存路径
        """
        
        # 统计信息
        total_images = len(results)
        anomaly_count = sum(1 for r in results if r.get('is_anomaly', False))
        normal_count = total_images - anomaly_count
        
        # 异常类型统计
        anomaly_types = {}
        for result in results:
            if result.get('is_anomaly', False):
                anomaly_type = result.get('anomaly_type', 'unknown')
                anomaly_types[anomaly_type] = anomaly_types.get(anomaly_type, 0) + 1
        
        # 生成报告
        report = {
            'summary': {
                'total_images': total_images,
                'anomaly_count': anomaly_count,
                'normal_count': normal_count,
                'anomaly_rate': anomaly_count / total_images if total_images > 0 else 0
            },
            'anomaly_types': anomaly_types,
            'detailed_results': results
        }
        
        # 保存报告
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"检测报告已保存到: {save_path}")
        
        # 打印摘要
        print("\n=== 道路异常检测报告摘要 ===")
        print(f"总图像数: {total_images}")
        print(f"异常图像数: {anomaly_count}")
        print(f"正常图像数: {normal_count}")
        print(f"异常率: {report['summary']['anomaly_rate']:.2%}")
        
        if anomaly_types:
            print("\n异常类型分布:")
            for anomaly_type, count in anomaly_types.items():
                chinese_name = self.anomaly_types.get(anomaly_type, anomaly_type)
                print(f"  {chinese_name}: {count} 个")


def main():
    """主函数 - 演示道路异常检测"""
    
    import argparse
    
    parser = argparse.ArgumentParser(description='道路异常检测演示')
    parser.add_argument('--model_path', type=str, required=True, help='模型路径')
    parser.add_argument('--image_path', type=str, help='单张图像路径')
    parser.add_argument('--image_dir', type=str, help='图像目录路径')
    parser.add_argument('--output_dir', type=str, default='./road_anomaly_results', help='输出目录')
    parser.add_argument('--device', type=str, default='cuda', help='设备')
    parser.add_argument('--visualize', action='store_true', help='是否可视化结果')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 初始化演示系统
    demo = RoadAnomalyDemo(
        model_path=args.model_path,
        device=args.device
    )
    
    if args.image_path:
        # 单张图像检测
        print(f"检测图像: {args.image_path}")
        result = demo.predict_single_image(args.image_path)
        
        print(f"\n检测结果:")
        print(f"异常分数: {result['anomaly_score']:.4f}")
        print(f"是否异常: {'是' if result['is_anomaly'] else '否'}")
        print(f"异常类型: {result['anomaly_type_chinese']}")
        print(f"严重程度: {result['severity_level']}")
        print(f"置信度: {result['confidence']:.2%}")
        
        if args.visualize:
            save_path = os.path.join(args.output_dir, 'single_result.png')
            demo.visualize_result(result, save_path)
    
    elif args.image_dir:
        # 批量检测
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext)))
            image_paths.extend(glob.glob(os.path.join(args.image_dir, ext.upper())))
        
        if not image_paths:
            print(f"在目录 {args.image_dir} 中未找到图像文件")
            return
        
        print(f"找到 {len(image_paths)} 张图像，开始批量检测...")
        
        results = demo.predict_batch(image_paths)
        
        # 生成报告
        report_path = os.path.join(args.output_dir, 'detection_report.json')
        demo.generate_report(results, report_path)
        
        # 可视化部分结果
        if args.visualize:
            for i, result in enumerate(results[:5]):  # 只可视化前5个结果
                if 'error' not in result:
                    save_path = os.path.join(args.output_dir, f'result_{i}.png')
                    demo.visualize_result(result, save_path)
    
    else:
        print("请提供 --image_path 或 --image_dir 参数")
        return


if __name__ == "__main__":
    main()
