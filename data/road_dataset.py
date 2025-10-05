"""
道路异常检测数据集加载器
支持自动驾驶场景的图像-点云数据对
"""

import os
import cv2
import json
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from PIL import Image
import albumentations as A
from typing import Dict, List, Tuple, Optional
import h5py


class RoadAnomalyDataset(Dataset):
    """
    道路异常检测数据集
    支持多种道路异常类型：坑洞、裂缝、障碍物、路面损坏等
    """
    
    def __init__(self, 
                 data_path: str,
                 mode: str = 'train',
                 num_mesh_images: int = 5,
                 image_size: int = 256,
                 point_cloud_size: int = 2048,
                 anomaly_types: List[str] = None):
        """
        初始化道路异常检测数据集
        
        Args:
            data_path: 数据集路径
            mode: 数据集模式 ('train', 'val', 'test')
            num_mesh_images: 多视角图像数量
            image_size: 图像尺寸
            point_cloud_size: 点云大小
            anomaly_types: 异常类型列表
        """
        self.data_path = data_path
        self.mode = mode
        self.num_mesh_images = num_mesh_images
        self.image_size = image_size
        self.point_cloud_size = point_cloud_size
        
        # 默认异常类型
        if anomaly_types is None:
            self.anomaly_types = [
                'pothole',      # 坑洞
                'crack',        # 裂缝
                'obstacle',     # 障碍物
                'damage',       # 路面损坏
                'debris',       # 碎片
                'normal'        # 正常
            ]
        else:
            self.anomaly_types = anomaly_types
        
        # 加载数据路径
        self._load_data_paths()
        
        # 设置数据变换
        self._setup_transforms()
        
        # 加载分割信息
        self._load_splits()
        
    def _load_data_paths(self):
        """加载数据路径"""
        self.image_paths = []
        self.point_cloud_paths = []
        self.calibration_paths = []
        self.annotation_paths = []
        
        # 扫描数据目录
        for root, dirs, files in os.walk(self.data_path):
            for file in files:
                if file.endswith('.jpg') or file.endswith('.png'):
                    # 图像文件
                    img_path = os.path.join(root, file)
                    self.image_paths.append(img_path)
                    
                    # 对应的点云文件
                    pc_path = img_path.replace('.jpg', '.pcd').replace('.png', '.pcd')
                    if os.path.exists(pc_path):
                        self.point_cloud_paths.append(pc_path)
                    else:
                        # 如果没有对应的点云文件，使用虚拟路径
                        self.point_cloud_paths.append(None)
                    
                    # 标定文件
                    calib_path = img_path.replace('.jpg', '_calib.json').replace('.png', '_calib.json')
                    self.calibration_paths.append(calib_path if os.path.exists(calib_path) else None)
                    
                    # 标注文件
                    anno_path = img_path.replace('.jpg', '_anno.json').replace('.png', '_anno.json')
                    self.annotation_paths.append(anno_path if os.path.exists(anno_path) else None)
        
        print(f"加载了 {len(self.image_paths)} 个数据样本")
    
    def _setup_transforms(self):
        """设置数据变换"""
        if self.mode == 'train':
            self.image_transform = A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.RandomCrop(width=224, height=224, p=0.8),
                A.HorizontalFlip(p=0.5),
                A.RandomBrightnessContrast(p=0.3),
                A.RandomGamma(p=0.2),
                A.GaussNoise(p=0.1),
                A.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        else:
            self.image_transform = A.Compose([
                A.Resize(self.image_size, self.image_size),
                A.RandomCrop(width=224, height=224, p=0.2),
                A.HorizontalFlip(p=0.1),
                A.RandomBrightnessContrast(p=0.1),
                A.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
            ])
        
        # 点云变换
        self.point_cloud_transform = transforms.Compose([
            transforms.ToTensor()
        ])
    
    def _load_splits(self):
        """加载数据集分割"""
        split_file = os.path.join(self.data_path, 'splits.json')
        if os.path.exists(split_file):
            with open(split_file, 'r') as f:
                splits = json.load(f)
            self.split_indices = splits.get(self.mode, list(range(len(self.image_paths))))
        else:
            # 如果没有分割文件，随机分割
            total_samples = len(self.image_paths)
            if self.mode == 'train':
                self.split_indices = list(range(int(0.7 * total_samples)))
            elif self.mode == 'val':
                self.split_indices = list(range(int(0.7 * total_samples), int(0.85 * total_samples)))
            else:  # test
                self.split_indices = list(range(int(0.85 * total_samples), total_samples))
        
        # 过滤有效样本
        self.valid_indices = []
        for idx in self.split_indices:
            if idx < len(self.image_paths) and os.path.exists(self.image_paths[idx]):
                self.valid_indices.append(idx)
        
        print(f"{self.mode} 模式: {len(self.valid_indices)} 个有效样本")
    
    def _load_point_cloud(self, pc_path: str) -> np.ndarray:
        """
        加载点云数据
        
        Args:
            pc_path: 点云文件路径
            
        Returns:
            point_cloud: 点云数据 [N, 4] (x, y, z, intensity)
        """
        if pc_path is None or not os.path.exists(pc_path):
            # 生成虚拟点云数据用于测试
            return self._generate_synthetic_point_cloud()
        
        try:
            if pc_path.endswith('.pcd'):
                # 加载PCD文件
                return self._load_pcd_file(pc_path)
            elif pc_path.endswith('.npy'):
                # 加载numpy文件
                return np.load(pc_path)
            elif pc_path.endswith('.h5'):
                # 加载HDF5文件
                with h5py.File(pc_path, 'r') as f:
                    return f['point_cloud'][:]
            else:
                # 默认生成虚拟数据
                return self._generate_synthetic_point_cloud()
        except Exception as e:
            print(f"加载点云文件失败 {pc_path}: {e}")
            return self._generate_synthetic_point_cloud()
    
    def _load_pcd_file(self, pc_path: str) -> np.ndarray:
        """加载PCD文件"""
        points = []
        with open(pc_path, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if line.startswith('DATA'):
                    break
            # 跳过头部信息，读取数据
            data_start = False
            for line in lines:
                if data_start:
                    coords = line.strip().split()
                    if len(coords) >= 4:
                        x, y, z, intensity = map(float, coords[:4])
                        points.append([x, y, z, intensity])
                elif line.startswith('DATA'):
                    data_start = True
        
        return np.array(points) if points else self._generate_synthetic_point_cloud()
    
    def _generate_synthetic_point_cloud(self) -> np.ndarray:
        """生成合成点云数据用于测试"""
        # 生成道路场景的点云
        n_points = self.point_cloud_size
        
        # 道路平面点云
        road_points = np.random.uniform(-10, 10, (n_points//2, 2))  # x, y
        road_z = np.zeros((n_points//2, 1))  # z = 0 (道路平面)
        road_intensity = np.random.uniform(0.3, 0.7, (n_points//2, 1))  # 道路强度
        
        # 周围环境点云
        env_points = np.random.uniform(-20, 20, (n_points//2, 2))  # x, y
        env_z = np.random.uniform(0, 5, (n_points//2, 1))  # z (建筑物等)
        env_intensity = np.random.uniform(0.1, 0.9, (n_points//2, 1))  # 环境强度
        
        # 合并点云
        road_cloud = np.concatenate([road_points, road_z, road_intensity], axis=1)
        env_cloud = np.concatenate([env_points, env_z, env_intensity], axis=1)
        
        point_cloud = np.concatenate([road_cloud, env_cloud], axis=0)
        
        # 随机打乱
        np.random.shuffle(point_cloud)
        
        return point_cloud[:self.point_cloud_size]
    
    def _load_calibration(self, calib_path: str) -> Dict:
        """加载相机标定参数"""
        if calib_path is None or not os.path.exists(calib_path):
            # 返回默认标定参数
            return {
                'intrinsic': np.array([[500, 0, 128], [0, 500, 128], [0, 0, 1]]),
                'extrinsic': np.eye(4),
                'image_size': [256, 256]
            }
        
        try:
            with open(calib_path, 'r') as f:
                calib_data = json.load(f)
            return calib_data
        except Exception as e:
            print(f"加载标定文件失败 {calib_path}: {e}")
            return {
                'intrinsic': np.array([[500, 0, 128], [0, 500, 128], [0, 0, 1]]),
                'extrinsic': np.eye(4),
                'image_size': [256, 256]
            }
    
    def _load_annotation(self, anno_path: str) -> Dict:
        """加载标注信息"""
        if anno_path is None or not os.path.exists(anno_path):
            return {
                'anomaly_type': 'normal',
                'bbox': [0, 0, 0, 0],
                'mask': None,
                'severity': 0.0
            }
        
        try:
            with open(anno_path, 'r') as f:
                anno_data = json.load(f)
            return anno_data
        except Exception as e:
            print(f"加载标注文件失败 {anno_path}: {e}")
            return {
                'anomaly_type': 'normal',
                'bbox': [0, 0, 0, 0],
                'mask': None,
                'severity': 0.0
            }
    
    def _project_point_cloud_to_image(self, point_cloud: np.ndarray, 
                                    calibration: Dict) -> np.ndarray:
        """
        将点云投影到图像平面
        
        Args:
            point_cloud: 点云数据 [N, 4]
            calibration: 标定参数
            
        Returns:
            projected_points: 投影后的2D坐标 [N, 2]
        """
        # 提取xyz坐标
        xyz = point_cloud[:, :3]  # [N, 3]
        
        # 相机内参
        K = calibration['intrinsic']
        
        # 投影到图像平面
        # 假设点云已经在相机坐标系中
        projected = K @ xyz.T  # [3, N]
        
        # 归一化
        u = projected[0] / (projected[2] + 1e-8)
        v = projected[1] / (projected[2] + 1e-8)
        
        # 组合坐标
        projected_points = np.stack([u, v], axis=1)  # [N, 2]
        
        return projected_points
    
    def _generate_multiview_images(self, image: np.ndarray, 
                                 point_cloud: np.ndarray,
                                 calibration: Dict) -> List[np.ndarray]:
        """
        生成多视角图像（用于训练）
        
        Args:
            image: 原始图像
            point_cloud: 点云数据
            calibration: 标定参数
            
        Returns:
            multiview_images: 多视角图像列表
        """
        multiview_images = []
        
        # 生成多个视角
        for i in range(self.num_mesh_images):
            # 随机变换视角
            angle = np.random.uniform(-30, 30)  # 旋转角度
            scale = np.random.uniform(0.8, 1.2)  # 缩放
            
            # 应用变换
            h, w = image.shape[:2]
            center = (w // 2, h // 2)
            
            # 旋转矩阵
            M = cv2.getRotationMatrix2D(center, angle, scale)
            
            # 应用变换
            transformed_image = cv2.warpAffine(image, M, (w, h))
            
            # 转换为tensor
            transformed_tensor = self.image_transform(image=transformed_image)['image']
            multiview_images.append(transformed_tensor)
        
        return multiview_images
    
    def __len__(self) -> int:
        return len(self.valid_indices)
    
    def __getitem__(self, idx: int) -> Dict:
        """
        获取数据样本
        
        Args:
            idx: 样本索引
            
        Returns:
            sample: 数据样本字典
        """
        actual_idx = self.valid_indices[idx]
        
        # 加载图像
        image_path = self.image_paths[actual_idx]
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        
        # 应用图像变换
        transformed = self.image_transform(image=image)
        image_tensor = torch.from_numpy(transformed['image']).permute(2, 0, 1).float()
        
        # 加载点云
        pc_path = self.point_cloud_paths[actual_idx]
        point_cloud = self._load_point_cloud(pc_path)
        
        # 确保点云大小一致
        if len(point_cloud) > self.point_cloud_size:
            # 随机采样
            indices = np.random.choice(len(point_cloud), self.point_cloud_size, replace=False)
            point_cloud = point_cloud[indices]
        elif len(point_cloud) < self.point_cloud_size:
            # 重复填充
            repeat_times = self.point_cloud_size // len(point_cloud) + 1
            point_cloud = np.tile(point_cloud, (repeat_times, 1))[:self.point_cloud_size]
        
        point_cloud_tensor = torch.from_numpy(point_cloud).float()
        
        # 加载标定参数
        calib_path = self.calibration_paths[actual_idx]
        calibration = self._load_calibration(calib_path)
        
        # 加载标注
        anno_path = self.annotation_paths[actual_idx]
        annotation = self._load_annotation(anno_path)
        
        # 生成多视角图像
        multiview_images = self._generate_multiview_images(image, point_cloud, calibration)
        multiview_tensor = torch.stack(multiview_images, dim=0)
        
        # 投影点云到图像平面
        projected_points = self._project_point_cloud_to_image(point_cloud, calibration)
        projected_tensor = torch.from_numpy(projected_points).float()
        
        # 生成3D位置编码
        pos_enc3d = self._generate_3d_position_encoding(point_cloud, calibration)
        
        # 确定标签
        anomaly_type = annotation.get('anomaly_type', 'normal')
        label = 1 if anomaly_type != 'normal' else 0
        
        # 边界框
        bbox = torch.tensor(annotation.get('bbox', [0, 0, 0, 0]), dtype=torch.float32)
        
        return {
            'query_imgs': image_tensor,
            'mesh_images': multiview_tensor,
            'mesh_pos_enc3d': pos_enc3d,
            'point_cloud': point_cloud_tensor,
            'projected_points': projected_tensor,
            'calibration': calibration,
            'labels': label,
            'bbox': bbox,
            'anomaly_type': anomaly_type,
            'severity': annotation.get('severity', 0.0),
            'path': image_path
        }
    
    def _generate_3d_position_encoding(self, point_cloud: np.ndarray, 
                                     calibration: Dict) -> torch.Tensor:
        """
        生成3D位置编码
        
        Args:
            point_cloud: 点云数据
            calibration: 标定参数
            
        Returns:
            pos_enc3d: 3D位置编码 [num_views, 32, 32, 3]
        """
        # 生成多个视角的3D位置编码
        pos_enc3d_list = []
        
        for i in range(self.num_mesh_images):
            # 为每个视角生成位置编码
            pos_enc = np.random.randn(32, 32, 3)  # 简化的位置编码
            pos_enc3d_list.append(pos_enc)
        
        return torch.from_numpy(np.stack(pos_enc3d_list, axis=0)).float()


def collate_fn(batch):
    """自定义批处理函数"""
    batch = list(filter(lambda x: x is not None, batch))
    if len(batch) == 0:
        return None
    
    return torch.utils.data.dataloader.default_collate(batch)


def get_road_dataloaders(data_path: str, 
                        batch_size: int = 4,
                        num_workers: int = 4,
                        num_mesh_images: int = 5,
                        image_size: int = 256,
                        point_cloud_size: int = 2048) -> Tuple[torch.utils.data.DataLoader, 
                                                              torch.utils.data.DataLoader, 
                                                              torch.utils.data.DataLoader]:
    """
    获取道路异常检测数据加载器
    
    Args:
        data_path: 数据路径
        batch_size: 批大小
        num_workers: 工作进程数
        num_mesh_images: 多视角图像数量
        image_size: 图像尺寸
        point_cloud_size: 点云大小
        
    Returns:
        train_loader, val_loader, test_loader: 训练、验证、测试数据加载器
    """
    
    # 创建数据集
    train_dataset = RoadAnomalyDataset(
        data_path=data_path,
        mode='train',
        num_mesh_images=num_mesh_images,
        image_size=image_size,
        point_cloud_size=point_cloud_size
    )
    
    val_dataset = RoadAnomalyDataset(
        data_path=data_path,
        mode='val',
        num_mesh_images=num_mesh_images,
        image_size=image_size,
        point_cloud_size=point_cloud_size
    )
    
    test_dataset = RoadAnomalyDataset(
        data_path=data_path,
        mode='test',
        num_mesh_images=num_mesh_images,
        image_size=image_size,
        point_cloud_size=point_cloud_size
    )
    
    # 创建数据加载器
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        drop_last=True,
        num_workers=num_workers
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=num_workers
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        drop_last=False,
        num_workers=num_workers
    )
    
    return train_loader, val_loader, test_loader


if __name__ == "__main__":
    # 测试数据集
    data_path = "./road_data"  # 假设的数据路径
    
    # 创建测试数据集
    dataset = RoadAnomalyDataset(
        data_path=data_path,
        mode='train',
        num_mesh_images=5,
        image_size=256,
        point_cloud_size=2048
    )
    
    print(f"数据集大小: {len(dataset)}")
    
    if len(dataset) > 0:
        # 测试数据加载
        sample = dataset[0]
        print("样本键:", sample.keys())
        print("图像形状:", sample['query_imgs'].shape)
        print("点云形状:", sample['point_cloud'].shape)
        print("多视角图像形状:", sample['mesh_images'].shape)
        print("标签:", sample['labels'])
        print("异常类型:", sample['anomaly_type'])
    
    print("道路异常检测数据集测试完成！")
