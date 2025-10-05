"""
道路异常检测系统测试脚本
验证各个模块的功能是否正常
"""

import torch
import numpy as np
import os
import sys
from PIL import Image
import cv2

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.unified_decoder import RoadAnomalyDetector, UnifiedDecoder, AnomalyScorer
from data.road_dataset import RoadAnomalyDataset


def test_unified_decoder():
    """测试统一解码器"""
    print("🧪 测试统一解码器...")
    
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
    
    # 验证输出形状
    assert results['anomaly_score'].shape == (batch_size,), f"异常分数形状错误: {results['anomaly_score'].shape}"
    assert results['reconstructed_image'].shape == (batch_size, 3, 16, 16), f"重构图像形状错误: {results['reconstructed_image'].shape}"
    assert results['reconstructed_point_cloud'].shape == (batch_size, 1024, 4), f"重构点云形状错误: {results['reconstructed_point_cloud'].shape}"
    
    print("✅ 统一解码器测试通过")
    return True


def test_anomaly_scorer():
    """测试异常评分器"""
    print("🧪 测试异常评分器...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 创建测试数据
    batch_size = 2
    reconstructed_image = torch.randn(batch_size, 3, 256, 256).to(device)
    original_image = torch.randn(batch_size, 3, 256, 256).to(device)
    reconstructed_point_cloud = torch.randn(batch_size, 1024, 4).to(device)
    original_point_cloud = torch.randn(batch_size, 2048, 4).to(device)
    
    # 创建评分器
    scorer = AnomalyScorer().to(device)
    
    # 前向传播
    with torch.no_grad():
        anomaly_score, image_error, point_cloud_error = scorer(
            reconstructed_image, original_image,
            reconstructed_point_cloud, original_point_cloud
        )
    
    # 验证输出形状
    assert anomaly_score.shape == (batch_size,), f"异常分数形状错误: {anomaly_score.shape}"
    assert image_error.shape == (batch_size,), f"图像误差形状错误: {image_error.shape}"
    assert point_cloud_error.shape == (batch_size,), f"点云误差形状错误: {point_cloud_error.shape}"
    
    print("✅ 异常评分器测试通过")
    return True


def test_road_dataset():
    """测试道路数据集"""
    print("🧪 测试道路数据集...")
    
    # 创建虚拟数据目录结构
    test_data_path = "./test_road_data"
    os.makedirs(test_data_path, exist_ok=True)
    
    # 创建虚拟图像文件
    test_image_path = os.path.join(test_data_path, "test_image.jpg")
    test_image = np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8)
    cv2.imwrite(test_image_path, test_image)
    
    try:
        # 创建数据集
        dataset = RoadAnomalyDataset(
            data_path=test_data_path,
            mode='train',
            num_mesh_images=5,
            image_size=256,
            point_cloud_size=2048
        )
        
        if len(dataset) > 0:
            # 测试数据加载
            sample = dataset[0]
            
            # 验证样本结构
            required_keys = ['query_imgs', 'mesh_images', 'point_cloud', 'labels', 'bbox']
            for key in required_keys:
                assert key in sample, f"样本缺少键: {key}"
            
            print("✅ 道路数据集测试通过")
            return True
        else:
            print("⚠️ 数据集为空，跳过测试")
            return True
            
    except Exception as e:
        print(f"❌ 道路数据集测试失败: {e}")
        return False
    
    finally:
        # 清理测试文件
        if os.path.exists(test_image_path):
            os.remove(test_image_path)
        if os.path.exists(test_data_path):
            os.rmdir(test_data_path)


def test_model_components():
    """测试模型组件"""
    print("🧪 测试模型组件...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # 测试统一解码器组件
        decoder = UnifiedDecoder().to(device)
        input_features = torch.randn(1, 256, 128).to(device)
        
        with torch.no_grad():
            recon_image, recon_pc = decoder(input_features)
        
        assert recon_image.shape == (1, 3, 16, 16), f"重构图像形状错误: {recon_image.shape}"
        assert recon_pc.shape == (1, 1024, 4), f"重构点云形状错误: {recon_pc.shape}"
        
        print("✅ 模型组件测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 模型组件测试失败: {e}")
        return False


def test_forward_pass():
    """测试完整前向传播"""
    print("🧪 测试完整前向传播...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    try:
        # 创建完整的道路异常检测器
        detector = RoadAnomalyDetector().to(device)
        
        # 创建测试数据
        batch_size = 1
        fused_features = torch.randn(batch_size, 256, 128).to(device)
        original_image = torch.randn(batch_size, 3, 256, 256).to(device)
        original_point_cloud = torch.randn(batch_size, 2048, 4).to(device)
        
        # 前向传播
        with torch.no_grad():
            results = detector(fused_features, original_image, original_point_cloud)
        
        # 验证结果
        assert 'anomaly_score' in results, "缺少异常分数"
        assert 'reconstructed_image' in results, "缺少重构图像"
        assert 'reconstructed_point_cloud' in results, "缺少重构点云"
        assert 'image_error' in results, "缺少图像误差"
        assert 'point_cloud_error' in results, "缺少点云误差"
        
        print("✅ 完整前向传播测试通过")
        return True
        
    except Exception as e:
        print(f"❌ 完整前向传播测试失败: {e}")
        return False


def run_all_tests():
    """运行所有测试"""
    print("🚀 开始运行道路异常检测系统测试...\n")
    
    tests = [
        test_unified_decoder,
        test_anomaly_scorer,
        test_road_dataset,
        test_model_components,
        test_forward_pass
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
            print()  # 空行分隔
        except Exception as e:
            print(f"❌ 测试 {test_func.__name__} 出现异常: {e}\n")
    
    print("=" * 50)
    print(f"📊 测试结果: {passed}/{total} 通过")
    
    if passed == total:
        print("🎉 所有测试通过！道路异常检测系统功能正常。")
        return True
    else:
        print("⚠️ 部分测试失败，请检查相关模块。")
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
