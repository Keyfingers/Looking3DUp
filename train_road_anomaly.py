"""
道路异常检测训练脚本
基于Looking3D架构改造的自动驾驶道路异常检测系统
"""

import os
import warnings
import time
import cv2
import torch
import wandb
import sys
import copy
import math
import torch.distributed as dist
from torch import nn, optim
from tqdm import tqdm
import numpy as np
from data.road_dataset import get_road_dataloaders
import torchvision
from sklearn.metrics import confusion_matrix, roc_curve, roc_auc_score, auc, precision_score, recall_score, f1_score
from bounding_box import bounding_box as bb
from models.VLFA.moco_func_utils import (
    moment_update,
    NCESoftmaxLoss,
    batch_shuffle_ddp,
    batch_unshuffle_ddp,
)
from models.VLFA.vlfa_block import VLFA_Contrast, VLFA_NetworkCNN, VLFA_Projector 
from models.unified_decoder import RoadAnomalyDetector
from models.xformer import SpatialTransformer
from utils.box_utils import bbox_iou, xywh2xyxy, xyxy2xywh, generalized_box_iou
from utils.visualize import obtain_vis_maps
from einops import rearrange, reduce, repeat 
import torch.nn.functional as F

warnings.filterwarnings("ignore")
os.environ["WANDB_MODE"] = "offline"


def cycle(iterable):
    """循环迭代器"""
    while True:
        for x in iterable:
            yield x


def normalize_2nd_moment(x, dim=1, eps=1e-8):
    """归一化第二矩"""
    return x * (x.square().mean(dim=dim, keepdim=True) + eps).rsqrt()


def init_distributed():
    """初始化分布式训练"""
    dist_url = "env://"
    rank = int(os.environ["RANK"])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(
        backend="gloo",
        init_method=dist_url,
        world_size=world_size,
        rank=rank)
    dist.barrier()
    setup_for_distributed(rank == 0)


def setup_for_distributed(is_master):
    """设置分布式训练"""
    import builtins as __builtin__
    builtin_print = __builtin__.print

    def print(*args, **kwargs):
        force = kwargs.pop('force', False)
        if is_master or force:
            builtin_print(*args, **kwargs)

    __builtin__.print = print


def is_main_process():
    """检查是否为主进程"""
    try:
        if dist.get_rank() == 0:
            return True
        else:
            return False
    except:
        return True


def build_road_anomaly_network(batch_size, device, distributed, resume_ckpt, local_rank):
    """
    构建道路异常检测网络
    
    Args:
        batch_size: 批大小
        device: 设备
        distributed: 是否分布式训练
        resume_ckpt: 检查点路径
        local_rank: 本地排名
        
    Returns:
        network_components: 网络组件列表
    """
    
    assert batch_size > 1, "Batchsize needs to be greater than 1 to load the VLFA module."
    
    # 编码器
    encoder = VLFA_NetworkCNN(128)
    projector = VLFA_Projector(128, 128*8, 256)
    encoder_ema = VLFA_NetworkCNN(128)
    projector_ema = VLFA_Projector(128, 128*8, 256)

    # 道路异常检测器（统一解码器）
    road_anomaly_detector = RoadAnomalyDetector(
        input_dim=128,
        image_channels=3,
        point_cloud_dim=4,
        hidden_dim=256,
        image_weight=0.6,
        point_cloud_weight=0.4
    )

    # 对比学习模块
    local_contrast = VLFA_Contrast(
        256, 
        T=0.1, 
        negative_source=["2nd_view", "other_obj"],
        n_pos_pts=32, 
        n_obj=batch_size
    )

    # 初始化EMA
    moment_update(encoder, encoder_ema, 0)
    moment_update(projector, projector_ema, 0)

    # 冻结EMA参数
    for name, p in encoder_ema.named_parameters():
        p.requires_grad = False
    for name, p in projector_ema.named_parameters():
        p.requires_grad = False
        
    # 移动到设备
    encoder = encoder.to(device)
    encoder_ema = encoder_ema.to(device)
    projector = projector.to(device)
    projector_ema = projector_ema.to(device)
    road_anomaly_detector = road_anomaly_detector.to(device)

    # 分布式训练
    if distributed:
        encoder = nn.parallel.DistributedDataParallel(
            encoder,
            device_ids=[local_rank],
            find_unused_parameters=True
        )
        projector = nn.parallel.DistributedDataParallel(
            projector,
            device_ids=[local_rank],
            find_unused_parameters=True
        )
        road_anomaly_detector = nn.parallel.DistributedDataParallel(
            road_anomaly_detector,
            device_ids=[local_rank],
            find_unused_parameters=True
        )

    # 加载检查点
    if resume_ckpt is not None:
        ckpt = torch.load(resume_ckpt, map_location=lambda storage, loc: storage)

        if distributed:
            encoder.module.load_state_dict(ckpt["encoder"], strict=False)
            projector.module.load_state_dict(ckpt["projector"], strict=False)
            road_anomaly_detector.module.load_state_dict(ckpt["road_anomaly_detector"], strict=False)
        else:
            encoder.load_state_dict(ckpt["encoder"])
            projector.load_state_dict(ckpt["projector"])
            road_anomaly_detector.load_state_dict(ckpt["road_anomaly_detector"])

        projector_ema.load_state_dict(ckpt["projector_ema"])
        encoder_ema.load_state_dict(ckpt["encoder_ema"])

        if is_main_process():
            print('模型加载成功')

    return [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast]


def calculate_road_anomaly_metrics(output, labels):
    """
    计算道路异常检测指标
    
    Args:
        output: 模型输出
        labels: 真实标签
        
    Returns:
        metrics: 评估指标字典
    """
    pred_labels = (output['anomaly_score'] > 0.5).float()
    
    # 基本指标
    accuracy = ((pred_labels == labels).float()).mean().item()
    
    # 混淆矩阵
    conf_matrix = confusion_matrix(labels.cpu().numpy(), pred_labels.cpu().numpy())
    
    # ROC AUC
    fpr, tpr, thresholds = roc_curve(labels.cpu(), output['anomaly_score'].cpu())
    roc_auc = auc(fpr, tpr)
    
    # 精确率、召回率、F1分数
    precision = precision_score(labels.cpu(), pred_labels.cpu())
    recall = recall_score(labels.cpu(), pred_labels.cpu())
    f1 = f1_score(labels.cpu(), pred_labels.cpu())
    
    # 正常和异常样本的准确率
    if conf_matrix.shape == (2, 2):
        normal_accuracy = conf_matrix[0][0] / conf_matrix.sum(1)[0] if conf_matrix.sum(1)[0] > 0 else 0
        anomaly_accuracy = conf_matrix[1][1] / conf_matrix.sum(1)[1] if conf_matrix.sum(1)[1] > 0 else 0
    else:
        normal_accuracy = 0
        anomaly_accuracy = 0
    
    return {
        'accuracy': accuracy,
        'normal_accuracy': normal_accuracy,
        'anomaly_accuracy': anomaly_accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'roc_auc': roc_auc
    }


def calculate_road_anomaly_loss(output, labels, bbox=None):
    """
    计算道路异常检测损失
    
    Args:
        output: 模型输出
        labels: 真实标签
        bbox: 边界框（可选）
        
    Returns:
        loss_dict: 损失字典
    """
    # 异常检测损失（二元交叉熵）
    anomaly_loss = F.binary_cross_entropy_with_logits(
        output['anomaly_score'], 
        labels.float().unsqueeze(-1)
    )
    
    # 重构损失
    image_recon_loss = F.mse_loss(
        output['reconstructed_image'], 
        output.get('original_image', torch.zeros_like(output['reconstructed_image']))
    )
    
    point_cloud_recon_loss = F.mse_loss(
        output['reconstructed_point_cloud'], 
        output.get('original_point_cloud', torch.zeros_like(output['reconstructed_point_cloud']))
    )
    
    # 总损失
    total_loss = anomaly_loss + 0.1 * image_recon_loss + 0.1 * point_cloud_recon_loss
    
    return {
        'anomaly_loss': anomaly_loss,
        'image_recon_loss': image_recon_loss,
        'point_cloud_recon_loss': point_cloud_recon_loss,
        'total_loss': total_loss
    }


def forward_road_anomaly_detection(batch, models, optimizer=None, is_train=True, topk=100):
    """
    道路异常检测前向传播
    
    Args:
        batch: 批次数据
        models: 模型列表
        optimizer: 优化器
        is_train: 是否训练模式
        topk: top-k值
        
    Returns:
        训练模式: (updated_models, optimizer, loss_dict, output_dict)
        推理模式: output_dict
    """
    
    output = {}
    
    # 提取数据
    query_imgs = batch['query_imgs'].cuda()
    mesh_images = batch['mesh_images'].cuda()
    point_cloud = batch['point_cloud'].cuda()
    labels = batch['labels'].cuda()
    bbox = batch['bbox'].cuda()
    pos_enc3d = batch['mesh_pos_enc3d'].cuda()
    
    [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast] = models
    
    # 合并批次数据
    mesh_batched = rearrange(mesh_images, 'b n c h w -> (b n) c h w')
    B1, B2 = mesh_batched.shape[0], query_imgs.shape[0]
    merged_batch = torch.cat([mesh_batched, query_imgs], 0)
    
    # 编码器前向传播
    enc_output = encoder(merged_batch)
    merged_feats = enc_output['local_feat_pre_proj']
    
    # 分离特征
    mesh_feat, query_feat = merged_feats[:B1], merged_feats[B1:]
    mesh_feat = rearrange(mesh_feat, '(b n) c h w -> b (n h w) c', b=mesh_images.shape[0])
    query_feat = rearrange(query_feat, 'b c h w -> b (h w) c', b=mesh_images.shape[0])
    
    # 特征融合（简化版本）
    fused_features = torch.cat([query_feat, mesh_feat], dim=1)  # 简单拼接
    
    # 道路异常检测
    anomaly_results = road_anomaly_detector(
        fused_features, 
        query_imgs, 
        point_cloud
    )
    
    # 更新输出
    output.update(anomaly_results)
    output['pred_label'] = (anomaly_results['anomaly_score'] > 0.5).float()
    output['gt_label'] = labels
    
    # 计算指标
    metrics = calculate_road_anomaly_metrics(output, labels)
    output.update(metrics)
    
    # 计算损失
    loss_dict = calculate_road_anomaly_loss(output, labels, bbox)
    
    if is_train:
        optimizer.zero_grad()
        loss_dict['total_loss'].backward()
        optimizer.step()
        
        # 更新EMA
        moment_update(encoder, encoder_ema, 0.999)
        moment_update(projector, projector_ema, 0.999)
        
        updated_models = [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast]
        return updated_models, optimizer, loss_dict, output
    else:
        return output


def test_road_anomaly_detection(args, test_dataset, models):
    """
    测试道路异常检测模型
    
    Args:
        args: 参数
        test_dataset: 测试数据集
        models: 模型列表
        
    Returns:
        result: 测试结果字典
    """
    
    all_labels = []
    all_preds = []
    all_scores = []
    all_metrics = []
    
    for batch in tqdm(test_dataset, desc="测试中"):
        with torch.no_grad():
            output_dict = forward_road_anomaly_detection(
                batch, models, is_train=False, topk=args.topk
            )
        
        all_labels.append(output_dict['gt_label'])
        all_preds.append(output_dict['pred_label'])
        all_scores.append(output_dict['anomaly_score'])
        all_metrics.append({
            'accuracy': output_dict['accuracy'],
            'precision': output_dict['precision'],
            'recall': output_dict['recall'],
            'f1': output_dict['f1'],
            'roc_auc': output_dict['roc_auc']
        })
    
    # 合并所有结果
    all_labels_cat = torch.cat(all_labels, 0)
    all_preds_cat = torch.cat(all_preds, 0)
    all_scores_cat = torch.cat(all_scores, 0)
    
    # 计算总体指标
    overall_accuracy = ((all_preds_cat == all_labels_cat).float()).mean().item()
    
    # 计算平均指标
    avg_metrics = {}
    for key in all_metrics[0].keys():
        avg_metrics[key] = np.mean([m[key] for m in all_metrics])
    
    result = {
        'overall_accuracy': overall_accuracy,
        **avg_metrics
    }
    
    return result


def train_road_anomaly_detection(train_dataset, test_dataset, models, optimizer, 
                                lr_scheduler, device, wandb, args):
    """
    道路异常检测训练主循环
    
    Args:
        train_dataset: 训练数据集
        test_dataset: 测试数据集
        models: 模型列表
        optimizer: 优化器
        lr_scheduler: 学习率调度器
        device: 设备
        wandb: wandb对象
        args: 参数
    """
    
    i = 0
    acc_list = []
    loss_list = []
    
    test_loader = iter(test_dataset)
    
    for epoch in range(args.epochs):
        if is_main_process():
            print(f'#Epoch - {epoch}')
        
        start_time = time.time()
        
        for batch in train_dataset:
            i += 1
            
            if len(batch['query_imgs']) != train_dataset.batch_size:
                continue
            
            # 前向传播
            models, optimizer, loss_dict, output = forward_road_anomaly_detection(
                batch, models, optimizer, is_train=True, topk=args.topk
            )
            
            # 记录指标
            acc_list.append(output['accuracy'])
            loss_list.append(loss_dict['total_loss'].item())
            
            # 日志记录
            if i % args.save_wandb_logs_every_iters == 0 and is_main_process():
                try:
                    batch_test = next(test_loader)
                except:
                    test_loader = iter(test_dataset)
                    batch_test = next(test_loader)
                
                # 计算平均指标
                avg_acc = sum(acc_list) / len(acc_list)
                avg_loss = sum(loss_list) / len(loss_list)
                
                log_score = {
                    'train_acc': avg_acc,
                    'train_loss': avg_loss,
                    'epoch': epoch,
                    'steps': i,
                    **loss_dict
                }
                
                print(f'[Epoch:{epoch}] [Step:{i}] 训练指标:')
                print(f'准确率: {avg_acc:.4f}, 损失: {avg_loss:.4f}')
                
                wandb.log(log_score)
                
                acc_list = []
                loss_list = []
        
        # 保存检查点
        if (epoch + 1) % args.save_checkpoints_every_epoch == 0 and is_main_process():
            [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast] = models
            
            if args.distributed:
                encoder_module = encoder.module
                projector_module = projector.module
                road_anomaly_detector_module = road_anomaly_detector.module
            else:
                encoder_module = encoder
                projector_module = projector
                road_anomaly_detector_module = road_anomaly_detector
            
            torch.save(
                {
                    "encoder": encoder_module.state_dict(),
                    "encoder_ema": encoder_ema.state_dict(),
                    "projector": projector_module.state_dict(),
                    "projector_ema": projector_ema.state_dict(),
                    "road_anomaly_detector": road_anomaly_detector_module.state_dict(),
                },
                args.ckpt_path + f"/road_anomaly_model_{str(epoch).zfill(6)}.pt"
            )
        
        if is_main_process():
            print(f'Epoch Time {int(time.time() - start_time)} secs')
        
        lr_scheduler.step()


def main(args):
    """主函数"""
    
    if is_main_process():
        wandb.init(
            project="RoadAnomalyDetection", 
            dir='./' + args.exp_path, 
            name=args.exp_name,  
            settings=wandb.Settings(code_dir=".")
        )
    
    if args.distributed:
        local_rank = int(os.environ['LOCAL_RANK'])
    
    # 获取数据加载器
    train_dataset, val_dataset, test_dataset = get_road_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        num_mesh_images=args.num_mesh_images,
        image_size=args.image_size,
        point_cloud_size=args.point_cloud_size
    )
    
    # 构建网络
    [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast] = build_road_anomaly_network(
        args.batch_size, args.device, args.distributed, args.resume_ckpt, args.local_rank
    )
    
    # 设置优化器
    effective_lr = args.lr
    params = [
        {"params": encoder.parameters(), "lr": effective_lr},
        {"params": projector.parameters(), "lr": effective_lr},
        {"params": road_anomaly_detector.parameters(), "lr": effective_lr}
    ]
    
    optimizer = torch.optim.Adam(params, betas=(0.0, 0.999), weight_decay=0, eps=1e-8)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, args.lr_drop)
    
    models = [encoder, encoder_ema, projector, projector_ema, road_anomaly_detector, local_contrast]
    
    # 训练
    train_road_anomaly_detection(
        train_dataset, test_dataset, models, optimizer, lr_scheduler, args.device, wandb, args
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='道路异常检测训练')
    parser.add_argument('--exp_name', type=str, default='RoadAnomaly-final')
    parser.add_argument('--data_path', type=str, default='./road_data/')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--topk', type=int, default=100)
    parser.add_argument('--lr', type=float, default=2e-5)
    parser.add_argument('--lr_drop', type=float, default=20)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_wandb_logs_every_iters', type=int, default=100)
    parser.add_argument('--save_checkpoints_every_epoch', type=int, default=1)
    parser.add_argument('--distributed', type=bool, default=True)
    parser.add_argument('--n_machine', type=int, default=1)
    parser.add_argument('--local-rank', type=int, default=0)
    parser.add_argument('--resume_ckpt', type=str, default=None)
    parser.add_argument('--num_mesh_images', type=int, default=5)
    parser.add_argument('--image_size', type=int, default=256)
    parser.add_argument('--point_cloud_size', type=int, default=2048)
    
    args = parser.parse_args()
    torch.backends.cuda.enable_mem_efficient_sdp(True)
    
    print('实验: ' + args.exp_name)
    
    if args.distributed:
        init_distributed()
    
    args.exp_path = f'experiments/{args.exp_name}'
    args.ckpt_path = f'experiments/{args.exp_name}/checkpoints'
    
    if is_main_process():
        os.makedirs(args.ckpt_path, exist_ok=True)
        with open(f'experiments/{args.exp_name}/command', 'w') as f:
            f.write(" ".join(sys.argv[:]))
    
    main(args)
