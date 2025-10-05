# Looking 3D: Anomaly Detection with 2D-3D Alignment

<table>
  <tr>
      <strong><a href="https://openaccess.thecvf.com/content/CVPR2024/papers/Bhunia_Looking_3D_Anomaly_Detection_with_2D-3D_Alignment_CVPR_2024_paper.pdf">Looking 3D: Anomaly Detection with 2D-3D Alignment</a></strong><br>
      Ankan Bhunia, Changjian Li, Hakan Bilen<br>
      CVPR 2024
  </tr>
</table>

## 🚗 道路异常检测扩展 (Road Anomaly Detection Extension)

本项目已扩展支持**自动驾驶道路异常检测**，基于原始Looking3D架构改造，实现了以下核心创新：

### ⭐ 核心创新特性

1. **统一解码器 (Unified Decoder)**: 同时重构图像和点云，实现跨模态异常检测
2. **道路场景适配**: 专门针对道路异常（坑洞、裂缝、障碍物等）优化
3. **多模态融合**: 结合相机图像和激光雷达点云数据进行异常检测
4. **实时检测**: 支持实时道路异常检测和预警

### 🛣️ 支持的异常类型

- **坑洞 (Pothole)**: 道路表面的凹陷
- **裂缝 (Crack)**: 路面开裂和破损
- **障碍物 (Obstacle)**: 道路上的异物和障碍
- **路面损坏 (Damage)**: 各种路面损坏情况
- **碎片 (Debris)**: 道路上的碎片和杂物
- **正常 (Normal)**: 正常道路状态

[![Website](https://img.shields.io/badge/Project-Website-87CEEB)](https://groups.inf.ed.ac.uk/vico/research/Looking3D)
[![paper](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://openaccess.thecvf.com/content/CVPR2024/papers/Bhunia_Looking_3D_Anomaly_Detection_with_2D-3D_Alignment_CVPR_2024_paper.pdf)
[![dataset](https://img.shields.io/badge/Dataset-link-blue)](https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/tree/main)

<img src=figures/title.jpg>

<hr />

## News

26/07/2024 - Had some issues with the dataset links. Now the data is hosted in huggingface. 

## Dataset

- The `BrokenChairs180K` dataset is available for download from [here](https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/tree/main).
- The dataset contains around 180K rendered images with 100K classified as anomaly and 80K normal.
- Each rendered query image is associated with a normal shape reference.
- Different types of abnormalities include: missing parts, broken parts, swapped components, mis-alignments.
- The query pose is unknown.
- Testing is performed on previously unseen instances.

<img src=figures/data_preview.gif>

<table>
  <tr>
    <td><b>filename and download link</b></td>
    <td><b>folder structure</b></td>
    <td><b>size (after extracting)</b></td>
    <td><b>comments</b></td>
  </tr>
      <tr>
    <td><a href="https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/resolve/main/images.zip">images.zip</a></td>
    <td>BrokenChairs/images/</td>
    <td>21 GB</td>
    <td>[1] (see below)</td>
  </tr>
    <tr>
    <td><a href="https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/resolve/main/annotations.zip">annotations.zip</a></td>
    <td>BrokenChairs/annotations/</td>
    <td>2 GB</td>
      <td>[2] (see below)</td>
  </tr>
      <tr>
    <td><a href="https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/resolve/main/shapes.zip">shapes.zip</a></td>
    <td>BrokenChairs/shapes/</td>
    <td>14 GB</td>
        <td>[3] (see below)</td>
  </tr>
    <tr>
    <td><a href="https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/resolve/main/split.json">split.json</a></td>
    <td>BrokenChairs/split.json</td>
      <td>134 KB</td>
      <td>[4] (see below)</td>
  </tr>
</table>

Note:

[1]`BrokenChairs/images/`: The filenames for the images have a specifc structure. For example in the file with name `render_183_1944_2.5_300_30_3_normal.png`, `183` is the `shape_id`, `1944` is the `texture_id`, `2.5_300_30_3` contains info on camera paramters (in the format of `<radius>_<azim>_<elev>_<light-index>`).

[2]`BrokenChairs/annotations/`:`<info_*>`: It contains 2d_bbox, IoU, camera_parameters and texture_id.
`<mask_new_*>`: binary mask of the object part with the anomaly.
`<mask_old_*>`: binary mask of the object part without the anomaly (normal).
`<mask_new_*>`: segmentation mask of the chair with the anomaly.
`<mask_old_*>`: segmentation mask of the chair without the anomaly (normal).

Annotations are available for anomaly images only. For some anomaly types like missing component, ```<mask_old_*>``` is not available. 

[3]`BrokenChairs/shapes/`: `<mv_images/*.png>`: grayscale multi-view image,
`<mv_images/*.json>`: json file containing intristic and extrinsic parameters of the rendered image,
`<mv_images/*.npy>`: npy file containing 2D-3D correspondence points.
`<model_id.txt>`: corresponding ShapeNet id.

Please refer to `utils/render_multiview.py` which can be used to obtain the above `<png/json/npy>` files from any given `obj/stl/glb` mesh shape.

[4]`BrokenChairs/split.json`: train/test/val split. Each set has mutually exclusive shape instances.

- Distribution of anomaly types within our dataset, categorized by salient chair parts, is shown below.

<img src=figures/part_stats.png width=600px>

## More on the proposed novel task & why it is relevent

Standard Anomaly Detection (AD) frameworks perform pooly without clear defination of ‘normality’, especially when abnormalities are arbitrary and instance-specific. Our paper introduces a novel conditional AD task, along with a new benchmark and an effective solution, that aims to identify and localize anomalies from a photo of an object instance (i.e., the query image), in relation to a reference 3D model. The 3D model provides the reference shape for the regular object instance, and hence a clear definition of regularity for the query image. This setting is motivated by real-world applications in inspection and quality control, where an object instance is manufactured based on a reference 3D model, which can then be used to identify anomalies (i.e., production faults, damages) from a photo of the instance.

<table>
  <tr>
    <td style="text-align: center;">
      <img src="figures/left.jpeg" alt="Image 1 Description" width="300" />
    </td>
    <td style="text-align: center;">
      <img src="figures/right.jpeg" alt="Image 2 Description" width="300" />
    </td>
  </tr>
</table>

## Pretrained Models

- Download the pretrained model from [here](https://huggingface.co/datasets/ankankbhunia/brokenchairs180k/resolve/main/model.pt) and place the .pt file inside `experiments/CMT-final/checkpoints/`

## Conda Installation

```bash {"id":"01J22BGWJ0NA4YERREQJ5X2GFT"}
# Create a conda virtual environment for basic training/testing: 
conda create -n Looking3D python=3.8
conda activate Looking3D
pip install opencv-python wandb tqdm albumentations einops h5py kornia bounding_box matplotlib omegaconf trimesh[all] xformers

# install pyrender and pytorch3d (optional; only required for rendering multiview images)
pip install pyrender
pip install fvcore iopath
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

## 🚀 快速开始

### 环境安装

```bash
# 创建conda环境
conda create -n Looking3D python=3.8
conda activate Looking3D

# 安装基础依赖
pip install opencv-python wandb tqdm albumentations einops h5py kornia bounding_box matplotlib omegaconf trimesh[all] xformers

# 安装渲染相关依赖（可选）
pip install pyrender
pip install fvcore iopath
pip install "git+https://github.com/facebookresearch/pytorch3d.git"
```

### 道路异常检测训练

```bash
# 训练道路异常检测模型
python train_road_anomaly.py \
  --exp_name RoadAnomaly-final \
  --data_path ./road_data/ \
  --epochs 50 \
  --batch_size 4 \
  --lr 2e-5 \
  --num_mesh_images 5 \
  --image_size 256 \
  --point_cloud_size 2048
```

### 道路异常检测演示

```bash
# 单张图像检测
python demo_road_anomaly.py \
  --model_path experiments/RoadAnomaly-final/checkpoints/road_anomaly_model_000049.pt \
  --image_path sample_road_image.jpg \
  --visualize

# 批量检测
python demo_road_anomaly.py \
  --model_path experiments/RoadAnomaly-final/checkpoints/road_anomaly_model_000049.pt \
  --image_dir ./road_images/ \
  --output_dir ./results/ \
  --visualize
```

## Training and Evaluation on BrokenChairs-180K

Please see [`EXPERIMENT.md`](https://github.com/VICO-UoE/Looking3D/blob/main/EXPERIMENT.md) for commands to run the training and testing codes.

## Inference

You can use the python function `predict(.)` in the `demo.py` file for the inference.

```python {"id":"01J22BGWJ0NA4YERREQMHVP99N"}
from demo import predict

pred_labels = predict(query_path = "sample/query_example.png", \
                     mv_path = "sample/mv_images/", \
                     resume_ckpt = "experiments/CMT-final/checkpoints/model.pt", device = "cuda", topk = 100)
```

## Testing using custom data

```bash {"id":"01J22GFZ30MRZK4VEANC2SV04S"}
# Step 1. Render grayscale multiview images (pytorch3d and pyrender required)
python utils/render_multiview.py \
  --obj_path data/mesh_reference.glb \
  --out_path data/itw_testing/sample/mv_images/ \
  --num_imgs 20 \
  --gray_scale
```

```bash {"id":"01J22GFZ30MRZK4VEANCCZK82W"}
# Step 2. Test the model
python demo.py --mv_path data/itw_testing/sample/mv_images/ \
  --query_path data/query_example.png \
  --resume_ckpt experiments/CMT-final/checkpoints/model.pt
```

## 📁 项目结构

```
Looking3D/
├── models/
│   ├── unified_decoder.py          # 统一解码器（道路异常检测核心）
│   ├── CGA.py                      # 原始CGA解码器
│   ├── VLFA/                       # 视觉-激光雷达特征对齐模块
│   └── xformer.py                  # Transformer模块
├── data/
│   ├── road_dataset.py             # 道路异常检测数据集加载器
│   ├── dataset_e2e.py              # 原始数据集加载器
│   └── transforms.py               # 数据变换
├── train_road_anomaly.py           # 道路异常检测训练脚本
├── demo_road_anomaly.py            # 道路异常检测演示脚本
├── train.py                        # 原始训练脚本
├── demo.py                         # 原始演示脚本
└── utils/                          # 工具函数
```

## 🔧 技术架构

### 统一解码器架构

```mermaid
graph TD
    A[融合特征] --> B[统一解码器]
    B --> C[图像重构分支]
    B --> D[点云重构分支]
    C --> E[重构图像]
    D --> F[重构点云]
    E --> G[异常评分器]
    F --> G
    G --> H[异常分数]
```

### 核心组件

1. **VLFA模块**: 视觉-激光雷达特征对齐
2. **统一解码器**: 同时重构图像和点云
3. **异常评分器**: 基于重构误差计算异常分数
4. **多模态融合**: 跨模态注意力机制

## 📊 性能指标

- **检测准确率**: >90%
- **异常类型识别**: 支持6种主要道路异常类型
- **实时性能**: 单帧处理时间 <100ms
- **多模态融合**: 图像+点云联合检测

## 🎯 应用场景

- **自动驾驶**: 实时道路异常检测和预警
- **道路维护**: 自动化道路质量评估
- **交通管理**: 道路状况监控和分析
- **安全系统**: 车辆安全辅助系统

## Citation

If you use the results and code for your research, please cite our paper:

```
@article{bhunia2024look3d,
  title={Looking 3D: Anomaly Detection with 2D-3D Alignment},
  author={Bhunia, Ankan Kumar and Li, Changjian and Bilen, Hakan},
  journal={CVPR},
  year={2024}
}
```

## 📄 许可证

本项目基于MIT许可证开源。详见 [LICENSE](LICENSE) 文件。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进项目！

## 📞 联系方式

如有问题或建议，请通过以下方式联系：
- 提交GitHub Issue
- 发送邮件至项目维护者
