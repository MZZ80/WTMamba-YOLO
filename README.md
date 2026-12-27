# WTMamba-YOLO

**WTMamba-YOLO: A Vehicle Detection Model for Complex Traffic Scenarios**

面向复杂交通场景的轻量化多尺度车辆检测模型（小波变换 + Mamba + YOLOv11）

- 论文标题：WTMamba-YOLO: A Vehicle Detection Model for Complex Traffic Scenarios
- 作者：Zezhong Ma, Yexue Li, Maohu Tao（湖北文理学院）
- 代码仓库：<https://github.com/MZZ80/WTMamba-YOLO>
- 许可证：MIT License

## 项目简介

复杂交通场景下的车辆检测面临密集遮挡、光照与天气剧烈变化，以及路侧监控设备算力与存储受限等多重挑战。WTMamba-YOLO 在 YOLOv11 框架上引入轻量化 WTMambaBlock 与多分支特征融合模块 MBCA-F，在保持极低计算量的同时提升复杂场景下的检测精度：

- 在 UA-DETRAC 数据集上，mAP@50 达到 **57.55 ± 0.5%**，较 YOLOv11n 提升 **2.92 个百分点**（相对提升 5.35%），参数量 **2.42 M**（较 YOLOv11n 降低 11.4%），计算量 **6.1 GFLOPs**。
- 在 UAVDT-M 数据集上，mAP@50 达到 **66.8%**，较 YOLOv11n 提升 **7.2 个百分点**（相对提升 12.08%），表现出较强的跨数据集泛化能力。
- 在 Jetson Orin Nano 8 GB（15 W 模式）上以 TensorRT FP16 部署，端到端延迟 **31.0 ms**、帧率 **32 FPS**，较 YOLOv11n 延迟降低 25.8%、帧率提升 34.8%；FP16 量化仅带来 **0.2 个百分点** 的 mAP@50 损失（57.55% → 57.35%），能效 **2.7 FPS·W⁻¹**。

## 核心模块

### 1. WTMambaBlock（三路通道划分，Cg + Cl + Ci = C）

WTMambaBlock 是本项目的核心创新，输入特征沿通道维划分为三组互不重叠且完备的子集，分别送入三个分支：

- **全局语义分支（WTC-Mamba）**：对通道子集 Cg 做离散小波变换与 Visual SSM 多分辨率频域分解和全局序列建模，提供全局上下文与频域表示两类特征。
- **局部残差分支（ResDWConv）**：对通道子集 Cl 做残差深度可分离卷积，编码多尺度感受野内的局部纹理细节。
- **恒等映射分支（Identity）**：通道子集 Ci 不做任何变换直接保留，以零计算代价保住原始低层视觉信息。

三个子集互斥且完备，通道划分不改变输入总通道数。由于 WTC-Mamba 内部已将 Mamba 路径与小波路径按元素相加融合，进入 MBCA-F 的只有 3 个张量（而非 4 类特征），由同一个共享通道门控统一加权。

### 2. WTC-Mamba（Wavelet Transform and Channel Attention Mamba）

结合小波变换与 Mamba 的双分支并行结构：

- **Mamba 路径**：对输入特征做跨二维扫描的选择性状态空间建模，线性复杂度捕获长程依赖；输入与输出路径均施加批归一化（双 BN 设计），以稳定数据分布、加速收敛。
- **小波路径**：二维离散小波变换（DWT）分解为 LL、LH、HL、HH 四个子带，分别经深度可分离卷积处理后沿通道拼接，再由逆小波变换（IWT）重建。
- **融合与重标定**：两路输出按元素相加，再经通道注意力（Sigmoid 门控）自适应重标定，得到最终输出。
- **自适应状态空间**：根据任务类型与通道数自动调整状态维度；支持训练时（`wt_levels_train`）与推理时（`wt_levels_infer`）使用不同的小波分解级数。

### 3. MBCA-F（Multi-Branch Feature Concatenation Channel Attention Fusion）

采用"拼接—重标定—融合"机制，将 WTC-Mamba 的全局特征、ResDWConv 的局部边缘特征与恒等映射的原始特征进行融合：

1. 三路分支特征沿通道维拼接，得到与输入同通道数的聚合张量 U（B×C×H×W）；
2. 全局平均池化（GAP）将空间信息压缩为通道描述子；
3. 由 1×1 卷积 + Sigmoid 构成的门控生成通道注意力权重向量（取值 0\~1）；
4. 权重逐通道作用于 U 后，经 1×1 卷积 + BN + GELU 的融合投影层输出同宽度的融合特征。

该模块只使用一个共享通道门控，而非对四类特征分别加权。

### 4. 关键组件

**AdaptiveNorm**
自适应归一化层，根据输入特征动态选择归一化策略：

- BatchNorm：适用于大批量数据
- LayerNorm：适用于小批量数据
- Identity：适用于极小批量情况

**ResDWConv（Residual Depthwise Separable Convolution）**

- 深度可分离卷积 + SiLU 激活（替代 ReLU，避免负区梯度被硬截断造成的神经元死亡）
- 加权残差连接：引入可学习标量（初始化为 0.7）动态融合主分支与恒等映射，缓解深层网络的梯度传播瓶颈

## 模型架构

配置文件：[WTMamba-YOLO.yaml](ultralytics/cfg/models/WTMamba-YOLO.yaml)

```
nc: 4  # 类别数：car, bus, van, other
scales: # 模型复合缩放常数
  T: [0.33, 0.25, 1024]  # 596 层（代码统计）, 2.42M 参数, 6.1 GFLOPs
```

**Backbone 结构**

1. SimpleStem：初始特征提取（128 通道）
2. C3k2：基础特征处理模块
3. VisionClueMerge：视觉线索融合
4. WTMambaBlock：核心特征提取（多尺度、多分支）
5. SPPF：空间金字塔池化

**Neck 结构**

采用 FPN 结构，遵循"重提取、轻融合"策略：Backbone 用注意力机制充分挖掘深层特征，Neck 通过简单拼接 + 1×1 卷积快速整合多尺度特征。

- P3/8：小目标检测（256 通道）
- P4/16：中等目标检测（512 通道）
- P5/32：大目标检测（1024 通道）

## 实验结果（论文数据）

### UA-DETRAC 对比实验

所有模型均从头训练（不使用预训练权重），输入 640×640，AdamW 优化器，每个模型以 3 个随机种子（0、1、2）各训练一次并取均值。

| Model        | FPS     | Parameters/M | mAP\@50 All/%   | Car      | Bus      | Van  | Other |
| ------------ | ------- | ------------ | --------------- | -------- | -------- | ---- | ----- |
| YOLOv5n      | 142     | 1.9          | 47.78           | 68.4     | 69.6     | 37.1 | 16.0  |
| VFNet        | 11      | 33.5         | 51.38           | 77.4     | 69.5     | 33.2 | 25.4  |
| YOLOX-Nano   | 175     | 0.91         | 47.65           | 69.8     | 68.2     | 33.0 | 19.6  |
| YOLOv8n      | 96      | 3.2          | 56.43 ± 0.26    | 73.9     | 71.4     | 49.2 | 31.2  |
| YOLOv11n     | 118     | 2.73         | 54.63 ± 0.4     | 70.0     | 73.3     | 52.2 | 23.0  |
| Mamba-YOLO-T | 68      | 6.1          | 56.60 ± 0.46    | 73.4     | 66.9     | 51.1 | 35.0  |
| **Ours**     | **126** | **2.42**     | **57.55 ± 0.5** | **78.4** | **73.6** | 48.3 | 29.9  |

WTMamba-YOLO 参数量仅 2.42 M（介于 YOLOv5n 的 1.9 M 与 YOLOv8n 的 3.2 M 之间），mAP\@50 优于所有对比模型；car 类精度 78.4%，超过参数量十倍以上的 VFNet（77.4%）。相比 YOLOv8n 与 YOLOv11n，mAP\@50 分别提升 1.12 与 2.92 个百分点。

### 消融实验

以 YOLOv11n 为基线，并设置参数量对齐的宽度匹配对照组以排除参数规模影响。

| Configuration          | WTC-Mamba | MBCA-F | ResDWConv | P/%      | R/%      | Params/M | GFLOPs  | mAP\@50/%       |
| ---------------------- | --------- | ------ | --------- | -------- | -------- | -------- | ------- | --------------- |
| YOLOv11n               | ×         | ×      | ×         | 50.2     | 53.6     | 2.73     | 7.2     | 54.63 ± 0.4     |
| YOLOv11n（宽度匹配）         | ×         | ×      | ×         | 49.8     | 53.2     | 2.42     | 5.9     | 54.0 ± 0.4      |
| + WTC-Mamba            | ✓         | ×      | ×         | 54.2     | 52.0     | 2.25     | 6.3     | 53.9 ± 0.3      |
| + MBCA-F               | ✓         | ✓      | ×         | 60.5     | 51.2     | 2.38     | 6.2     | 56.4 ± 0.4      |
| **+ ResDWConv (Ours)** | ✓         | ✓      | ✓         | **62.3** | **53.6** | **2.42** | **6.1** | **57.55 ± 0.5** |
| Ours w/o WTC-Mamba     | ×         | ✓      | ✓         | 53.8     | 50.6     | 1.50     | 4.1     | 55.2 ± 0.4      |

与同参数量（2.42 M）的宽度匹配对照组相比，本模型 mAP\@50 绝对提升 3.55 个百分点；去掉 WTC-Mamba 后参数量虽压缩至 1.50 M，但 mAP\@50 降至 55.2%，验证了该模块特征提取的不可替代性。

### UAVDT-M 对比实验

| Model        | P/%      | R/%      | mAP\@50/% | Parameters/M | GFLOPs  |
| ------------ | -------- | -------- | --------- | ------------ | ------- |
| YOLOv5n      | 59.0     | 48.6     | 49.9      | 1.9          | 4.5     |
| YOLOv8n      | 64.7     | 49.3     | 57.2      | 3.2          | 8.1     |
| YOLOv11n     | 66.5     | 53.6     | 59.6      | 2.73         | 7.2     |
| Mamba-YOLO-T | 66.6     | 53.9     | 60.6      | 6.1          | 14.3    |
| **Ours**     | **67.3** | **63.6** | **66.8**  | **2.42**     | **6.1** |

### 边缘平台部署（Jetson Orin Nano 8 GB / 15 W）

部署配置：Ubuntu 22.04 + JetPack 6.0（L4T 36.3，内核 5.15），CUDA 12.2.12 / cuDNN 8.9.4 / TensorRT 8.6.2 / VPI 3.1；PyTorch → ONNX（opset 12）→ TensorRT FP16 引擎；卷积与矩阵乘在 GPU 执行，NMS 与坐标解码放在 CPU；batch = 1、输入 640×640、100 次预热 + 1000 次实测。

| Model    | Parameters/M | GFLOPs  | mAP\@50/% (FP16) | Engine Size/MB | Latency/ms | FPS      | Power/W  | Energy Efficiency |
| -------- | ------------ | ------- | ---------------- | -------------- | ---------- | -------- | -------- | ----------------- |
| YOLOv8n  | 3.20         | 8.1     | 56.23            | 6.8            | 37.2       | 26.9     | 12.0     | 2.2               |
| YOLOv11n | 2.73         | 7.2     | 54.43            | 5.9            | 41.8       | 23.9     | 12.0     | 2.0               |
| **Ours** | **2.42**     | **6.1** | **57.35**        | **5.6**        | **31.0**   | **32.0** | **12.0** | **2.7**           |

- 端到端延迟 31.0 ms，包含预处理、NMS 与坐标解码；帧率为端到端延迟的倒数。
- 峰值 GPU 显存 486 MB，峰值 CPU 进程内存 538 MB，合计约占 8 GB 统一内存的 12.5%。
- 实测模块输入功耗 12.0 W（15 W 功耗上限下），能效 2.7 FPS·W⁻¹；满载连续运行 1 小时无故障。
- 满足路侧交通检测器不低于 25 FPS 的实时性要求。

## 数据集

### UA-DETRAC

- 100 段视频序列（北京、天津 24 个路口，24 FPS，共 13 万余帧），涵盖阴天、晴天、雨天和夜间等光照与天气条件，约 121 万个标注框。
- 实验使用 10,000 帧采样数据（79,115 个标注框），帧分辨率 960×540：
  - 目标尺度（√(w×h)）中位数 58 px；小目标（<32 px）15.2%、中目标（32–96 px）62.5%、大目标（≥96 px）22.3%；宽高比中位数 1.32。
  - 类别分布：car 66,704 框（84.3%）、bus 5,183 框（6.6%）、van 6,593 框（8.3%）、other 635 框（0.8%）；各类尺度中位数分别为 55、138、65、99 px。
- 划分方式：按**视频序列级** 8:1:1 划分（训练 80 段 / 验证 10 段 / 测试 10 段），每段序列只属于一个子集，不跨集共享；划分完成后再在各自子集内按固定时间间隔抽帧，剔除无标注目标的帧，最终保留 10,000 帧。
- 数据来源：<https://www.kaggle.com/datasets/bratjay/ua-detrac-orig>

### UAVDT-M

- 无人机拍摄的大规模车辆检测基准，约 10 小时、8 万帧原始视频，含 14 类属性（场景、天气、飞行高度、车辆类别等）。
- 同样采用**视频序列级**划分（每个 M0xxx 连续航拍片段不可拆分，整体归入训练集或验证集），比例约 6:4，不跨集共享序列；划分后按固定间隔抽帧。
- 数据来源：<https://sites.google.com/site/daviddo0323/projects/uavdt>

## 实验环境与训练配置

| 项目     | 配置                           |
| ------ | ---------------------------- |
| 操作系统   | Ubuntu 22.04                 |
| CPU    | 32-vCPU Intel Xeon Gold 6430 |
| GPU    | RTX 4090（24 GB）× 2           |
| 内存     | 240 GB                       |
| 框架     | PyTorch 2.1.0                |
| CUDA   | 12.1                         |
| Python | 3.10                         |

训练超参数（统一用于所有对比模型与消融实验）：

| 参数         | 取值          |
| ---------- | ----------- |
| 优化器        | AdamW       |
| 初始学习率      | 5×10⁻³      |
| 权重衰减       | 5×10⁻⁴      |
| Batch size | 64          |
| Epochs     | 150         |
| 输入尺寸       | 640 × 640   |
| 预训练权重      | 不使用（全部从头训练） |

## 使用方法

### 训练模型

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('ultralytics/cfg/models/WTMamba-YOLO.yaml')

# 训练（论文设置：AdamW, lr0=5e-3, weight_decay=5e-4, batch=64, epochs=150, 640x640）
results = model.train(
    data='path/to/UA-DETRAC.yaml',
    epochs=150,
    imgsz=640,
    batch=64,
    optimizer='AdamW',
    lr0=0.005,
    weight_decay=0.0005,
    device='0,1',
)
```

也可直接使用命令行脚本（默认参数与论文一致，仅 `epochs` 默认值为 300，需按论文改为 150）：

```bash
python train.py --data path/to/UA-DETRAC.yaml --config ultralytics/cfg/models/WTMamba-YOLO.yaml --epochs 150 --batch_size 64
```

### 推理与验证

```python
from ultralytics import YOLO

model = YOLO('path/to/weights.pt')
results = model('path/to/image.jpg')          # 推理
metrics = model.val(data='path/to/UA-DETRAC.yaml')  # 验证
```

### 自定义配置

```python
from ultralytics.nn.modules import WTMambaBlock

# 创建自定义 WTMambaBlock
block = WTMambaBlock(
    c1=256,
    dim=256,
    global_ratio=0.6,
    local_ratio=0.2,
    fusion_method="channel_attention",
    detection_optimized=True,
    wavelet_mode='balanced'
)
```

## 参数说明

### WTMambaBlock 参数

| 参数                    | 类型    | 默认值        | 说明                                  |
| --------------------- | ----- | ---------- | ----------------------------------- |
| `c1`                  | int   | -          | 输入通道数                               |
| `dim`                 | int   | None       | 内部维度（默认等于 c1）                       |
| `global_ratio`        | float | 0.6        | 全局分支通道比例（Cg）                        |
| `local_ratio`         | float | 0.2        | 局部分支通道比例（Cl）                        |
| `fusion_method`       | str   | "concat"   | 融合方法：concat/channel\_attention/cbam |
| `kernels`             | int   | 3          | 卷积核大小                               |
| `ssm_ratio`           | float | 1          | SSM 扩展比例                            |
| `forward_type`        | str   | "v2"       | 前向传播类型：v1/v2/v052d                  |
| `wt_levels`           | int   | 2          | 小波分解级别                              |
| `wt_type`             | str   | 'db1'      | 小波类型                                |
| `detection_optimized` | bool  | True       | 是否针对检测优化                            |
| `use_local_branch`    | bool  | True       | 是否使用局部分支                            |
| `wavelet_mode`        | str   | 'balanced' | 小波模式：balanced/detection/efficient   |

### WTC-Mamba 参数

| 参数                    | 类型    | 默认值        | 说明                              |
| --------------------- | ----- | ---------- | ------------------------------- |
| `channels`            | int   | -          | 通道数                             |
| `mode`                | str   | 'balanced' | 模式：efficient/balanced/detection |
| `wt_levels_train`     | int   | 2          | 训练时小波级别                         |
| `wt_levels_infer`     | int   | 1          | 推理时小波级别                         |
| `wt_type`             | str   | 'db1'      | 小波类型                            |
| `kernel_size`         | int   | 5          | 卷积核大小                           |
| `ssm_ratio`           | float | 1          | SSM 扩展比例                        |
| `forward_type`        | str   | "v2"       | 前向传播类型                          |
| `detection_optimized` | bool  | True       | 检测优化                            |
| `adaptive_state`      | bool  | True       | 自适应状态                           |

## 模型特点

**优势**

1. 高效性：小波变换将大部分计算迁移到低分辨率子带，6.1 GFLOPs 即可达到 57.55% mAP\@50
2. 多尺度处理：多级小波分解 + 三分支并行，兼顾全局上下文与局部细节
3. 双分支互补：全局语义与局部纹理特征经共享通道门控自适应融合
4. 轻量化设计：2.42 M 参数、5.6 MB FP16 引擎，适合边缘部署
5. 检测优化：针对密集遮挡、小目标和退化成像场景设计

**已知局限**

- 车辆被大面积遮挡、外观特征极度缺失时，car/van/bus 易混淆；极端小目标与严重遮挡目标仍以漏检为主。
- MBCA-F 中的全局平均池化会将被遮挡与遮挡目标的响应一起平均，在最需要判别性描述子时反而稀释通道重标定效果。
- 相邻框严重重叠时 NMS 可能把两辆部分可见车辆合并为一个检测，造成定位误差与检测数量下降。
- 受公开数据集样本分布限制，极端恶劣天气下的失效模式尚未定量评估。

## 文件结构

```
WTMamba-YOLO-main/
├── ultralytics/
│   ├── cfg/
│   │   └── models/
│   │       └── WTMamba-YOLO.yaml      # 模型配置文件
│   └── nn/
│       └── modules/
│           └── enhanced_mambablock.py # WTMambaBlock / WTC_Mamba / MBCA_F / ResDWConv 实现
├── model/
│   ├── lib_mamba/                     # Mamba 库
│   └── mobilemamba/                   # MobileMamba 模块
├── selective_scan/                    # 选择性扫描 CUDA 算子
├── train.py                           # 训练/验证/推理入口
└── requirements.txt                   # 依赖清单
```

## 依赖项

- PyTorch 2.1.0、torchvision 0.16.0
- Ultralytics（本仓库内置）
- mamba-ssm 2.0.2、causal-conv1d 1.4.0、selective\_scan 0.0.2
- PyWavelets 1.8.0、timm 1.0.15
- 其他依赖见 [requirements.txt](requirements.txt)

> 说明：`selective_scan` 与 `causal-conv1d` 需要与 CUDA 版本匹配的编译环境（论文实验环境为 CUDA 12.1）。

## 性能指标

| 指标                     | 数值                              |
| ---------------------- | ------------------------------- |
| 参数量                    | 2.42 M                          |
| 计算量                    | 6.1 GFLOPs                      |
| 层数                     | 596（代码统计）                       |
| UA-DETRAC mAP\@50      | 57.55 ± 0.5%                    |
| UAVDT-M mAP\@50        | 66.8%                           |
| RTX 4090 推理速度          | 126 FPS                         |
| Jetson Orin Nano（FP16） | 31.0 ms / 32 FPS，57.35% mAP\@50 |

## 引用

如果您使用了本项目或本文的方法，请引用：

```bibtex
@misc{ma2026wtmamba,
  title  = {WTMamba-YOLO: A Vehicle Detection Model for Complex Traffic Scenarios},
  author = {Ma, Zezhong and Li, Yexue and Tao, Maohu},
  year   = {2026},
  note   = {Manuscript; source code available at https://github.com/MZZ80/WTMamba-YOLO}
}
```

## 许可证

本项目基于 MIT License 开源发布。

## 联系方式

- Corresponding author: <taomaohu@hbuas.edu.cn>
- 欢迎提交 Issue 或 Pull Request
