# WTMamba-YOLO

基于小波变换和 Mamba 架构的高效目标检测模型

项目简介

WTMamba-YOLO 是一个创新的目标检测模型，结合了小波变换（Wavelet Transform）和 Mamba 架构的优势，通过多尺度特征提取和双分支处理机制，实现了高效的目标检测性能。

核心特性

1. WTMambaBlock 核心模块

WTMambaBlock 是本项目的核心创新，采用双分支架构：

- 全局分支 (Global Branch): 使用 WTC\_Mamba 进行长程依赖建模
- 局部分支 (Local Branch): 使用 ResDWConv 捕获局部空间特征
- 身份分支 (Identity Branch): 保留原始特征信息

2. WTC\_Mamba (Wavelet Transform Channel Mamba)

结合小波变换和 Mamba 的优势：

- 多级小波分解: 支持训练时和推理时不同级别的小波分解
- 自适应状态空间: 根据任务类型和通道数自动调整状态维度
- 双重注意力机制: 空间注意力和通道注意力
- 检测优化: 针对目标检测任务的特殊优化

3. 关键组件

AdaptiveNorm
自适应归一化层，根据输入特征动态选择归一化策略：

- BatchNorm: 适用于大批量数据
- LayerNorm: 适用于小批量数据
- Identity: 适用于极小批量情况

MBCA\_F (Multi-Branch Channel Attention Fusion)
多分支通道注意力融合模块：

- 通道注意力机制
- 可选的空间注意力
- 特征对齐和融合

ResDWConv
残差深度卷积模块：

- 深度可分离卷积
- 残差连接
- 检测任务优化的激活函数

模型架构

配置文件: [WTMamba-YOLO.yaml](ultralytics/cfg/models/WTMamba-YOLO.yaml)

```
nc: 4  # 类别数
scales: # 模型复合缩放常数
  T: [0.33, 0.25, 1024]  # 596 层, 2.42M 参数, 6.1 GFLOPs
```

Backbone 结构

1. SimpleStem: 初始特征提取 (128 通道)
2. C3k2: 基础特征处理模块
3. VisionClueMerge: 视觉线索融合
4. WTMambaBlock: 核心特征提取（支持多种配置）
5. SPPF: 空间金字塔池化

Head 结构

采用 FPN (Feature Pyramid Network) 结构：

- P3/8: 小目标检测 (256 通道)
- P4/16: 中等目标检测 (512 通道)
- P5/32: 大目标检测 (1024 通道)

参数说明

WTMambaBlock 参数

| 参数                    | 类型    | 默认值        | 说明                                  |
| --------------------- | ----- | ---------- | ----------------------------------- |
| `c1`                  | int   | -          | 输入通道数                               |
| `dim`                 | int   | None       | 内部维度（默认等于 c1）                       |
| `global_ratio`        | float | 0.6        | 全局分支通道比例                            |
| `local_ratio`         | float | 0.2        | 局部分支通道比例                            |
| `fusion_method`       | str   | "concat"   | 融合方法：concat/channel\_attention/cbam |
| `kernels`             | int   | 3          | 卷积核大小                               |
| `ssm_ratio`           | float | 1          | SSM 扩展比例                            |
| `forward_type`        | str   | "v2"       | 前向传播类型：v1/v2/v052d                  |
| `wt_levels`           | int   | 2          | 小波分解级别                              |
| `wt_type`             | str   | 'db1'      | 小波类型                                |
| `detection_optimized` | bool  | True       | 是否针对检测优化                            |
| `use_local_branch`    | bool  | True       | 是否使用局部分支                            |
| `wavelet_mode`        | str   | 'balanced' | 小波模式：balanced/detection/efficient   |

WTC\_Mamba 参数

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

使用方法

训练模型

```python
from ultralytics import YOLO

# 加载模型
model = YOLO('ultralytics/cfg/models/WTMamba-YOLO.yaml')

# 训练
results = model.train(
    data='coco128.yaml',
    epochs=100,
    imgsz=640,
    batch=16
)
```

推理

```python
from ultralytics import YOLO

# 加载训练好的模型
model = YOLO('path/to/weights.pt')

# 推理
results = model('path/to/image.jpg')
```

自定义配置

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

模型特点

优势

1. 高效性: 通过小波变换减少计算复杂度
2. 多尺度处理: 多级小波分解捕获不同尺度特征
3. 双分支架构: 全局和局部特征互补
4. 自适应归一化: 根据输入动态调整归一化策略
5. 检测优化: 专门针对目标检测任务优化

适用场景

- 实时目标检测
- 边缘设备部署
- 多尺度目标检测
- 复杂场景目标识别

技术细节

小波变换

使用 Daubechies 小波（db1）进行多尺度分解：

- LL: 低频分量，保留主要信息
- LH, HL, HH: 高频分量，捕获细节特征

Mamba 架构

基于选择性状态空间模型（Selective State Space Models）：

- 线性复杂度
- 长程依赖建模
- 高效的序列建模

注意力机制

- 通道注意力: 动态调整通道权重
- 空间注意力: 关注重要区域
- 自适应融合: 根据特征重要性动态融合

性能指标

- 参数量: 2.42M
- 计算量: 6.1 GFLOPs
- 层数: 596 层

文件结构

```
WTMamba-YOLO-main/
├── ultralytics/
│   ├── cfg/
│   │   └── models/
│   │       └── WTMamba-YOLO.yaml    # 模型配置文件
│   └── nn/
│       └── modules/
│           └── enhanced_mambablock.py # 核心模块实现
├── model/
│   ├── lib_mamba/                    # Mamba 库
│   └── mobilemamba/                  # MobileMamba 模块
└── coco128/                          # 示例数据集
```

依赖项

- PyTorch
- Ultralytics
- timm
- 其他依赖见 requirements.txt

引用

如果您使用了本项目，请引用：

```bibtex
@software{ma2026wtmamba_yolo,
  title={WTMamba-YOLO: A Vehicle Detection Model for Complex Traffic Scenarios},
  author={Ma, Zezhong and Li, Yexue and Tao, Maohu},
  year={2026},
  url={https://github.com/MZZ80/WTMamba-YOLO}
}
```

许可证

本项目遵循相应的开源许可证。

联系方式

如有问题或建议，请通过以下方式联系：

- 提交 Issue
- 发送 Pull Request

***

注意: 本项目仍在持续开发中，欢迎贡献代码和建议！
