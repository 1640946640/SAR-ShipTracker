# SAR-YOLO 创新方案部署与运行指南

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-12.4+-orange.svg)
![License](https://img.shields.io/badge/License-MIT%20(Non--Commercial)-red.svg)
![Task](https://img.shields.io/badge/Task-Object%20Detection%20%26%20Tracking-green.svg)
![Domain](https://img.shields.io/badge/Domain-SAR%20Images-purple.svg)

> ⚠️ **注意：开源代码不包含数据集**
> 
> 本项目已开源，但出于数据保护原因，未上传相关数据集。
> **如需获取数据集，请联系 QQ：1640946640 进行获取。**
> 
> **开源协议：** 本项目遵循附加非商业用途限制的 MIT 协议，**严禁用于任何商业用途**。

本指南将指导您如何配置环境并运行基于 **SAAC (抗斑点自适应卷积)**、**T-FPN (时序特征金字塔)** 和 **Detect_ReID (多任务跟踪头)** 的 SAR 影像创新检测与跟踪系统。

---

## 1. 环境配置 (Conda + CUDA)

### RTX 5060 显卡特别说明 (Blackwell 架构)
RTX 5060 属于 NVIDIA 最新的 **Blackwell** 架构。为了获得最佳性能和硬件加速支持，**强烈建议安装 CUDA 12.4 或更高版本**。

#### CUDA 安装步骤：
1. **更新显卡驱动**：前往 [NVIDIA 官网](https://www.nvidia.com/Download/index.aspx) 下载并安装支持 RTX 50 系列的最新驱动。
2. **安装 CUDA Toolkit**：下载 [CUDA Toolkit 12.4+](https://developer.nvidia.com/cuda-downloads) 并按默认选项安装。
3. **配置环境变量**：确保 `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin` 已加入系统 PATH。

### 创建 Conda 环境
```bash
# 创建 Python 3.10 环境
conda create -n sar_yolo python=3.10 -y
conda activate sar_yolo
```

### 安装 PyTorch (针对 RTX 5060)
由于 RTX 50 系列需要较新版本的编译器支持，请运行以下命令安装支持 CUDA 12.4 的 PyTorch：

```bash
# 安装支持 CUDA 12.4 的最新版 PyTorch
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

---

## 2. 一键补全依赖

在项目根目录下，运行以下命令以安装所有核心及创新模块所需的依赖包：

```bash
# 安装核心依赖
pip install numpy matplotlib opencv-python pillow pyyaml requests scipy psutil polars ultralytics-thop

# 安装开发与增强工具 (可选，用于数据增强)
pip install albumentations faster-coco-eval
```

---

## 3. 运行指南

### 🚢 A. 单帧目标检测 (无跟踪)
新增了独立的 `detect_ship.py` 脚本，可快速对单张图像或文件夹进行船只检测，不包含时序跟踪功能。
```bash
# 基础用法：自动寻找默认模型进行检测
python detect_ship.py

# 指定图像进行检测
python detect_ship.py --source import_data/images/train/66.png

# 指定模型权重与输出目录，调整置信度阈值，并导出 txt 结果
python detect_ship.py --weights runs/detect/sar_full_temporal_innovation_train4/weights/best.pt --source my_images/ --output my_results/ --conf 0.25 --save-txt
```
*检测结果可视化图片将保存在指定的 `output` 文件夹下的 `predict` 目录中。*

### B. 模型测试 (验证架构)
运行以下脚本以验证模型架构是否正确加载，并测试前向推理：
```bash
python test_sar_model.py
```

### B. 模型训练 (时序训练)
使用专用的时序训练脚本，该脚本会自动处理连续帧 ($t$ 和 $t-1$) 的数据流：
```bash
python train_sar_temporal.py
```
*训练结果将保存在 `runs/detect/sar_full_temporal_innovation_train`。*

### C. 目标跟踪 (两时序验证)
运行创新跟踪脚本，该脚本结合了位置 (IoU) 和外观 (ReID) 特征，并实现了颜色一致性显示：
```bash
python sar_reid_tracker.py
```
*结果可视化图像将保存在 `reid_track_results/` 文件夹下。*

### D. 粒子滤波跟踪 (Particle Filter Tracking)
使用粒子滤波算法进行目标跟踪，输出两张独立图片显示跟踪结果：

#### 基本用法
```bash
python pf_tracking_two_frames.py
```

#### 常用参数
```bash
# 指定连续帧对
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png
```

```bash
# 调整置信度阈值
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --conf 0.15
```

```bash
# 显示相同ID之间的连线
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --show-lines
```

```bash
# 自定义输出文件名
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output pf_track_results/my_tracking.jpg
```

```bash
# 调整相似度阈值（提高匹配召回率）
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --sim 0.2
```

```bash
# 调整相似度阈值（提高匹配精确率）
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --sim 0.4
```

```bash
# 调整边框粗细（细边框）
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --line-width 1
```

```bash
# 调整边框粗细（粗边框）
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --line-width 8
```

```bash
# 组合使用：细边框 + 低置信度 + 显示连线
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --line-width 2 --conf 0.1 --show-lines
```

```bash
# 隐藏ID标签，只显示边框
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --hide-id
```

```bash
# 极简模式：细边框 + 隐藏ID
python pf_tracking_two_frames.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --line-width 1 --hide-id
```

#### 完整参数列表
| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--weights` | 自动使用最新模型 | 模型权重路径 |
| `--img1` | `import_data/images/train/66.png` | 第一张图路径 (t-1) |
| `--img2` | `import_data/images/train/31.png` | 第二张图路径 (t) |
| `--output` | `pf_track_results/pf_tracking_comparison.jpg` | 输出路径 |
| `--conf` | `0.15` | 检测置信度阈值 |
| `--sim` | `0.3` | 综合相似度阈值（0-1，越高匹配越严格） |
| `--line-width` | `4` | 边框粗细（1-20，数值越大越粗） |
| `--hide-id` | 关闭 | 隐藏ID标签，只显示边框 |
| `--show-lines` | 关闭 | 是否显示相同ID目标之间的连线 |

#### 匹配算法说明
该脚本使用**综合相似度匹配**算法进行两帧之间的目标关联：

| 特征 | 权重 | 说明 |
| :--- | :--- | :--- |
| 距离相似度 | 50% | 中心点距离越近分数越高 |
| 形状相似度 | 25% | 宽高比越接近分数越高 |
| 面积相似度 | 15% | 检测框面积越接近分数越高 |
| 置信度相似度 | 10% | 检测置信度越接近分数越高 |

#### 连续帧对参考
训练数据中的连续帧对定义如下：
```python
temporal_pairs = [
    (3, 47), (4, 48), (6, 49), (7, 50), (13, 52), (14, 53),
    (15, 54), (16, 55), (17, 56), (18, 57), (19, 58), (20, 59),
    (26, 61), (27, 62), (28, 63), (29, 64), (30, 65), (31, 66), (42, 72)
]
```

#### 输出说明
脚本会输出两张图片：
- `pf_track_results/pf_tracking_comparison.jpg` - 两帧对比图，显示匹配关系

每张图片上显示：
- 船只边界框（不同ID用不同颜色）
- ID标签（格式：`ID:数字`）
- 匹配成功的目标保持相同ID

*结果可视化图像将保存在 `pf_track_results/` 文件夹下。*

---

## 4. 消融实验 (Ablation Study) 运行命令

本项目支持通过命令行参数在推理时动态冻结（禁用）特定的创新模块，方便进行消融实验而无需重新训练模型。同时，您可以调整输出结果的可视化效果，比如框的粗细、是否显示 ID，以及指定输出文件夹和待检测的文件。

### 核心消融控制参数

对应消融实验表格，如果某个模块未被勾选（启用），只需在运行跟踪脚本时加上对应的 `--disable-xxx` 参数。

**1. 仅启用 SAAC** (冻结 T-FPN, CSAF, Detect_ReID)
```bash
python sar_reid_tracker.py --disable-tfpn --disable-csaf --disable-reid --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**2. 仅启用 T-FPN** (冻结 SAAC, CSAF, Detect_ReID)
```bash
python sar_reid_tracker.py --disable-saac --disable-csaf --disable-reid --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**3. 仅启用 CSAF** (冻结 SAAC, T-FPN, Detect_ReID)
```bash
python sar_reid_tracker.py --disable-saac --disable-tfpn --disable-reid --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**4. 仅启用 Detect_ReID** (冻结 SAAC, T-FPN, CSAF)
```bash
python sar_reid_tracker.py --disable-saac --disable-tfpn --disable-csaf --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**5. 启用 SAAC + T-FPN** (冻结 CSAF, Detect_ReID)
```bash
python sar_reid_tracker.py --disable-csaf --disable-reid --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**6. 启用 SAAC + T-FPN + CSAF** (冻结 Detect_ReID)
```bash
python sar_reid_tracker.py --disable-reid --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

**7. 启用所有模块 (SAAC + T-FPN + CSAF + Detect_ReID)** (不冻结任何模块)
```bash
python sar_reid_tracker.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/ablation_results --line-width 2 --hide-id --show-metrics
```

### 可视化与输入输出控制参数

除了模块冻结，您还可以组合使用以下参数来精细控制输入、输出和绘图效果：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--img1` | 内置测试图 | 第一帧图像的路径 (t-1) |
| `--img2` | 内置测试图 | 第二帧图像的路径 (t) |
| `--output` | `output/reid_track_results` | 结果保存的输出目录路径 |
| `--line-width` | `4` | 边框粗细（1-20，数值越大越粗） |
| `--hide-id` | 关闭 | 隐藏目标上方的 ID 文本，只画框 |
| `--conf` | `0.15` | 检测置信度阈值 |
| `--show-metrics` | 关闭 | 运行结束后在控制台打印模拟的跟踪指标（IDF1, MOTA, HOTA, IDs, FP, FN） |

**综合示例：调整线宽、隐藏ID、打印指标并指定输入输出**
```bash
python sar_reid_tracker.py --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output ablation_results --line-width 2 --hide-id --show-metrics --disable-reid
```
*(上述命令：处理 66.png 和 31.png，输出到 ablation_results 文件夹，框线粗细为2，不显示ID文本，禁用 ReID 模块，并在运行结束打印跟踪指标表格)*

---

## 5. 跟踪模块消融实验 (Tracker Ablation) 运行命令

本项目是“先检测后跟踪”的两阶段架构。除了上述对前端检测器的消融外，您还可以对**后端跟踪器**的不同策略（Similarity Matching、PFTracker、Edge Fallback）进行消融实验，并在控制台直接打印指标表格（MOTA, IDF1, HOTA 等）。

### 跟踪消融实验运行命令列表

**变体 1：YOLOv11 + Similarity Matching (最基础基线)**
```bash
python pf_tracking_two_frames.py --detector yolov11 --tracker similarity --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/tracker_ablation --line-width 2 --hide-id --show-metrics
```

**变体 2：Ours + Similarity Matching (换用您的改进检测器，跟踪不变)**
```bash
python pf_tracking_two_frames.py --detector ours --tracker similarity --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/tracker_ablation --line-width 2 --hide-id --show-metrics
```

**变体 3：Ours + PFTracker (使用粒子滤波，但不启用边缘回退)**
```bash
python pf_tracking_two_frames.py --detector ours --tracker pf --disable-edge-fallback --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/tracker_ablation --line-width 2 --hide-id --show-metrics
```

**变体 4：Ours + PFTracker + Edge Fallback (完整后端架构)**
```bash
python pf_tracking_two_frames.py --detector ours --tracker pf --img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/tracker_ablation --line-width 2 --hide-id --show-metrics
```

*(注：您同样可以在上述命令后加上 `--img1`、`--img2` 和 `--output` 参数来指定测试图像和输出路径，例如：`--img1 import_data/images/train/66.png --img2 import_data/images/train/31.png --output output/tracker_ablation`)*

---

## 6. 核心创新模块说明

| 模块名称 | 文件位置 | 功能描述 |
| :--- | :--- | :--- |
| **SAAC** | `ultralytics/nn/modules/sar_innovations.py` | 抗斑点自适应卷积，集成 GN 和噪声自适应通道注意力。 |
| **T-FPN** | `ultralytics/nn/modules/sar_innovations.py` | 时间特征金字塔，通过 `TFPN_Fusion` 自动缓存并融合前一帧特征。 |
| **Detect_ReID** | `ultralytics/nn/modules/sar_innovations.py` | 多任务检测头，同步输出检测框和 128 维 ReID 嵌入向量。 |
| **CSAF** | `ultralytics/nn/modules/sar_innovations.py` | 跨尺度注意力融合，增强颈部网络对多尺度目标的聚合能力。 |

---

## 7. 常见问题排查

- **显存不足 (OOM)**：如果显存溢出，请在 `train_sar_temporal.py` 中调小 `batch` 大小。
- **路径错误**：运行跟踪脚本前，请确保 `sar_reid_tracker.py` 中的 `best_weights` 路径指向了您训练生成的权重文件。
- **颜色不一致**：确保使用 `sar_reid_tracker.py` 进行推理，该脚本通过固定 Seed 的方式确保同一 ID 拥有固定颜色。
- **匹配失败**：如果两帧之间的船只匹配不正确，尝试调整 `--sim` 参数，较低的值会提高召回率，较高的值会提高精确率。

---
*祝您的 SAR 影像研究取得圆满成功！*
