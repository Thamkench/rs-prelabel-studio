# RS Prelabel Studio

<p align="center">
  <b>面向遥感语义分割与变化检测的开放词汇预标注平台</b>
</p>

<p align="center">
  <a href="./README.md">English</a> | 简体中文
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9-blue">
  <img src="https://img.shields.io/badge/Task-Remote%20Sensing%20Pre--labeling-orange">
  <img src="https://img.shields.io/badge/Backbone-Seg2Change-purple">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-lightgrey">
</p>

---

## 1. 项目简介

**RS Prelabel Studio** 是一个面向遥感影像智能解译与变化检测任务的预标注平台，旨在将开放词汇遥感语义分割与语义变化检测模型转化为可复用、可交互、可导出的样本生产工具。

项目基于 **Seg2Change** 及其相关开放词汇视觉表征能力，面向遥感场景中的单期语义分割、双时相语义变化检测和建筑变化检测任务，构建了一套从影像输入、模型推理、结果后处理到矢量化导出的轻量化工作流。

<p align="center">
  <img src="assets/项目总览.jpg" width="900">
</p>

<p align="center">
  <b>RS Prelabel Studio 项目总览</b>
</p>

高分辨率遥感影像通常具有覆盖范围广、地物类型复杂、目标尺度差异显著和变化区域空间分布离散等特点，导致像素级或对象级人工标注成本较高。与此同时，现有先进遥感解译模型多以科研代码形式发布，虽然具备较强的实验性能，但在真实样本生产过程中仍面临配置复杂、任务切换不便、结果检查困难和 GIS 格式衔接不足等问题。

RS Prelabel Studio 的设计目标是在遥感智能模型与人工标注流程之间建立一个清晰、轻量且易于扩展的中间层。平台将模型预测结果作为初始标注候选，为研究人员和工程人员提供可视化预标注、快速核查、结果导出和人工修订入口，从而提高遥感样本构建与变化检测任务中的数据生产效率。

**核心亮点**

- **开放词汇类别定义**：支持根据用户自定义类别文本进行遥感语义识别，无需重新训练即可快速生成目标类别的预标注结果。
- **三类核心预标注任务**：集成语义分割、语义变化检测和建筑变化检测三类遥感智能解译功能，覆盖单期影像解译与双时相变化分析场景。
- **快速生成深度学习标签**：可将模型预测结果导出为 GeoTIFF、GeoJSON、SHP 等格式，便于后续人工修订、样本整理和训练数据构建。
- **无需训练即可获得初始结果**：基于开放词汇分割与 Seg2Change 预训练能力，可直接对新影像进行推理，适合作为新数据集标注前的 baseline 或初始参考结果。
- **面向真实标注流程设计**：支持大幅遥感影像滑窗推理、结果后处理和矢量化导出，使科研模型结果更容易进入人工核查与 GIS 编辑流程。

> 当前版本主要定位为科研实验、预标注辅助与工程原型验证工具。模型输出结果建议作为人工核查和精修的初始候选结果，而不建议直接作为最终标注成果。

---

## 2. 方法概述

RS Prelabel Studio 的算法基础主要来自 Seg2Change 及其开放词汇遥感语义变化检测框架。整体思路是利用开放词汇视觉模型获得遥感影像中的语义表达，再面向单期或双时相任务生成语义分割、变化检测或建筑变化检测结果。

其中，**SegEarth-OV3** 可理解为面向遥感场景的开放词汇语义分割模型，能够依据文本类别提示对遥感影像中的地物类型进行识别。**SAM3** 提供了较强的视觉分割与区域表征能力，可为开放词汇分割过程提供高质量的视觉先验。**DINOv2** 是一种自监督视觉表征模型，能够为遥感影像提供泛化性较强的图像特征。**CACH** 是 Seg2Change 中用于遥感语义变化检测的关键训练模块与权重，用于增强双时相影像之间的语义关联建模和变化识别能力。

在本项目中，DINOv2 和 SAM3 提供基础视觉特征与分割能力，SegEarth-OV3 赋予模型开放词汇语义理解能力，Seg2Change 则进一步将单期语义分割能力扩展到双时相语义变化检测任务。RS Prelabel Studio 在此基础上组织任务配置、批量推理、结果后处理、矢量化导出和人工核查入口，使模型预测结果能够更自然地进入遥感数据标注、样本构建和 GIS 分析流程。

---

## 3. 核心功能

RS Prelabel Studio 当前围绕三类遥感预标注任务展开：**语义分割**、**语义变化检测** 和 **建筑变化检测**。

| 功能模块 | 任务目标 | 典型应用 |
| --- | --- | --- |
| 语义分割 | 识别单期遥感影像中的地物类别 | 地物解译、样本预标注、开放类别探索 |
| 语义变化检测 | 识别双时相影像中的变化区域及变化前后语义类别 | 土地覆盖变化分析、语义变化样本构建 |
| 建筑变化检测 | 识别建筑物新增、拆除或显著变化区域 | 城市扩张监测、违建筛查、灾损评估 |

### 3.1 语义分割

语义分割模块面向单期高分辨率遥感影像，主要用于生成像素级地物类别预测结果。当前预设的分割类别包括 **水域、林地、低矮植被、裸地、不透水面、建筑** 六种地物。该模块可作为遥感地物解译、样本集构建和人工标注前预处理的重要辅助工具。

**要点：**

- 加载影像后，可在预览窗口中进行可视化展示；如果影像较大，加载过程可能需要一定时间。
- 分割类别支持编辑，可根据实际任务自定义添加地物类型，并像使用 SAM 类模型一样构建文本提示词；建议优先使用英文提示词。
- 默认滑窗大小为 512 px，可选择保存滑窗切块的彩色可视化推理结果，便于后续对比分析。
- 分割结果支持导出为 GeoTIFF、GeoJSON、SHP 等格式，便于进入 GIS 软件或后续训练数据制作流程。

测试数据为 Maxar 提供的 Kenya 洪水灾前开源影像，获取时间为 2023 年 11 月 30 日，空间分辨率约为 0.3 m。原始数据链接为：[https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery/](https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery/)。


#### 3.1.1 语义分割结果可视化叠加

下图展示了语义分割结果与原始遥感影像的叠加效果。当前示例未启用重叠区域融合方法，因此部分切块边缘可能存在一定的边界效应。

<p align="center">
  <img src="assets/语义分割/分割可视化叠加.jpg" width="900">
</p>

<p align="center">
  <b>语义分割结果可视化叠加</b>
</p>

#### 3.1.2 滑窗推理可视化结果

下图展示了大幅遥感影像在滑窗推理过程中的部分切块结果。第一行为原始影像切块，第二行为对应的语义分割可视化结果。

<table>
  <tr>
    <td align="center"><b>原图 Patch 1</b></td>
    <td align="center"><b>原图 Patch 2</b></td>
    <td align="center"><b>原图 Patch 3</b></td>
    <td align="center"><b>原图 Patch 4</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义分割/images/r0_c2048.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c2560.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c3584.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c5632.png" width="180"></td>
  </tr>
  <tr>
    <td align="center"><b>分割结果 1</b></td>
    <td align="center"><b>分割结果 2</b></td>
    <td align="center"><b>分割结果 3</b></td>
    <td align="center"><b>分割结果 4</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义分割/colors/r0_c2048.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c2560.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c3584.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c5632.png" width="180"></td>
  </tr>
</table>

---

### 3.2 语义变化检测

语义变化检测模块面向双时相高分辨率遥感影像，不仅能够识别变化区域，还能够识别变化前后的地物类型。当前预设的语义类别包括 **水域、林地、低矮植被、裸地、不透水面、建筑** 六种地物。

相比传统二值变化检测，语义变化检测能够提供更丰富的地物转移信息。例如，模型输出结果可以进一步表达为 **林地 → 裸地**、**不透水面 → 建筑**、**水域 → 低矮植被** 等变化类型。该功能可用于土地覆盖变化分析、城市扩张监测、生态环境变化评估和语义变化检测数据集构建等场景。

**要点：**

- 输入两期影像后，可在预览窗口中进行可滑动对比分析。
- 当两期影像参考坐标系不同或空间分辨率存在差异时，可选择进行配准和重采样处理。
- 变化类别支持编辑，可根据实际任务自定义添加地物类型，并像使用 SAM 类模型一样构建文本提示词；建议优先使用英文提示词。
- 默认滑窗大小为 512 px，可选择保存滑窗切块的彩色可视化推理结果，便于后续对比分析。
- 支持动态设置重叠区域大小以及重叠区域融合策略。
- 分割结果支持导出为 GeoTIFF、GeoJSON、SHP 等格式。

#### 3.2.1 语义变化检测结果示例

本节展示所使用的测试样例来自开源 **SECOND**（SEmantic Change detectiON Dataset）数据集。SECOND 是遥感语义变化检测领域较常用的公开数据集之一，提供双时相遥感影像、前后时相语义标注以及语义变化标注，覆盖建筑、树木、水体、低矮植被、裸地、运动场等典型地物类别，适合用于语义变化检测模型的评测、可视化分析与样本构建研究。

SECOND 数据集项目主页为：[https://captain-whu.github.io/SCD/](https://captain-whu.github.io/SCD/)

下图展示了语义变化检测在五组典型切块上的可视化结果。每一行对应一组样例，按 **前时相影像、后时相影像、前时相分割、后时相分割、语义变化结果** 的顺序进行横向排列，便于直接比较时相差异与语义转移关系。

<table>
  <tr>
    <td align="center"><b>前时相影像</b></td>
    <td align="center"><b>后时相影像</b></td>
    <td align="center"><b>前时相分割</b></td>
    <td align="center"><b>后时相分割</b></td>
    <td align="center"><b>语义变化结果</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义变化检测/tiles1/image_a/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles1/image_b/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles1/seg_a_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles1/seg_b_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles1/semantic_change_color/r0_c0.png" width="170"></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义变化检测/tiles2/image_a/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles2/image_b/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles2/seg_a_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles2/seg_b_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles2/semantic_change_color/r0_c0.png" width="170"></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义变化检测/tiles3/image_a/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles3/image_b/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles3/seg_a_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles3/seg_b_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles3/semantic_change_color/r0_c0.png" width="170"></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义变化检测/tiles4/image_a/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles4/image_b/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles4/seg_a_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles4/seg_b_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles4/semantic_change_color/r0_c0.png" width="170"></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义变化检测/tiles5/image_a/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles5/image_b/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles5/seg_a_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles5/seg_b_color/r0_c0.png" width="170"></td>
    <td align="center"><img src="assets/语义变化检测/tiles5/semantic_change_color/r0_c0.png" width="170"></td>
  </tr>
</table>

<p align="center">
  <b>语义变化检测切块结果示例</b>
</p>

---

### 3.3 建筑变化检测

建筑变化检测模块聚焦于双时相遥感影像中的建筑物变化，主要用于识别建筑新增、拆除或显著变化区域。

该模块适用于城市更新监测、建设用地变化核查、违章建筑筛查和灾后建筑损毁评估等场景。通过自动提取建筑变化候选区域，可减少人工逐图检查工作量，并为后续人工核查、矢量修订和变化统计提供基础结果。

**要点：**

- 高分辨率影像建筑轻度角度差异不影响检测效果；
- 支持自定义建筑类别的自然语言描述；
- 默认512px滑块推理，可选保存切块可视化结果；
- 结果支持导出为 GeoTIFF、GeoJSON、SHP 等格式，

#### 3.3.1 建筑变化检测结果示例

<p align="center">
  <img src="assets/建筑变化检测.jpg" width="900">
</p>

<p align="center">
  <b>建筑变化检测结果</b>
</p>

---

## 4. 环境安装

### 4.1 克隆项目

```bash
git clone https://github.com/Thamkench/rs-prelabel-studio.git
cd rs-prelabel-studio
```

### 4.2 创建 Conda 环境

```bash
conda create -n rs_prelabel_studio python=3.9 -y
conda activate rs_prelabel_studio
```

### 4.3 安装 PyTorch 与 xFormers

CUDA 12.1 环境可参考：

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 xformers==0.0.28.post1 \
  --index-url https://download.pytorch.org/whl/cu121
```

如果本地 CUDA 版本不同，请根据实际驱动和 CUDA 版本选择对应的 PyTorch 安装命令。

### 4.4 安装 OpenMMLab 相关依赖

```bash
pip install -U openmim
mim install mmcv==2.2.0
```

### 4.5 安装项目依赖

```bash
pip install -r seg2change/requirements.txt
pip install fastapi uvicorn jinja2 python-multipart pyyaml
pip install rasterio geopandas shapely pillow tqdm
```

> 如果遇到 `mmcv` 或 `mmsegmentation` 版本兼容问题，请参考 Seg2Change 原始环境配置，并根据本地环境适当调整版本约束。

---

## 5. 模型权重准备

模型权重建议统一放置在 `seg2change/weights/` 目录下，并为不同模型组件分别创建子文件夹。

```text
seg2change/
└── weights/
    ├── sam3/
    │   └── sam3.pth
    ├── dinov2/
    │   ├── dinov2_vits14_pretrain.pth
    │   └── dinov2_vitb14_pretrain.pth
    └── cach/
        └── best.pth
```

推荐组织方式如下：

| 权重组件 | 建议路径 | 说明 |
| --- | --- | --- |
| SAM3 | `seg2change/weights/sam3/` | 放置 SAM3 相关模型权重 |
| DINOv2-Small | `seg2change/weights/dinov2/` | 放置 `dinov2_vits14_pretrain.pth` |
| DINOv2-Base | `seg2change/weights/dinov2/` | 放置 `dinov2_vitb14_pretrain.pth` |
| CACH / Seg2Change Head | `seg2change/weights/cach/` | 放置 `best.pth` |

参考下载入口：

- SAM3: [Hugging Face](https://huggingface.co/facebook/sam3) / [ModelScope](https://modelscope.cn/models/facebook/sam3)
- DINOv2-Small: [dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
- DINOv2-Base: [dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)
- CACH checkpoint: [best.pth](https://github.com/yogurts-sy/Seg2Change/blob/main/exp/CK/best.pth)

---

## 6. 启动平台

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

然后在浏览器中访问：

```text
http://127.0.0.1:8000
```

启动后，可以在页面中创建预标注任务，选择任务类型，上传遥感影像，运行模型推理，并查看或导出预测结果。

---

## 7. 仓库结构

```text
rs-prelabel-studio/
├── adapters/                  # 任务适配层
├── backend/                   # 后端服务与任务管理
│   ├── api/                   # API 路由
│   ├── schemas/               # 请求与任务数据结构
│   └── services/              # 任务执行、预览和处理流程
├── configs/                   # 任务配置文件
├── docs/                      # 文档与示例图片
├── engines/                   # 模型执行引擎
├── frontend/                  # 页面模板和静态文件
├── patches/seg2change/        # Seg2Change 相关补丁或说明
├── scripts/                   # 辅助脚本
├── seg2change/                # Seg2Change 模型代码与依赖
├── uploads/                   # 上传文件和临时数据
└── outputs/                   # 预测结果和导出文件
```

---

## 8. Roadmap

后续计划逐步完善以下内容：

- [ ] 提供示例数据和一键 Demo；
- [ ] 增加 Docker 部署方式；
- [ ] 完善任务日志和失败恢复机制；
- [ ] 支持大规模数据批处理；
- [ ] 优化类别配置和提示词模板管理；
- [ ] 接入更多遥感分割与变化检测模型；


---

## 9. 致谢

本项目基于 Seg2Change 及相关开放词汇遥感语义分割、变化检测研究进行工程化扩展。感谢以下开源项目、模型方法和数据集为本项目提供基础支持与参考。

### 9.1 开源项目与模型方法

- [Seg2Change](https://github.com/yogurts-sy/Seg2Change)：为本项目的语义变化检测流程提供了重要的算法基础和实现参考。
- [SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3)：为遥感开放词汇语义分割能力提供了重要参考。
- [DynamicEarth](https://github.com/likyoo/DynamicEarth)：为遥感场景下的开放词汇地表覆盖理解提供了相关参考。
- [UCD-SCM](https://github.com/StephenApX/UCD-SCM)：为语义变化检测任务和数据组织方式提供了参考。
- DINOv2：为遥感影像的自监督视觉特征表达提供了重要基础。
- SAM 系列模型：为开放词汇分割和区域级视觉表征提供了重要参考。

### 9.2 示例数据与公开数据集

本项目 README 中的部分示例图像和测试结果基于以下公开数据或数据集生成：

- [Maxar Open Data / Kenya Imagery](https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery)：用于单期遥感语义分割示例，主要展示大幅高分辨率影像的滑窗推理、可视化叠加和结果导出流程。
- [SECOND Dataset](https://captain-whu.github.io/SCD/)：用于语义变化检测示例，主要展示双时相影像、前后时相语义分割结果以及语义变化结果的可视化效果。

上述数据仅用于科研实验、方法验证和预标注流程展示。使用相关数据时，请遵循其原始数据发布方的使用条款和引用要求。

如果你在研究或项目中使用了 Seg2Change 相关模型、代码或权重，请引用原始论文：

```bibtex
@misc{su2026seg2change,
  title={Seg2Change: Adapting Open-Vocabulary Semantic Segmentation Model for Remote Sensing Change Detection},
  author={You Su and Yonghong Song and Jingqi Chen and Zehan Wen},
  year={2026},
  eprint={2604.11231},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2604.11231},
}
