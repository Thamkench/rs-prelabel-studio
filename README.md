# RS Prelabel Studio

[English](./README_EN.md) | 简体中文

RS Prelabel Studio 是一个面向遥感影像解译与变化分析场景的科研级预标注工作台。项目以 Web 化方式整合开放词汇遥感语义分割与变化检测流程，目标是在真实生产与科研实验之间建立一条可复用、可扩展、可审查的任务执行链路，用于快速生成预标注结果、辅助人工修订，并支持后续结果导出与质量核查。

当前版本围绕 `Seg2Change` 及其相关能力进行工程化封装，在尽量保持上游模型主体不被侵入修改的前提下，将单期语义分割、建筑变化检测、语义变化检测、双时相影像对齐、结果栅格导出与矢量化等能力统一接入到同一套 Web 工作流中。

## 1. 项目概述

### 1.1 项目定位

遥感预标注系统通常面临两个核心问题：

- 模型能力与业务流程脱节。研究代码往往能够产出结果，但难以直接嵌入实际的标注与核查流程。
- 多任务能力分散。单期分割、二值变化检测、语义变化检测通常依赖不同脚本与不同输入约定，难以形成统一工作台。

RS Prelabel Studio 旨在解决上述问题。项目通过统一的任务接口、运行时配置生成、结果管理与 Web 可视化界面，将模型推理过程转化为可直接面向数据生产的预标注流程。

### 1.2 技术路线

本项目当前采用“上游模型能力 + 工程化适配层 + Web 任务工作台”的总体技术路线：

- 上游模型层：以 `seg2change/` 目录中的 Seg2Change 相关实现为核心能力来源。
- 适配层：通过 `adapters/` 与 `backend/services/pipelines/` 将不同任务模式封装为统一执行接口。
- Web 层：基于 `FastAPI` 提供任务创建、文件上传、任务调度、状态查询与结果访问接口，并通过前端页面提供交互式工作台。

对于语义变化检测，本项目并不是简单调用原始脚本，而是在仓库内部逐步重写为项目自有的执行管线，以便支持更清晰的输入输出约定、运行时配置落盘、结果组织、预览构建与后续扩展。

### 1.3 系统界面

建议在此插入系统主页或任务工作台总览图，用于展示项目整体界面与任务流。

```text
建议图片文件名：
docs/images/overview.png
```

示例插图位置：

```markdown
![RS Prelabel Studio Overview](docs/images/overview.png)
```

### 1.4 仓库结构

```text
frontend/    前端页面模板、样式与交互逻辑
backend/     FastAPI 应用、接口、任务调度与执行服务
adapters/    面向不同任务模式的适配层
configs/     任务默认配置
docs/        文档与补充说明
seg2change/  上游 Seg2Change 相关代码与依赖
uploads/     上传影像及预览缓存
outputs/     任务输出目录
```

## 2. 核心功能

RS Prelabel Studio 当前面向三类典型任务：语义分割、语义变化检测、建筑变化检测。三类任务共享统一的任务配置入口，但在输入组织、推理流程和输出结果上各有侧重。

### 2.1 语义分割

面向单期遥感影像，生成像素级语义分割结果，并进一步输出彩色栅格、切块中间结果与矢量化成果，以支持预标注与后处理核查。

能力特点：

- 支持单景遥感影像输入。
- 支持开放词汇类别配置与提示词扩展。
- 支持切块推理、重叠区域融合与整图结果回拼。
- 支持 GeoTIFF、GeoJSON、SHP 等结果输出。

建议在此插入语义分割结果图，例如：

```markdown
![Semantic Segmentation Result](docs/images/semantic_segmentation.png)
```

### 2.2 语义变化检测

面向双时相遥感影像，联合输出二值变化区域与语义转移结果，适用于地类变化、场景结构变化及开放类别变化分析任务。

能力特点：

- 支持双时相影像统一任务配置。
- 支持预对齐 / 重投影到统一参考网格。
- 同时输出二值变化图与语义变化转移图。
- 支持变化图例、变化矢量结果与预览叠加。

该部分建议至少展示以下两类图：

- 双时相输入与变化叠加预览图。
- 语义变化类别转移结果图。

示例插图位置：

```markdown
![Semantic Change Detection Result](docs/images/semantic_change.png)
```

### 2.3 建筑变化检测

面向城镇扩张、拆建识别、建筑增减核查等场景，对双时相影像中的建筑变化区域进行快速预标注。

能力特点：

- 聚焦二值建筑变化检测任务。
- 支持双时相影像输入与统一网格对齐。
- 可作为变化任务的快速基线能力，也适合作为人工标注前筛选工具。
- 输出结果可直接用于后续矢量化、面积统计与人工核查。

建议插入建筑变化检测结果图，例如：

```markdown
![Building Change Detection Result](docs/images/building_change.png)
```

## 3. 环境配置与安装说明

### 3.1 说明

本项目当前由两部分依赖共同构成：

- Web 工作台依赖：主要用于前后端页面、任务管理、栅格处理与结果导出。
- `Seg2Change` 运行时依赖：主要用于开放词汇分割、特征提取与变化检测主干推理。

需要说明的是：

- 当前根目录尚未单独维护一份完整的统一 `requirements.txt`。
- `seg2change/requirements.txt` 是现阶段最重要的上游依赖参考。
- 实际运行中还需要补充 Web 服务与地理处理相关依赖，如 `fastapi`、`uvicorn`、`jinja2`、`rasterio`、`geopandas` 等。

因此，现阶段推荐采用 Conda 环境进行安装，并按照“PyTorch / OpenMMLab / Seg2Change / Web 工作台补充依赖”的顺序完成配置。

### 3.2 推荐环境

建议使用以下基础环境：

- Python `3.9`
- CUDA `12.1`（如需 GPU 推理）
- PyTorch `2.4.1`
- torchvision `0.19.1`
- torchaudio `2.4.1`

### 3.3 环境创建

```bash
conda create -n rs_prelabel_studio python=3.9 -y
conda activate rs_prelabel_studio
```

### 3.4 安装 PyTorch 与基础深度学习依赖

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 xformers==0.0.28.post1 \
  --index-url https://download.pytorch.org/whl/cu121
```

### 3.5 安装 OpenMMLab 相关依赖

```bash
pip install -U openmim
mim install mmcv==2.2.0
pip install mmsegmentation
```

说明：

- 根据 `seg2change/README.md` 的现有说明，某些环境下 `mmseg` 与 `mmcv` 的版本约束可能需要进一步手动协调。
- 如果安装后出现 `mmseg` / `mmcv` 兼容性错误，请优先检查二者版本是否与当前 `Seg2Change` 代码路径一致。

### 3.6 安装 Seg2Change 依赖

```bash
pip install -r seg2change/requirements.txt
```

### 3.7 安装 Web 工作台与地理处理依赖

根据当前代码实际使用情况，建议补充安装以下依赖：

```bash
pip install fastapi uvicorn jinja2 python-multipart
pip install rasterio geopandas shapely pillow tqdm
```

如果后续需要对依赖做更严格的复现实验管理，建议在仓库根目录新增独立的：

- `requirements.txt`
- 或 `environment.yml`

以便将 Web 端与模型端依赖统一固化。

### 3.8 模型权重准备

当前流程依赖以下几类权重文件：

- SAM3 权重
- DINOv2 权重
- Seg2Change / CACH 变化检测头权重

建议按 `seg2change/README.md` 中提供的来源下载，并放置到对应目录，例如：

```text
seg2change/weights/sam3/
seg2change/weights/dinov2/
seg2change/weights/cach/
```

### 3.9 启动项目

完成依赖安装后，可通过以下命令启动 Web 工作台：

```bash
uvicorn backend.app:app --reload
```

默认访问地址：

```text
http://127.0.0.1:8000
```

---

当前 README 先提供中文版本，并聚焦于项目介绍、功能展示与环境配置三部分。后续如项目正式开源，建议继续补充：

- 英文版 README
- 快速开始示例
- 数据组织格式说明
- 模型权重下载说明
- FAQ 与已知问题
- 引用格式与致谢
