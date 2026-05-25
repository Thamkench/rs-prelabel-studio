# RS Prelabel Studio

<p align="center">
  <b>An Open-Vocabulary Pre-labeling Platform for Remote Sensing Semantic Segmentation and Change Detection</b>
</p>

<p align="center">
  English | <a href="./README_ch.md">简体中文</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9-blue">
  <img src="https://img.shields.io/badge/Task-Remote%20Sensing%20Pre--labeling-orange">
  <img src="https://img.shields.io/badge/Backbone-Seg2Change-purple">
  <img src="https://img.shields.io/badge/Status-Research%20Prototype-lightgrey">
</p>

---

## 1. Introduction

**RS Prelabel Studio** is a pre-labeling platform for intelligent interpretation and change detection of remote sensing imagery. It aims to transform open-vocabulary remote sensing semantic segmentation and semantic change detection models into reusable, interactive, and exportable tools for sample production.

The project is built upon **Seg2Change** and related open-vocabulary visual representation capabilities. It targets three remote sensing tasks: single-temporal semantic segmentation, bi-temporal semantic change detection, and building change detection. The platform provides a lightweight workflow covering image input, model inference, result post-processing, and vectorized export.

<p align="center">
  <img src="assets/项目总览.jpg" width="900">
</p>

<p align="center">
  <b>Overview of RS Prelabel Studio</b>
</p>

High-resolution remote sensing imagery usually covers large areas and contains complex land-cover types, significant object-scale variations, and spatially scattered change regions. These characteristics make pixel-level or object-level manual annotation costly. At the same time, many advanced remote sensing interpretation models are released mainly as research code. Although they may achieve strong experimental performance, they still face practical challenges in real sample production, such as complex configuration, inconvenient task switching, difficult result inspection, and insufficient connection with GIS formats.

RS Prelabel Studio is designed to build a clear, lightweight, and extensible intermediate layer between remote sensing AI models and manual annotation workflows. The platform treats model predictions as initial annotation candidates and provides visual pre-labeling, quick inspection, result export, and manual refinement entry points for researchers and engineers. In this way, it helps improve the efficiency of remote sensing sample construction and change detection data production.

**Highlights**

- **Open-vocabulary category definition**: Supports remote sensing semantic recognition based on user-defined category text prompts, enabling fast pre-label generation for target categories without retraining.
- **Three core pre-labeling tasks**: Integrates semantic segmentation, semantic change detection, and building change detection, covering both single-temporal image interpretation and bi-temporal change analysis.
- **Fast generation of deep learning labels**: Exports model predictions to formats such as GeoTIFF, GeoJSON, and SHP, making them convenient for manual refinement, sample organization, and training-data construction.
- **Initial results without training**: Based on open-vocabulary segmentation and Seg2Change pretrained capabilities, the platform can directly perform inference on new images and serve as a baseline or initial reference for new dataset annotation.
- **Designed for real annotation workflows**: Supports sliding-window inference for large remote sensing images, result post-processing, and vectorized export, making research model outputs easier to integrate into manual inspection and GIS editing workflows.

> The current version is mainly positioned as a tool for research experiments, pre-labeling assistance, and engineering prototype validation. Model outputs are recommended as initial candidates for manual inspection and refinement, rather than as final annotation products.

---

## 2. Method Overview

The algorithmic foundation of RS Prelabel Studio mainly comes from Seg2Change and its open-vocabulary remote sensing semantic change detection framework. The general idea is to use open-vocabulary vision models to obtain semantic representations from remote sensing imagery, and then generate semantic segmentation, change detection, or building change detection results for single-temporal or bi-temporal tasks.

Specifically, **SegEarth-OV3** can be understood as an open-vocabulary semantic segmentation model for remote sensing scenes. It can identify land-cover categories in remote sensing images according to textual category prompts. **SAM3** provides strong visual segmentation and region representation capabilities, offering high-quality visual priors for the open-vocabulary segmentation process. **DINOv2** is a self-supervised visual representation model that provides generalizable image features for remote sensing imagery. **CACH** is a key training module and checkpoint in Seg2Change for remote sensing semantic change detection, which is used to enhance semantic association modeling and change recognition between bi-temporal images.

In this project, DINOv2 and SAM3 provide basic visual features and segmentation capabilities, SegEarth-OV3 provides open-vocabulary semantic understanding, and Seg2Change further extends single-temporal semantic segmentation to bi-temporal semantic change detection. Based on these components, RS Prelabel Studio organizes task configuration, batch inference, result post-processing, vectorized export, and manual inspection entry points, allowing model predictions to be more naturally integrated into remote sensing data annotation, sample construction, and GIS analysis workflows.

---

## 3. Core Features

RS Prelabel Studio currently focuses on three remote sensing pre-labeling tasks: **semantic segmentation**, **semantic change detection**, and **building change detection**.

| Module | Objective | Typical Applications |
| --- | --- | --- |
| Semantic segmentation | Identify land-cover categories in single-temporal remote sensing imagery | Land-cover interpretation, sample pre-labeling, open-category exploration |
| Semantic change detection | Identify changed regions and their before/after semantic categories in bi-temporal imagery | Land-cover change analysis, semantic change sample construction |
| Building change detection | Identify newly built, demolished, or significantly changed building regions | Urban expansion monitoring, illegal construction screening, disaster damage assessment |

### 3.1 Semantic Segmentation

The semantic segmentation module is designed for single-temporal high-resolution remote sensing imagery and is mainly used to generate pixel-level land-cover category predictions. The current default categories include **water, woodland, low vegetation, bare land, impervious surface, and building**. This module can serve as an important auxiliary tool for remote sensing interpretation, dataset construction, and preprocessing before manual annotation.

**Key points:**

- After loading an image, it can be visualized in the preview window. If the image is large, loading may take some time.
- Segmentation categories are editable. Users can add customized land-cover types and build prompts in a SAM-style manner. English prompts are recommended.
- The default sliding-window size is 512 px. Colored visualization results of sliding-window patches can be optionally saved under the project path for comparison and analysis.
- Segmentation results can be exported as GeoTIFF, GeoJSON, SHP, and other formats, making them convenient for GIS software and downstream training-data production.

The test data used here is an open image of Kenya before the flood event, provided by Maxar. It was acquired on November 30, 2023, with an approximate spatial resolution of 0.3 m. The original data link is: [https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery/](https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery/)

#### 3.1.1 Semantic Segmentation Overlay

The following figure shows the overlay of semantic segmentation results and the original remote sensing image. In this example, overlap-region fusion is not enabled, so some boundary effects may appear near patch edges.

<p align="center">
  <img src="assets/语义分割/分割可视化叠加.jpg" width="900">
</p>

<p align="center">
  <b>Semantic segmentation overlay</b>
</p>

#### 3.1.2 Sliding-Window Inference Visualization

The following figure shows several patches generated during sliding-window inference on a large remote sensing image. The first row shows the original image patches, and the second row shows the corresponding semantic segmentation visualization results.

<table>
  <tr>
    <td align="center"><b>Image Patch 1</b></td>
    <td align="center"><b>Image Patch 2</b></td>
    <td align="center"><b>Image Patch 3</b></td>
    <td align="center"><b>Image Patch 4</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义分割/images/r0_c2048.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c2560.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c3584.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/images/r0_c5632.png" width="180"></td>
  </tr>
  <tr>
    <td align="center"><b>Segmentation 1</b></td>
    <td align="center"><b>Segmentation 2</b></td>
    <td align="center"><b>Segmentation 3</b></td>
    <td align="center"><b>Segmentation 4</b></td>
  </tr>
  <tr>
    <td align="center"><img src="assets/语义分割/colors/r0_c2048.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c2560.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c3584.png" width="180"></td>
    <td align="center"><img src="assets/语义分割/colors/r0_c5632.png" width="180"></td>
  </tr>
</table>

---

### 3.2 Semantic Change Detection

The semantic change detection module is designed for bi-temporal high-resolution remote sensing imagery. It can not only identify changed regions, but also recognize the land-cover categories before and after the change. The current default semantic categories include **water, woodland, low vegetation, bare land, impervious surface, and building**.

Compared with traditional binary change detection, semantic change detection provides richer land-cover transition information. For example, model outputs can be further represented as **woodland → bare land**, **impervious surface → building**, or **water → low vegetation**. This function is useful for land-cover change analysis, urban expansion monitoring, ecological environment change assessment, and semantic change detection dataset construction.

**Key points:**

- After two temporal images are loaded, they can be displayed in the preview panel for sliding comparison.
- If the two images have different coordinate reference systems or spatial resolutions, registration and resampling can be optionally applied.
- Change categories are editable. Users can add customized land-cover types and build prompts in a SAM-style manner. English prompts are recommended.
- The default sliding-window size is 512 px. Colored visualization results of sliding-window patches can be optionally saved under the project path for comparison and analysis.
- The overlap size and overlap-region fusion strategy can be dynamically configured.
- Segmentation results can be exported as GeoTIFF, GeoJSON, SHP, and other formats.

#### 3.2.1 Semantic Change Detection Examples

The test samples in this section come from the open-source **SECOND** dataset, short for SEmantic Change detectiON Dataset. SECOND is one of the commonly used public datasets in remote sensing semantic change detection. It provides bi-temporal remote sensing images, semantic annotations for both temporal phases, and semantic change labels. It covers typical land-cover categories such as buildings, trees, water, low vegetation, bare land, and playgrounds, making it suitable for semantic change detection model evaluation, visualization analysis, and sample construction research.

SECOND dataset project page: [https://captain-whu.github.io/SCD/](https://captain-whu.github.io/SCD/)

The following figure shows semantic change detection visualization results on five representative patches. Each row corresponds to one sample. From left to right, the columns show **pre-temporal image, post-temporal image, pre-temporal segmentation, post-temporal segmentation, and semantic change result**, making it easier to compare temporal differences and semantic transition relationships.

<table>
  <tr>
    <td align="center"><b>Pre-temporal Image</b></td>
    <td align="center"><b>Post-temporal Image</b></td>
    <td align="center"><b>Pre-temporal Seg.</b></td>
    <td align="center"><b>Post-temporal Seg.</b></td>
    <td align="center"><b>Semantic Change</b></td>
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
  <b>Patch-level semantic change detection examples</b>
</p>

---

### 3.3 Building Change Detection

The building change detection module focuses on building changes in bi-temporal remote sensing imagery. It is mainly used to identify newly built, demolished, or significantly changed building regions.

This module is suitable for urban renewal monitoring, construction-land change inspection, illegal construction screening, and post-disaster building damage assessment. By automatically extracting building change candidates, it can reduce manual image-by-image inspection workload and provide basic results for subsequent manual verification, vector refinement, and change statistics.

**Key points:**

- Slight view-angle differences in high-resolution building imagery have limited impact on detection performance.
- Natural-language descriptions of building categories can be customized.
- The default sliding-window inference size is 512 px, and patch visualization results can be optionally saved.
- Results can be exported as GeoTIFF, GeoJSON, SHP, and other formats.

#### 3.3.1 Building Change Detection Example

<p align="center">
  <img src="assets/建筑变化检测.jpg" width="900">
</p>

<p align="center">
  <b>Building change detection result</b>
</p>

---

## 4. Environment Setup

### 4.1 Clone the Repository

```bash
git clone https://github.com/Thamkench/rs-prelabel-studio.git
cd rs-prelabel-studio
```

### 4.2 Create a Conda Environment

```bash
conda create -n rs_prelabel_studio python=3.9 -y
conda activate rs_prelabel_studio
```

### 4.3 Install PyTorch and xFormers

For CUDA 12.1, you can use:

```bash
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 xformers==0.0.28.post1 \
  --index-url https://download.pytorch.org/whl/cu121
```

If your local CUDA version is different, please choose the corresponding PyTorch installation command according to your driver and CUDA environment.

### 4.4 Install OpenMMLab Dependencies

```bash
pip install -U openmim
mim install mmcv==2.2.0
```

### 4.5 Install Project Dependencies

```bash
pip install -r seg2change/requirements.txt
pip install fastapi uvicorn jinja2 python-multipart pyyaml
pip install rasterio geopandas shapely pillow tqdm
```

> If you encounter compatibility issues with `mmcv` or `mmsegmentation`, please refer to the original Seg2Change environment configuration and adjust version constraints according to your local environment.

---

## 5. Model Checkpoints

It is recommended to place all model checkpoints under the `seg2change/weights/` directory, with separate subfolders for different model components.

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

Recommended organization:

| Component | Suggested Path | Description |
| --- | --- | --- |
| SAM3 | `seg2change/weights/sam3/` | Stores SAM3-related checkpoints |
| DINOv2-Small | `seg2change/weights/dinov2/` | Stores `dinov2_vits14_pretrain.pth` |
| DINOv2-Base | `seg2change/weights/dinov2/` | Stores `dinov2_vitb14_pretrain.pth` |
| CACH / Seg2Change Head | `seg2change/weights/cach/` | Stores `best.pth` |

Reference download links:

- SAM3: [Hugging Face](https://huggingface.co/facebook/sam3) / [ModelScope](https://modelscope.cn/models/facebook/sam3)
- DINOv2-Small: [dinov2_vits14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth)
- DINOv2-Base: [dinov2_vitb14_pretrain.pth](https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth)
- CACH checkpoint: [best.pth](https://github.com/yogurts-sy/Seg2Change/blob/main/exp/CK/best.pth)

---

## 6. Launch the Platform

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000 --reload
```

Then open the following address in your browser:

```text
http://127.0.0.1:8000
```

After startup, you can create pre-labeling tasks on the web page, select a task type, upload remote sensing images, run model inference, and view or export prediction results.

---

## 7. Repository Structure

```text
rs-prelabel-studio/
├── adapters/                  # Task adaptation layer
├── backend/                   # Backend service and task management
│   ├── api/                   # API routes
│   ├── schemas/               # Request and task data structures
│   └── services/              # Task execution, preview, and processing workflow
├── configs/                   # Task configuration files
├── docs/                      # Documentation and example images
├── engines/                   # Model execution engines
├── frontend/                  # Page templates and static files
├── patches/seg2change/        # Seg2Change-related patches or notes
├── scripts/                   # Utility scripts
├── seg2change/                # Seg2Change model code and dependencies
├── uploads/                   # Uploaded files and temporary data
└── outputs/                   # Prediction results and exported files
```

---

## 8. Roadmap

The following items are planned for future improvement:

- [ ] Provide example data and a one-click demo;
- [ ] Add Docker deployment support;
- [ ] Improve task logging and failure recovery mechanisms;
- [ ] Support large-scale data batch processing;
- [ ] Optimize category configuration and prompt template management;
- [ ] Integrate more remote sensing segmentation and change detection models.

---

## 9. Acknowledgements

This project is an engineering extension based on Seg2Change and related open-vocabulary remote sensing semantic segmentation and change detection research. We sincerely thank the following open-source projects, model methods, and datasets for their support and inspiration.

### 9.1 Open-Source Projects and Model Methods

- [Seg2Change](https://github.com/yogurts-sy/Seg2Change): Provides an important algorithmic foundation and implementation reference for the semantic change detection workflow of this project.
- [SegEarth-OV3](https://github.com/earth-insights/SegEarth-OV-3): Provides an important reference for open-vocabulary semantic segmentation in remote sensing.
- [DynamicEarth](https://github.com/likyoo/DynamicEarth): Provides related references for open-vocabulary land-cover understanding in remote sensing scenes.
- [UCD-SCM](https://github.com/StephenApX/UCD-SCM): Provides references for semantic change detection tasks and data organization.
- DINOv2: Provides an important foundation for self-supervised visual feature representation of remote sensing imagery.
- SAM-series models: Provide important references for open-vocabulary segmentation and region-level visual representation.

### 9.2 Example Data and Public Datasets

Some example images and test results in this README are generated based on the following public data or datasets:

- [Maxar Open Data / Kenya Imagery](https://www.maxar.com/en/products/imagery-and-geospatial/kenya-imagery): Used for the single-temporal semantic segmentation example, mainly to demonstrate sliding-window inference, overlay visualization, and result export on large high-resolution images.
- [SECOND Dataset](https://captain-whu.github.io/SCD/): Used for semantic change detection examples, mainly to demonstrate bi-temporal images, semantic segmentation results before and after change, and semantic change visualization.

The above data are used only for research experiments, method validation, and pre-labeling workflow demonstration. Please follow the usage terms and citation requirements of the original data providers when using the related data.

If you use Seg2Change-related models, code, or checkpoints in your research or project, please cite the original paper:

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
```
