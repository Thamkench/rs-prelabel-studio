# -*- coding: utf-8 -*-
"""
Seg2Change 两期 GeoTIFF 语义变化检测预标注脚本

功能：
1. 输入两期已经裁剪、重采样、对齐好的 GeoTIFF。
2. 按 512×512 patch 逐块推理。
3. 每个 patch 推理完成后，立即写入磁盘 GeoTIFF，避免整图结果占用大量内存。
4. 为兼容 seg_model_sam3.py 内部 Image.open(image_path) 的逻辑，每个 patch 会临时保存为 PNG。
5. 输出：
   - rasters/seg_A_label.tif
   - rasters/seg_B_label.tif
   - rasters/binary_change.tif
   - rasters/semantic_change_id.tif
   - rasters/semantic_change_color.tif
   - vectors/change_map.geojson
   - vectors/semantic_change.geojson
   - vectors/transition_legend.csv

说明：
- change_map.geojson：只记录变化区域，不记录前后语义。
- semantic_change.geojson：记录 from_cls / to_cls / trans_name。
- CHANGE_HEAD_CKPT 是推理所需的 change head 权重，不是结果保存路径，不能删。
- 临时 PNG 是无损压缩，正常不会引入 JPEG 那种压缩伪影。
"""

import os

# 必须在 import torch 前设置
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

import csv
import json
import colorsys
from contextlib import ExitStack
from typing import Dict, Any, Optional, Tuple

import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from rasterio import band as rio_band

from shapely.geometry import shape as shapely_shape
from shapely.geometry import mapping as shapely_mapping

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
from mmseg.structures import SegDataSample

from model.backbone.dinov2 import DINOv2
from model.ovcd.change_head_fdr_dino import CHead_FPN_FDR as CHead
from seg_model_sam3 import SegEarthOV3Segmentation


# ============================================================
# 1. 路径配置
# ============================================================

IMAGE_A_PATH = "/home/wxp/dataDisksda1/Ricardo/dataset/rs_cd/内蒙古/丰镇对齐结果/time1_common.tif"
IMAGE_B_PATH = "/home/wxp/dataDisksda1/Ricardo/dataset/rs_cd/内蒙古/丰镇对齐结果/time2_common.tif"

OUTPUT_DIR = "./outputs/seg2change_fengzhen_prelabel"
TEMP_PATCH_DIR = os.path.join(OUTPUT_DIR, "_tmp_patch_images")

# 调试时可以改成 True，这样会保留每个 patch 的临时 PNG。
# 正常跑大图建议 False，避免产生大量临时图片。
KEEP_TEMP_PATCHES = False

CLASSNAME_PATH = "./configs/semantic_change_ZT6cls.txt"

# 注意：这是 change head 的权重路径，不是推理结果保存路径。
# 如果没有它，就不能跑当前 Seg2Change 的二值变化检测头。
CHANGE_HEAD_CKPT = "./weights/cach/best.pth"

DINO_SMALL_CKPT = "./weights/dinov2/dinov2_vits14_pretrain.pth"
DINO_BASE_CKPT = "./weights/dinov2/dinov2_vitb14_pretrain.pth"


# ============================================================
# 2. 推理配置
# ============================================================

DEVICE = torch.device("cuda")

DINO_SIZE = 504
OUT_SIZE = 512

PATCH_SIZE = 512
STRIDE = 512

# 第一版先使用无重叠滑窗，保证拼接和矢量化逻辑简单稳定。
# 如果后续想减少 patch 边界效应，再改成 overlap + 概率融合。
if STRIDE != PATCH_SIZE:
    raise ValueError("当前脚本版本要求 STRIDE == PATCH_SIZE。")

SLIDE_STRIDE = 512
SLIDE_CROP = 512

PROB_THD = 0.10
ENCODER_SIZE = "base"  # small / base
DINO_FT = "frozen"
NCLASS = 2

DEBUG = False


# ============================================================
# 3. 后处理与矢量化配置
# ============================================================

SAVE_VECTOR = True

MIN_AREA_PX_CHANGE = 100
MIN_AREA_PX_SEMANTIC = 100

CONNECTIVITY = 8

# 0 表示不简化；如果 GeoJSON 太大，ArcGIS 打开很慢，可以改成 0.5 或 1.0。
SIMPLIFY_TOLERANCE_PX = 0.0

# RGB 读取方式：
# auto 会自动判断 uint8 / 0-1 / uint16，并对 uint16 做 2%-98% 分位数拉伸。
RGB_SCALE_MODE = "auto"


# ============================================================
# 4. 类别配置
# ============================================================

CLASS_LINES = [
    "background",
    "water,river,lake,pond,reservoir",
    "forest,woodland,tree,trees",
    "low vegetation,grass,shrub,meadow,cropland",
    "bare land,bareland,barren,soil,sand,ground",
    "impervious surface,road,pavement,concrete,asphalt,hardscape",
    "building,roof,house",
]

CLASS_NAMES = [
    "background",
    "water",
    "forest",
    "low_vegetation",
    "bare_land",
    "impervious_surface",
    "building",
]

CLASS_COLORS = np.array(
    [
        [0, 0, 0],
        [60, 150, 255],
        [34, 139, 34],
        [170, 220, 110],
        [210, 190, 140],
        [140, 140, 140],
        [230, 85, 60],
    ],
    dtype=np.uint8,
)

TRANSFORMS = transforms.Compose([transforms.ToTensor()])

INTERMEDIATE_LAYER_IDX = {
    "small": [2, 5, 8, 11],
    "base": [2, 5, 8, 11],
    "large": [4, 11, 17, 23],
    "giant": [9, 19, 29, 39],
}


# ============================================================
# 5. 基础工具函数
# ============================================================

def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "rasters"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "vectors"), exist_ok=True)
    os.makedirs(TEMP_PATCH_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(CLASSNAME_PATH), exist_ok=True)


def write_classname_file() -> None:
    with open(CLASSNAME_PATH, "w", encoding="utf-8") as f:
        for idx, line in enumerate(CLASS_LINES):
            if idx:
                f.write("\n")
            f.write(line)


def check_file_exists(path: str, name: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{name} 不存在：{path}")


def check_same_grid(src_a, src_b) -> None:
    if src_a.width != src_b.width or src_a.height != src_b.height:
        raise ValueError(
            f"两期影像尺寸不一致：A=({src_a.width}, {src_a.height}), "
            f"B=({src_b.width}, {src_b.height})"
        )

    if src_a.crs != src_b.crs:
        raise ValueError(f"两期影像 CRS 不一致：A={src_a.crs}, B={src_b.crs}")

    if not np.allclose(tuple(src_a.transform), tuple(src_b.transform), rtol=0, atol=1e-9):
        raise ValueError(
            "两期影像 transform 不一致。请确认已经裁剪、重采样到完全相同网格。"
        )


def rgb_to_hex(rgb: np.ndarray) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def to_uint8_rgb(arr_bhw: np.ndarray) -> np.ndarray:
    """
    rasterio 读出的 [B,H,W] 转为 RGB uint8 [H,W,3]。
    默认使用前 3 个波段作为 RGB。
    """
    if arr_bhw.ndim != 3:
        raise ValueError(f"输入数组维度错误，应为 [B,H,W]，当前为 {arr_bhw.shape}")

    if arr_bhw.shape[0] == 1:
        arr_bhw = np.repeat(arr_bhw, 3, axis=0)
    elif arr_bhw.shape[0] >= 3:
        arr_bhw = arr_bhw[:3]
    else:
        raise ValueError(f"波段数不足：{arr_bhw.shape[0]}")

    arr = np.transpose(arr_bhw, (1, 2, 0))

    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)

    if RGB_SCALE_MODE == "auto":
        finite = np.isfinite(arr)
        if not finite.any():
            return np.zeros(arr.shape, dtype=np.uint8)

        v_min = float(np.nanmin(arr))
        v_max = float(np.nanmax(arr))

        if v_min >= 0 and v_max <= 1.5:
            return np.clip(arr * 255.0, 0, 255).astype(np.uint8)

        if v_min >= 0 and v_max <= 255:
            return np.clip(arr, 0, 255).astype(np.uint8)

        out = np.zeros_like(arr, dtype=np.float32)

        for c in range(3):
            band = arr[..., c]
            valid = np.isfinite(band)

            if not valid.any():
                continue

            low, high = np.percentile(band[valid], [2, 98])

            if high <= low:
                out[..., c] = 0
            else:
                out[..., c] = (band - low) / (high - low) * 255.0

        return np.clip(out, 0, 255).astype(np.uint8)

    raise ValueError(f"Unsupported RGB_SCALE_MODE: {RGB_SCALE_MODE}")


def read_patch_rgb(src, row: int, col: int) -> Tuple[np.ndarray, int, int]:
    """
    读取 512×512 patch。
    边缘不足 512 的位置使用 boundless=True 自动补 0。
    """
    valid_h = min(PATCH_SIZE, src.height - row)
    valid_w = min(PATCH_SIZE, src.width - col)

    indexes = list(range(1, min(src.count, 3) + 1))

    patch = src.read(
        indexes=indexes,
        window=Window(col, row, PATCH_SIZE, PATCH_SIZE),
        boundless=True,
        fill_value=0,
    )

    patch_rgb = to_uint8_rgb(patch)

    return patch_rgb, valid_h, valid_w


def save_temp_patch_image(image_rgb: np.ndarray, prefix: str, row: int, col: int) -> str:
    """
    SegEarthOV3Segmentation.predict 内部会 Image.open(img_path)，
    所以这里必须把当前 patch 临时保存成真实图片文件。

    PNG 是无损格式，不会像 JPEG 那样引入压缩伪影。
    """
    temp_path = os.path.join(TEMP_PATCH_DIR, f"{prefix}_r{row}_c{col}.png")
    Image.fromarray(image_rgb.astype(np.uint8)).save(temp_path)
    return temp_path


def image_to_tensor(image_rgb: np.ndarray, target_size: int) -> torch.Tensor:
    image = Image.fromarray(image_rgb).convert("RGB")
    image = image.resize((target_size, target_size), Image.BILINEAR)
    tensor = TRANSFORMS(image).unsqueeze(0).to(DEVICE)
    return tensor


def resize_label_map(label_map: torch.Tensor, out_size: int = OUT_SIZE) -> torch.Tensor:
    if label_map.dim() == 4:
        label_map = label_map.squeeze(0).squeeze(0)
    elif label_map.dim() == 3:
        label_map = label_map.squeeze(0)

    if tuple(label_map.shape[-2:]) == (out_size, out_size):
        return label_map.long()

    label_map = label_map.unsqueeze(0).unsqueeze(0).float()
    label_map = F.interpolate(label_map, size=(out_size, out_size), mode="nearest")
    return label_map.squeeze(0).squeeze(0).long()


def resize_bool_mask(mask: torch.Tensor, target_size: Tuple[int, int]) -> torch.Tensor:
    if tuple(mask.shape[-2:]) == tuple(target_size):
        return mask.bool()

    mask = F.interpolate(mask.float(), size=target_size, mode="nearest")
    return mask.bool()


# ============================================================
# 6. 模型构建
# ============================================================

def build_dino_set_finetune(dino, dino_ft: str):
    for name, params in dino.named_parameters():
        if dino_ft == "attention":
            if "attn.qkv.weight" in name or "pos_embed" in name:
                params.requires_grad = True
            else:
                params.requires_grad = False
        elif dino_ft == "full":
            params.requires_grad = True
        else:
            params.requires_grad = False
    return dino


def build_dino_backbone():
    if ENCODER_SIZE == "small":
        check_file_exists(DINO_SMALL_CKPT, "DINO small 权重")
        state_dict = torch.load(DINO_SMALL_CKPT, weights_only=False)
        dino_dim = 384
    elif ENCODER_SIZE == "base":
        check_file_exists(DINO_BASE_CKPT, "DINO base 权重")
        state_dict = torch.load(DINO_BASE_CKPT, weights_only=False)
        dino_dim = 768
    else:
        raise ValueError(f"Unsupported ENCODER_SIZE: {ENCODER_SIZE}")

    backbone = DINOv2(model_name=ENCODER_SIZE).cuda()
    backbone.load_state_dict(state_dict)
    backbone = build_dino_set_finetune(backbone, DINO_FT)
    backbone.eval()

    return backbone, dino_dim


def build_change_head(dino_dim: int):
    check_file_exists(CHANGE_HEAD_CKPT, "Seg2Change change head 权重")

    change_head = CHead(
        in_channels=dino_dim,
        hidden_dim=64,
        nclass=NCLASS,
    ).cuda()

    checkpoint = torch.load(CHANGE_HEAD_CKPT, weights_only=False)
    change_head.load_state_dict(checkpoint)
    change_head.eval()

    return change_head


def build_seg_model():
    return SegEarthOV3Segmentation(
        type="SegEarthOV3Segmentation",
        model_type="SAM3",
        classname_path=CLASSNAME_PATH,
        prob_thd=PROB_THD,
        confidence_threshold=0.1,
        slide_stride=SLIDE_STRIDE,
        slide_crop=SLIDE_CROP,
        use_vfm=False,
        version="segearth-ov3",
        device=DEVICE,
    )


def get_img_feature_dinov2(backbone, encoder_size: str, img_tensor: torch.Tensor):
    return backbone.get_intermediate_layers(
        img_tensor,
        INTERMEDIATE_LAYER_IDX[encoder_size],
    )


# ============================================================
# 7. 单 patch 推理
# ============================================================

def build_data_sample(img_path: str, img_tensor: torch.Tensor):
    data_sample = SegDataSample()
    data_sample.set_metainfo(
        {
            "img_path": img_path,
            "ori_shape": img_tensor.shape[1:],
        }
    )
    return data_sample


def run_segmentation_on_patch(seg_model, img_tensor: torch.Tensor, patch_img_path: str):
    data_sample = build_data_sample(patch_img_path, img_tensor)

    with torch.no_grad():
        _seg_logits, seg_pred, _, _ = seg_model.predict(
            img_tensor,
            data_samples=[data_sample],
        )

    if seg_pred.dim() == 3:
        seg_pred = seg_pred.squeeze(0)

    seg_pred = resize_label_map(seg_pred, OUT_SIZE)

    return seg_pred


def get_class_masks(seg_pred: torch.Tensor) -> Dict[int, torch.Tensor]:
    masks = {}
    for class_idx in range(1, len(CLASS_NAMES)):
        masks[class_idx] = (seg_pred == class_idx).unsqueeze(0).bool()
    return masks


def infer_binary_change_on_patch(
    change_head,
    backbone_dino,
    img_a_tensor: torch.Tensor,
    img_b_tensor: torch.Tensor,
    seg_pred_a: torch.Tensor,
    seg_pred_b: torch.Tensor,
):
    sam_enc_feats_a = get_img_feature_dinov2(backbone_dino, ENCODER_SIZE, img_a_tensor)
    sam_enc_feats_b = get_img_feature_dinov2(backbone_dino, ENCODER_SIZE, img_b_tensor)

    with torch.no_grad():
        output, _, _, _, _, _ = change_head(sam_enc_feats_a, sam_enc_feats_b)

        output = F.interpolate(
            output,
            size=(OUT_SIZE, OUT_SIZE),
            mode="bilinear",
            align_corners=True,
        )

    pred = torch.argmax(output, dim=1, keepdim=True)

    class_masks_a = get_class_masks(seg_pred_a)
    class_masks_b = get_class_masks(seg_pred_b)

    pred_mask_a = torch.zeros_like(pred, dtype=torch.bool)
    pred_mask_b = torch.zeros_like(pred, dtype=torch.bool)

    target_size = pred.shape[-2:]

    for class_idx in range(1, len(CLASS_NAMES)):
        mask_a = class_masks_a[class_idx].unsqueeze(1).to(DEVICE)
        mask_b = class_masks_b[class_idx].unsqueeze(1).to(DEVICE)

        mask_a = resize_bool_mask(mask_a, target_size)
        mask_b = resize_bool_mask(mask_b, target_size)

        pred_mask_a |= mask_a
        pred_mask_b |= mask_b

    pred_a = pred.bool() & pred_mask_a
    pred_b = pred.bool() & pred_mask_b
    pred = ((pred_a | pred_b) > 0).to(torch.uint8)

    return pred.squeeze(0).squeeze(0)


def build_transition_table():
    transition_to_id = {}
    transition_to_color = {}
    transition_desc = {}
    transition_id = 1

    valid_class_count = len(CLASS_NAMES) - 1
    total = valid_class_count * (valid_class_count - 1)

    for src in range(1, len(CLASS_NAMES)):
        for dst in range(1, len(CLASS_NAMES)):
            if src == dst:
                continue

            hue = (transition_id - 1) / max(total, 1)
            r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)

            transition_to_id[(src, dst)] = transition_id
            transition_to_color[(src, dst)] = np.array(
                [int(r * 255), int(g * 255), int(b * 255)],
                dtype=np.uint8,
            )
            transition_desc[transition_id] = f"{CLASS_NAMES[src]} -> {CLASS_NAMES[dst]}"
            transition_id += 1

    return transition_to_id, transition_to_color, transition_desc


def build_semantic_change_id_np(
    seg_a_np: np.ndarray,
    seg_b_np: np.ndarray,
    binary_np: np.ndarray,
) -> np.ndarray:
    transition_to_id, _, _ = build_transition_table()

    binary_bool = binary_np.astype(bool)

    valid_semantic = (
        (seg_a_np > 0)
        & (seg_b_np > 0)
        & (seg_a_np != seg_b_np)
        & binary_bool
    )

    transition_id_map = np.zeros_like(seg_a_np, dtype=np.uint8)

    for (src, dst), tid in transition_to_id.items():
        mask = valid_semantic & (seg_a_np == src) & (seg_b_np == dst)
        transition_id_map[mask] = tid

    return transition_id_map


def process_patch(
    seg_model,
    backbone_dino,
    change_head,
    patch_a_rgb: np.ndarray,
    patch_b_rgb: np.ndarray,
    row: int,
    col: int,
):
    img_a_tensor = image_to_tensor(patch_a_rgb, DINO_SIZE)
    img_b_tensor = image_to_tensor(patch_b_rgb, DINO_SIZE)

    patch_a_path = save_temp_patch_image(
        image_rgb=patch_a_rgb,
        prefix="patch_A",
        row=row,
        col=col,
    )

    patch_b_path = save_temp_patch_image(
        image_rgb=patch_b_rgb,
        prefix="patch_B",
        row=row,
        col=col,
    )

    try:
        seg_pred_a = run_segmentation_on_patch(
            seg_model=seg_model,
            img_tensor=img_a_tensor,
            patch_img_path=patch_a_path,
        )

        seg_pred_b = run_segmentation_on_patch(
            seg_model=seg_model,
            img_tensor=img_b_tensor,
            patch_img_path=patch_b_path,
        )

        binary_change = infer_binary_change_on_patch(
            change_head=change_head,
            backbone_dino=backbone_dino,
            img_a_tensor=img_a_tensor,
            img_b_tensor=img_b_tensor,
            seg_pred_a=seg_pred_a,
            seg_pred_b=seg_pred_b,
        )

        seg_a_np = seg_pred_a.detach().cpu().numpy().astype(np.uint8)
        seg_b_np = seg_pred_b.detach().cpu().numpy().astype(np.uint8)
        binary_np = binary_change.detach().cpu().numpy().astype(np.uint8)

        transition_id_np = build_semantic_change_id_np(
            seg_a_np=seg_a_np,
            seg_b_np=seg_b_np,
            binary_np=binary_np,
        )

        return seg_a_np, seg_b_np, binary_np, transition_id_np

    finally:
        if not KEEP_TEMP_PATCHES:
            for path in [patch_a_path, patch_b_path]:
                try:
                    if os.path.exists(path):
                        os.remove(path)
                except Exception:
                    pass


# ============================================================
# 8. 边推理边写入 GeoTIFF
# ============================================================

def build_single_band_profile(src, dtype="uint8", nodata=0):
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        height=src.height,
        width=src.width,
        count=1,
        dtype=dtype,
        crs=src.crs,
        transform=src.transform,
        compress="lzw",
        nodata=nodata,
        BIGTIFF="IF_SAFER",
    )
    return profile


def build_rgb_profile(src, nodata=0):
    profile = src.profile.copy()
    profile.update(
        driver="GTiff",
        height=src.height,
        width=src.width,
        count=3,
        dtype="uint8",
        crs=src.crs,
        transform=src.transform,
        compress="lzw",
        nodata=nodata,
        BIGTIFF="IF_SAFER",
    )
    return profile


def get_output_raster_paths():
    raster_dir = os.path.join(OUTPUT_DIR, "rasters")
    os.makedirs(raster_dir, exist_ok=True)

    return {
        "seg_a": os.path.join(raster_dir, "seg_A_label.tif"),
        "seg_b": os.path.join(raster_dir, "seg_B_label.tif"),
        "binary": os.path.join(raster_dir, "binary_change.tif"),
        "transition": os.path.join(raster_dir, "semantic_change_id.tif"),
        "transition_color": os.path.join(raster_dir, "semantic_change_color.tif"),
    }


def build_semantic_color_chw(transition_id_map: np.ndarray) -> np.ndarray:
    transition_to_id, transition_to_color, _ = build_transition_table()

    h, w = transition_id_map.shape
    rgb = np.zeros((3, h, w), dtype=np.uint8)

    for pair, tid in transition_to_id.items():
        color = transition_to_color[pair]
        mask = transition_id_map == tid

        rgb[0][mask] = color[0]
        rgb[1][mask] = color[1]
        rgb[2][mask] = color[2]

    return rgb


def write_patch_outputs(
    dst_seg_a,
    dst_seg_b,
    dst_binary,
    dst_transition,
    dst_transition_color,
    row: int,
    col: int,
    valid_h: int,
    valid_w: int,
    seg_a_np: np.ndarray,
    seg_b_np: np.ndarray,
    binary_np: np.ndarray,
    transition_np: np.ndarray,
):
    window = Window(col, row, valid_w, valid_h)

    seg_a_crop = seg_a_np[:valid_h, :valid_w].astype(np.uint8)
    seg_b_crop = seg_b_np[:valid_h, :valid_w].astype(np.uint8)
    binary_crop = binary_np[:valid_h, :valid_w].astype(np.uint8)
    transition_crop = transition_np[:valid_h, :valid_w].astype(np.uint8)

    transition_color_crop = build_semantic_color_chw(transition_crop)

    dst_seg_a.write(seg_a_crop, 1, window=window)
    dst_seg_b.write(seg_b_crop, 1, window=window)
    dst_binary.write(binary_crop, 1, window=window)
    dst_transition.write(transition_crop, 1, window=window)
    dst_transition_color.write(transition_color_crop, window=window)


# ============================================================
# 9. 从输出 GeoTIFF 生成 GeoJSON
# ============================================================

def get_pixel_area_from_transform(transform) -> float:
    return abs(transform.a * transform.e - transform.b * transform.d)


def get_simplify_tolerance(transform) -> float:
    if SIMPLIFY_TOLERANCE_PX is None or SIMPLIFY_TOLERANCE_PX <= 0:
        return 0.0

    px_size_x = abs(transform.a)
    px_size_y = abs(transform.e)
    px_size = max(px_size_x, px_size_y)

    return float(SIMPLIFY_TOLERANCE_PX) * float(px_size)


def build_geojson_feature(geom, properties: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "type": "Feature",
        "geometry": shapely_mapping(geom),
        "properties": properties,
    }


def clean_geometry(geom, simplify_tol: float):
    if geom.is_empty:
        return None

    if not geom.is_valid:
        geom = geom.buffer(0)

    if geom.is_empty:
        return None

    if simplify_tol > 0:
        geom = geom.simplify(simplify_tol, preserve_topology=True)

    if geom.is_empty:
        return None

    if not geom.is_valid:
        geom = geom.buffer(0)

    if geom.is_empty:
        return None

    return geom


def write_geojson_stream(
    out_path: str,
    crs_name: Optional[str],
    feature_iter,
) -> int:
    count = 0

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{\n")
        f.write('  "type": "FeatureCollection",\n')

        # GeoJSON 标准默认 WGS84，crs 字段属于旧规范。
        # 为了 ArcGIS/QGIS 尽量识别原始投影，这里保留。
        if crs_name:
            f.write('  "crs": ')
            json.dump(
                {
                    "type": "name",
                    "properties": {
                        "name": crs_name,
                    },
                },
                f,
                ensure_ascii=False,
            )
            f.write(",\n")

        f.write('  "features": [\n')

        first = True
        for feature in feature_iter:
            if not first:
                f.write(",\n")
            json.dump(feature, f, ensure_ascii=False)
            first = False
            count += 1

        f.write("\n  ]\n")
        f.write("}\n")

    return count


def iter_binary_change_features(binary_tif_path: str):
    feature_id = 1

    with rasterio.open(binary_tif_path) as src:
        transform = src.transform
        crs = src.crs
        pixel_area = get_pixel_area_from_transform(transform)
        simplify_tol = get_simplify_tolerance(transform)

        shape_iter = rasterio_shapes(
            rio_band(src, 1),
            transform=transform,
            connectivity=CONNECTIVITY,
        )

        for geom_dict, value in tqdm(
            shape_iter,
            desc="Polygonize binary_change",
            unit="poly",
            dynamic_ncols=True,
        ):
            value = int(value)

            if value != 1:
                continue

            geom = shapely_shape(geom_dict)
            geom = clean_geometry(geom, simplify_tol)
            if geom is None:
                continue

            area_px = int(round(geom.area / pixel_area)) if pixel_area > 0 else 0
            if area_px < MIN_AREA_PX_CHANGE:
                continue

            area_m2 = float(geom.area) if crs is not None and crs.is_projected else None

            props = {
                "id": int(feature_id),
                "type": "change",
                "area_px": int(area_px),
                "area_m2": round(area_m2, 3) if area_m2 is not None else None,
                "source": "seg2change_binary",
                "review": "unreviewed",
            }

            yield build_geojson_feature(geom, props)
            feature_id += 1


def iter_semantic_change_features(transition_tif_path: str):
    feature_id = 1

    transition_to_id, transition_to_color, transition_desc = build_transition_table()
    id_to_transition = {tid: pair for pair, tid in transition_to_id.items()}

    with rasterio.open(transition_tif_path) as src:
        transform = src.transform
        crs = src.crs
        pixel_area = get_pixel_area_from_transform(transform)
        simplify_tol = get_simplify_tolerance(transform)

        shape_iter = rasterio_shapes(
            rio_band(src, 1),
            transform=transform,
            connectivity=CONNECTIVITY,
        )

        for geom_dict, value in tqdm(
            shape_iter,
            desc="Polygonize semantic_change",
            unit="poly",
            dynamic_ncols=True,
        ):
            tid = int(value)

            if tid <= 0:
                continue

            if tid not in id_to_transition:
                continue

            src_cls_id, dst_cls_id = id_to_transition[tid]

            geom = shapely_shape(geom_dict)
            geom = clean_geometry(geom, simplify_tol)
            if geom is None:
                continue

            area_px = int(round(geom.area / pixel_area)) if pixel_area > 0 else 0
            if area_px < MIN_AREA_PX_SEMANTIC:
                continue

            area_m2 = float(geom.area) if crs is not None and crs.is_projected else None

            src_name = CLASS_NAMES[src_cls_id]
            dst_name = CLASS_NAMES[dst_cls_id]
            trans_name = transition_desc[tid]
            color_hex = rgb_to_hex(transition_to_color[(src_cls_id, dst_cls_id)])

            props = {
                "id": int(feature_id),
                "from_id": int(src_cls_id),
                "from_cls": src_name,
                "to_id": int(dst_cls_id),
                "to_cls": dst_name,
                "trans_id": int(tid),
                "trans_name": trans_name,
                "color_hex": color_hex,
                "area_px": int(area_px),
                "area_m2": round(area_m2, 3) if area_m2 is not None else None,
                "source": "seg2change_semantic",
                "review": "unreviewed",
            }

            yield build_geojson_feature(geom, props)
            feature_id += 1


def export_change_map_geojson_from_tif(binary_tif_path: str):
    with rasterio.open(binary_tif_path) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None

    out_path = os.path.join(OUTPUT_DIR, "vectors", "change_map.geojson")

    count = write_geojson_stream(
        out_path=out_path,
        crs_name=crs_name,
        feature_iter=iter_binary_change_features(binary_tif_path),
    )

    print(f"[Vector] saved: {out_path}")
    print(f"[Vector] change_map polygon count: {count}")


def export_semantic_change_geojson_from_tif(transition_tif_path: str):
    with rasterio.open(transition_tif_path) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None

    out_path = os.path.join(OUTPUT_DIR, "vectors", "semantic_change.geojson")

    count = write_geojson_stream(
        out_path=out_path,
        crs_name=crs_name,
        feature_iter=iter_semantic_change_features(transition_tif_path),
    )

    print(f"[Vector] saved: {out_path}")
    print(f"[Vector] semantic_change polygon count: {count}")


def write_transition_legend_csv():
    transition_to_id, transition_to_color, transition_desc = build_transition_table()

    out_path = os.path.join(OUTPUT_DIR, "vectors", "transition_legend.csv")

    rows = []

    for (src, dst), tid in sorted(transition_to_id.items(), key=lambda item: item[1]):
        rows.append(
            {
                "trans_id": int(tid),
                "from_id": int(src),
                "from_cls": CLASS_NAMES[src],
                "to_id": int(dst),
                "to_cls": CLASS_NAMES[dst],
                "trans_name": transition_desc[tid],
                "color_hex": rgb_to_hex(transition_to_color[(src, dst)]),
            }
        )

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "trans_id",
                "from_id",
                "from_cls",
                "to_id",
                "to_cls",
                "trans_name",
                "color_hex",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"[Vector] saved: {out_path}")


def export_all_vectors_from_tifs(output_paths: Dict[str, str]):
    os.makedirs(os.path.join(OUTPUT_DIR, "vectors"), exist_ok=True)

    export_change_map_geojson_from_tif(output_paths["binary"])
    export_semantic_change_geojson_from_tif(output_paths["transition"])
    write_transition_legend_csv()


# ============================================================
# 10. 主流程
# ============================================================

def main():
    check_file_exists(IMAGE_A_PATH, "A期影像")
    check_file_exists(IMAGE_B_PATH, "B期影像")
    check_file_exists(CHANGE_HEAD_CKPT, "Seg2Change change head 权重")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this script.")

    ensure_dirs()
    write_classname_file()

    print("[Init] Building models...")
    seg_model = build_seg_model()
    backbone_dino, dino_dim = build_dino_backbone()
    change_head = build_change_head(dino_dim)

    output_paths = get_output_raster_paths()

    with rasterio.open(IMAGE_A_PATH) as src_a, rasterio.open(IMAGE_B_PATH) as src_b:
        check_same_grid(src_a, src_b)

        height = src_a.height
        width = src_a.width

        print(f"[Raster] A: {IMAGE_A_PATH}")
        print(f"[Raster] B: {IMAGE_B_PATH}")
        print(f"[Raster] size: width={width}, height={height}")
        print(f"[Raster] bands: A={src_a.count}, B={src_b.count}")
        print(f"[Raster] crs: {src_a.crs}")
        print(f"[Raster] transform: {src_a.transform}")
        print(f"[Raster] patch_size={PATCH_SIZE}, stride={STRIDE}")

        rows = list(range(0, height, STRIDE))
        cols = list(range(0, width, STRIDE))
        total_patches = len(rows) * len(cols)

        single_profile = build_single_band_profile(src_a, dtype="uint8", nodata=0)
        rgb_profile = build_rgb_profile(src_a, nodata=0)

        print("[Output] Creating output GeoTIFF files...")

        with ExitStack() as stack:
            dst_seg_a = stack.enter_context(
                rasterio.open(output_paths["seg_a"], "w", **single_profile)
            )
            dst_seg_b = stack.enter_context(
                rasterio.open(output_paths["seg_b"], "w", **single_profile)
            )
            dst_binary = stack.enter_context(
                rasterio.open(output_paths["binary"], "w", **single_profile)
            )
            dst_transition = stack.enter_context(
                rasterio.open(output_paths["transition"], "w", **single_profile)
            )
            dst_transition_color = stack.enter_context(
                rasterio.open(output_paths["transition_color"], "w", **rgb_profile)
            )

            pbar = tqdm(
                total=total_patches,
                desc="Seg2Change inference",
                unit="patch",
                dynamic_ncols=True,
            )

            for row in rows:
                for col in cols:
                    patch_a_rgb, valid_h, valid_w = read_patch_rgb(src_a, row, col)
                    patch_b_rgb, valid_h_b, valid_w_b = read_patch_rgb(src_b, row, col)

                    if valid_h != valid_h_b or valid_w != valid_w_b:
                        raise RuntimeError(
                            f"A/B patch 有效尺寸不一致："
                            f"A=({valid_h},{valid_w}), B=({valid_h_b},{valid_w_b})"
                        )

                    pbar.set_postfix(
                        {
                            "row": row,
                            "col": col,
                            "valid": f"{valid_h}x{valid_w}",
                        }
                    )

                    seg_a_np, seg_b_np, binary_np, transition_np = process_patch(
                        seg_model=seg_model,
                        backbone_dino=backbone_dino,
                        change_head=change_head,
                        patch_a_rgb=patch_a_rgb,
                        patch_b_rgb=patch_b_rgb,
                        row=row,
                        col=col,
                    )

                    write_patch_outputs(
                        dst_seg_a=dst_seg_a,
                        dst_seg_b=dst_seg_b,
                        dst_binary=dst_binary,
                        dst_transition=dst_transition,
                        dst_transition_color=dst_transition_color,
                        row=row,
                        col=col,
                        valid_h=valid_h,
                        valid_w=valid_w,
                        seg_a_np=seg_a_np,
                        seg_b_np=seg_b_np,
                        binary_np=binary_np,
                        transition_np=transition_np,
                    )

                    torch.cuda.empty_cache()
                    pbar.update(1)

            pbar.close()

        print("[Raster] Finished writing GeoTIFF outputs.")
        print(f"[Raster] seg_A_label: {output_paths['seg_a']}")
        print(f"[Raster] seg_B_label: {output_paths['seg_b']}")
        print(f"[Raster] binary_change: {output_paths['binary']}")
        print(f"[Raster] semantic_change_id: {output_paths['transition']}")
        print(f"[Raster] semantic_change_color: {output_paths['transition_color']}")

    if SAVE_VECTOR:
        print("[Vector] Exporting GeoJSON from output GeoTIFFs...")
        export_all_vectors_from_tifs(output_paths)

    print(f"[Done] Results saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
