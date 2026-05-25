from __future__ import annotations

import colorsys
import csv
import json
import sys
from contextlib import ExitStack
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import rasterio
from PIL import Image
from rasterio import band as rio_band
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import mapping as shapely_mapping
from shapely.geometry import shape as shapely_shape
from torchvision import transforms
from tqdm import tqdm

from backend.services.alignment import align_to_reference
from backend.services.raster_preview import build_raster_preview

REPO_ROOT = Path(__file__).resolve().parents[3]
SEG2CHANGE_ROOT = REPO_ROOT / "seg2change"

if str(SEG2CHANGE_ROOT) not in sys.path:
    sys.path.insert(0, str(SEG2CHANGE_ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from mmseg.structures import SegDataSample  # noqa: E402
from model.backbone.dinov2 import DINOv2  # noqa: E402
from model.ovcd.change_head_fdr_dino import CHead_FPN_FDR as CHead  # noqa: E402
from seg_model_sam3 import SegEarthOV3Segmentation  # noqa: E402


TRANSFORMS = transforms.Compose([transforms.ToTensor()])
INTERMEDIATE_LAYER_IDX = {
    "small": [2, 5, 8, 11],
    "base": [2, 5, 8, 11],
    "large": [4, 11, 17, 23],
    "giant": [9, 19, 29, 39],
}


@contextmanager
def pushd(path: Path):
    import os

    prev = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev)


@dataclass
class SemanticClass:
    name: str
    display_name: str
    color: str
    prompts: List[str]


@dataclass
class SemanticChangePipelineConfig:
    image_a_path: str
    image_b_path: str
    output_dir: str
    classname_path: str
    manifest_path: str
    change_head_ckpt: str
    dino_small_ckpt: str
    dino_base_ckpt: str
    device: str = "cuda"
    dino_size: int = 504
    out_size: int = 512
    patch_size: int = 512
    overlap_px: int = 0
    stride: int = 512
    slide_stride: int = 512
    slide_crop: int = 512
    prob_thd: float = 0.10
    encoder_size: str = "base"
    dino_ft: str = "frozen"
    nclass: int = 2
    save_vector: bool = True
    save_tiles: bool = False
    min_area_px_change: int = 100
    min_area_px_semantic: int = 100
    connectivity: int = 8
    simplify_tolerance_px: float = 0.0
    rgb_scale_mode: str = "auto"
    keep_temp_patches: bool = False
    alignment_enabled: bool = False
    reference_image: Optional[str] = None
    resampling_method: str = "bilinear"

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def temp_patch_dir(self) -> Path:
        return self.output_path / "_tmp_patch_images"


def load_pipeline_config(config_path: str) -> SemanticChangePipelineConfig:
    data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    return SemanticChangePipelineConfig(**data)


def load_runtime_manifest(manifest_path: str) -> Tuple[List[str], List[np.ndarray], List[SemanticClass]]:
    payload = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    class_names = payload["class_names_with_background"]
    classes = [
        SemanticClass(
            name=item["name"],
            display_name=item["display_name"],
            color=item["color"],
            prompts=list(item["prompts"]),
        )
        for item in payload["classes"]
    ]

    colors = [np.array([0, 0, 0], dtype=np.uint8)]
    for item in payload["classes"]:
        colors.append(_hex_to_rgb(item["color"]))
    return class_names, colors, classes


def _hex_to_rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    if len(color) != 6:
        raise ValueError(f"Invalid color: {color}")
    return np.array([int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)], dtype=np.uint8)


def ensure_dirs(config: SemanticChangePipelineConfig) -> None:
    config.output_path.mkdir(parents=True, exist_ok=True)
    (config.output_path / "rasters").mkdir(exist_ok=True)
    (config.output_path / "vectors").mkdir(exist_ok=True)
    config.temp_patch_dir.mkdir(exist_ok=True)
    if config.save_tiles:
        (config.output_path / "tiles" / "image_a").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "image_b").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "seg_a_color").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "seg_b_color").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "semantic_change_color").mkdir(parents=True, exist_ok=True)


def check_file_exists(path: str, name: str) -> None:
    if not Path(path).exists():
        raise FileNotFoundError(f"{name} 不存在: {path}")


def check_same_grid(src_a: rasterio.DatasetReader, src_b: rasterio.DatasetReader) -> None:
    if src_a.width != src_b.width or src_a.height != src_b.height:
        raise ValueError(
            f"两期影像尺寸不一致: A=({src_a.width}, {src_a.height}), B=({src_b.width}, {src_b.height})"
        )

    if src_a.crs != src_b.crs:
        raise ValueError(f"两期影像 CRS 不一致: A={src_a.crs}, B={src_b.crs}")

    if not np.allclose(tuple(src_a.transform), tuple(src_b.transform), rtol=0, atol=1e-9):
        raise ValueError("两期影像 transform 不一致，请先完成对齐与同网格转换。")


def to_uint8_rgb(arr_bhw: np.ndarray, rgb_scale_mode: str) -> np.ndarray:
    if arr_bhw.ndim != 3:
        raise ValueError(f"输入数组维度错误，应为 [B,H,W]，当前为 {arr_bhw.shape}")

    if arr_bhw.shape[0] == 1:
        arr_bhw = np.repeat(arr_bhw, 3, axis=0)
    elif arr_bhw.shape[0] >= 3:
        arr_bhw = arr_bhw[:3]
    else:
        raise ValueError(f"波段数不足: {arr_bhw.shape[0]}")

    arr = np.transpose(arr_bhw, (1, 2, 0))
    if arr.dtype == np.uint8:
        return arr

    arr = arr.astype(np.float32)
    if rgb_scale_mode != "auto":
        raise ValueError(f"Unsupported RGB_SCALE_MODE: {rgb_scale_mode}")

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
    for channel in range(3):
        band = arr[..., channel]
        valid = np.isfinite(band)
        if not valid.any():
            continue
        low, high = np.percentile(band[valid], [2, 98])
        if high <= low:
            out[..., channel] = 0
        else:
            out[..., channel] = (band - low) / (high - low) * 255.0

    return np.clip(out, 0, 255).astype(np.uint8)


def read_patch_rgb(
    src: rasterio.DatasetReader,
    row: int,
    col: int,
    patch_size: int,
    rgb_scale_mode: str,
) -> Tuple[np.ndarray, int, int]:
    valid_h = min(patch_size, src.height - row)
    valid_w = min(patch_size, src.width - col)
    indexes = list(range(1, min(src.count, 3) + 1))
    patch = src.read(
        indexes=indexes,
        window=Window(col, row, patch_size, patch_size),
        boundless=True,
        fill_value=0,
    )
    patch_rgb = to_uint8_rgb(patch, rgb_scale_mode)
    return patch_rgb, valid_h, valid_w


def save_temp_patch_image(config: SemanticChangePipelineConfig, image_rgb: np.ndarray, prefix: str, row: int, col: int) -> str:
    temp_path = config.temp_patch_dir / f"{prefix}_r{row}_c{col}.png"
    Image.fromarray(image_rgb.astype(np.uint8)).save(temp_path)
    return str(temp_path)


def image_to_tensor(image_rgb: np.ndarray, target_size: int, device: torch.device) -> torch.Tensor:
    image = Image.fromarray(image_rgb).convert("RGB")
    image = image.resize((target_size, target_size), Image.BILINEAR)
    return TRANSFORMS(image).unsqueeze(0).to(device)


def resize_label_map(label_map: torch.Tensor, out_size: int) -> torch.Tensor:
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
    return F.interpolate(mask.float(), size=target_size, mode="nearest").bool()


def build_dino_set_finetune(dino, dino_ft: str):
    for name, params in dino.named_parameters():
        if dino_ft == "attention":
            params.requires_grad = "attn.qkv.weight" in name or "pos_embed" in name
        elif dino_ft == "full":
            params.requires_grad = True
        else:
            params.requires_grad = False
    return dino


def build_dino_backbone(config: SemanticChangePipelineConfig, device: torch.device):
    dino_small_ckpt = str((REPO_ROOT / config.dino_small_ckpt).resolve()) if not Path(config.dino_small_ckpt).is_absolute() else config.dino_small_ckpt
    dino_base_ckpt = str((REPO_ROOT / config.dino_base_ckpt).resolve()) if not Path(config.dino_base_ckpt).is_absolute() else config.dino_base_ckpt

    if config.encoder_size == "small":
        check_file_exists(dino_small_ckpt, "DINO small 权重")
        state_dict = torch.load(dino_small_ckpt, map_location="cpu")
        dino_dim = 384
    elif config.encoder_size == "base":
        check_file_exists(dino_base_ckpt, "DINO base 权重")
        state_dict = torch.load(dino_base_ckpt, map_location="cpu")
        dino_dim = 768
    else:
        raise ValueError(f"Unsupported ENCODER_SIZE: {config.encoder_size}")

    backbone = DINOv2(model_name=config.encoder_size).to(device)
    backbone.load_state_dict(state_dict)
    backbone = build_dino_set_finetune(backbone, config.dino_ft)
    backbone.eval()
    return backbone, dino_dim


def build_change_head(config: SemanticChangePipelineConfig, dino_dim: int, device: torch.device):
    change_head_ckpt = str((REPO_ROOT / config.change_head_ckpt).resolve()) if not Path(config.change_head_ckpt).is_absolute() else config.change_head_ckpt
    check_file_exists(change_head_ckpt, "Seg2Change change head 权重")
    change_head = CHead(in_channels=dino_dim, hidden_dim=64, nclass=config.nclass).to(device)
    checkpoint = torch.load(change_head_ckpt, map_location="cpu")
    change_head.load_state_dict(checkpoint)
    change_head.eval()
    return change_head


def build_seg_model(config: SemanticChangePipelineConfig, device: torch.device):
    classname_path = str(Path(config.classname_path).resolve())
    with pushd(SEG2CHANGE_ROOT):
        return SegEarthOV3Segmentation(
            type="SegEarthOV3Segmentation",
            model_type="SAM3",
            classname_path=classname_path,
            prob_thd=config.prob_thd,
            confidence_threshold=0.1,
            slide_stride=config.slide_stride,
            slide_crop=config.slide_crop,
            use_vfm=False,
            version="segearth-ov3",
            device=device,
        )


def get_img_feature_dinov2(backbone, encoder_size: str, img_tensor: torch.Tensor):
    return backbone.get_intermediate_layers(img_tensor, INTERMEDIATE_LAYER_IDX[encoder_size])


def build_data_sample(img_path: str, img_tensor: torch.Tensor):
    data_sample = SegDataSample()
    data_sample.set_metainfo({"img_path": img_path, "ori_shape": img_tensor.shape[1:]})
    return data_sample


def run_segmentation_on_patch(seg_model, img_tensor: torch.Tensor, patch_img_path: str, out_size: int):
    data_sample = build_data_sample(patch_img_path, img_tensor)
    with torch.no_grad():
        _seg_logits, seg_pred, _, _ = seg_model.predict(img_tensor, data_samples=[data_sample])
    if seg_pred.dim() == 3:
        seg_pred = seg_pred.squeeze(0)
    return resize_label_map(seg_pred, out_size)


def get_class_masks(seg_pred: torch.Tensor, class_count: int) -> Dict[int, torch.Tensor]:
    return {class_idx: (seg_pred == class_idx).unsqueeze(0).bool() for class_idx in range(1, class_count)}


def infer_binary_change_on_patch(
    config: SemanticChangePipelineConfig,
    change_head,
    backbone_dino,
    img_a_tensor: torch.Tensor,
    img_b_tensor: torch.Tensor,
    seg_pred_a: torch.Tensor,
    seg_pred_b: torch.Tensor,
    class_count: int,
    device: torch.device,
    target_class_indices: Optional[List[int]] = None,
):
    sam_enc_feats_a = get_img_feature_dinov2(backbone_dino, config.encoder_size, img_a_tensor)
    sam_enc_feats_b = get_img_feature_dinov2(backbone_dino, config.encoder_size, img_b_tensor)

    with torch.no_grad():
        output, _, _, _, _, _ = change_head(sam_enc_feats_a, sam_enc_feats_b)
        output = F.interpolate(output, size=(config.out_size, config.out_size), mode="bilinear", align_corners=True)

    pred = torch.argmax(output, dim=1, keepdim=True)
    class_masks_a = get_class_masks(seg_pred_a, class_count)
    class_masks_b = get_class_masks(seg_pred_b, class_count)

    pred_mask_a = torch.zeros_like(pred, dtype=torch.bool)
    pred_mask_b = torch.zeros_like(pred, dtype=torch.bool)
    target_size = pred.shape[-2:]

    active_class_indices = target_class_indices if target_class_indices is not None else list(range(1, class_count))

    for class_idx in active_class_indices:
        mask_a = resize_bool_mask(class_masks_a[class_idx].unsqueeze(1).to(device), target_size)
        mask_b = resize_bool_mask(class_masks_b[class_idx].unsqueeze(1).to(device), target_size)
        pred_mask_a |= mask_a
        pred_mask_b |= mask_b

    pred_a = pred.bool() & pred_mask_a
    pred_b = pred.bool() & pred_mask_b
    return ((pred_a | pred_b) > 0).to(torch.uint8).squeeze(0).squeeze(0)


def build_transition_table(class_names: List[str]):
    transition_to_id = {}
    transition_to_color = {}
    transition_desc = {}
    transition_id = 1
    valid_class_count = len(class_names) - 1
    total = valid_class_count * (valid_class_count - 1)

    for src in range(1, len(class_names)):
        for dst in range(1, len(class_names)):
            if src == dst:
                continue
            hue = (transition_id - 1) / max(total, 1)
            r, g, b = colorsys.hsv_to_rgb(hue, 0.75, 1.0)
            transition_to_id[(src, dst)] = transition_id
            transition_to_color[(src, dst)] = np.array([int(r * 255), int(g * 255), int(b * 255)], dtype=np.uint8)
            transition_desc[transition_id] = f"{class_names[src]} -> {class_names[dst]}"
            transition_id += 1
    return transition_to_id, transition_to_color, transition_desc


def build_semantic_change_id_np(seg_a_np: np.ndarray, seg_b_np: np.ndarray, binary_np: np.ndarray, class_names: List[str]) -> np.ndarray:
    transition_to_id, _, _ = build_transition_table(class_names)
    binary_bool = binary_np.astype(bool)
    valid_semantic = (seg_a_np > 0) & (seg_b_np > 0) & (seg_a_np != seg_b_np) & binary_bool
    transition_id_map = np.zeros_like(seg_a_np, dtype=np.uint8)
    for (src, dst), tid in transition_to_id.items():
        mask = valid_semantic & (seg_a_np == src) & (seg_b_np == dst)
        transition_id_map[mask] = tid
    return transition_id_map


def process_patch(
    config: SemanticChangePipelineConfig,
    seg_model,
    backbone_dino,
    change_head,
    patch_a_rgb: np.ndarray,
    patch_b_rgb: np.ndarray,
    row: int,
    col: int,
    class_names: List[str],
    device: torch.device,
):
    img_a_tensor = image_to_tensor(patch_a_rgb, config.dino_size, device)
    img_b_tensor = image_to_tensor(patch_b_rgb, config.dino_size, device)

    patch_a_path = save_temp_patch_image(config, patch_a_rgb, "patch_A", row, col)
    patch_b_path = save_temp_patch_image(config, patch_b_rgb, "patch_B", row, col)

    try:
        seg_pred_a = run_segmentation_on_patch(seg_model, img_a_tensor, patch_a_path, config.out_size)
        seg_pred_b = run_segmentation_on_patch(seg_model, img_b_tensor, patch_b_path, config.out_size)
        binary_change = infer_binary_change_on_patch(
            config,
            change_head,
            backbone_dino,
            img_a_tensor,
            img_b_tensor,
            seg_pred_a,
            seg_pred_b,
            len(class_names),
            device,
        )

        seg_a_np = seg_pred_a.detach().cpu().numpy().astype(np.uint8)
        seg_b_np = seg_pred_b.detach().cpu().numpy().astype(np.uint8)
        binary_np = binary_change.detach().cpu().numpy().astype(np.uint8)
        transition_id_np = build_semantic_change_id_np(seg_a_np, seg_b_np, binary_np, class_names)
        return seg_a_np, seg_b_np, binary_np, transition_id_np
    finally:
        if not config.keep_temp_patches:
            for path in [patch_a_path, patch_b_path]:
                try:
                    Path(path).unlink(missing_ok=True)
                except Exception:
                    pass


def build_single_band_profile(src, dtype="uint8", nodata=0):
    profile = src.profile.copy()
    profile.pop("photometric", None)
    profile.pop("compress", None)
    profile.pop("interleave", None)
    profile.pop("jpeg_quality", None)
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
    profile.pop("photometric", None)
    profile.pop("compress", None)
    profile.pop("interleave", None)
    profile.pop("jpeg_quality", None)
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


def get_output_raster_paths(config: SemanticChangePipelineConfig) -> Dict[str, str]:
    raster_dir = config.output_path / "rasters"
    raster_dir.mkdir(exist_ok=True)
    return {
        "seg_a": str(raster_dir / "seg_A_label.tif"),
        "seg_b": str(raster_dir / "seg_B_label.tif"),
        "binary": str(raster_dir / "binary_change.tif"),
        "transition": str(raster_dir / "semantic_change_id.tif"),
        "transition_color": str(raster_dir / "semantic_change_color.tif"),
    }


def build_semantic_color_chw(transition_id_map: np.ndarray, class_names: List[str]) -> np.ndarray:
    transition_to_id, transition_to_color, _ = build_transition_table(class_names)
    h, w = transition_id_map.shape
    rgb = np.zeros((3, h, w), dtype=np.uint8)
    for pair, tid in transition_to_id.items():
        color = transition_to_color[pair]
        mask = transition_id_map == tid
        rgb[0][mask] = color[0]
        rgb[1][mask] = color[1]
        rgb[2][mask] = color[2]
    return rgb


def build_label_color_chw(label_map: np.ndarray, palette: np.ndarray) -> np.ndarray:
    h, w = label_map.shape
    rgb = np.zeros((3, h, w), dtype=np.uint8)
    valid = (label_map >= 0) & (label_map < len(palette))
    for channel in range(3):
        rgb[channel][valid] = palette[label_map[valid], channel]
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
    class_names: List[str],
):
    window = Window(col, row, valid_w, valid_h)
    seg_a_crop = seg_a_np[:valid_h, :valid_w].astype(np.uint8)
    seg_b_crop = seg_b_np[:valid_h, :valid_w].astype(np.uint8)
    binary_crop = binary_np[:valid_h, :valid_w].astype(np.uint8)
    transition_crop = transition_np[:valid_h, :valid_w].astype(np.uint8)
    transition_color_crop = build_semantic_color_chw(transition_crop, class_names)

    dst_seg_a.write(seg_a_crop, 1, window=window)
    dst_seg_b.write(seg_b_crop, 1, window=window)
    dst_binary.write(binary_crop, 1, window=window)
    dst_transition.write(transition_crop, 1, window=window)
    dst_transition_color.write(transition_color_crop, window=window)


def rgb_to_hex(rgb: np.ndarray) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def get_pixel_area_from_transform(transform: Affine) -> float:
    return abs(transform.a * transform.e - transform.b * transform.d)


def get_simplify_tolerance(transform: Affine, simplify_tolerance_px: float) -> float:
    if simplify_tolerance_px <= 0:
        return 0.0
    px_size_x = abs(transform.a)
    px_size_y = abs(transform.e)
    px_size = max(px_size_x, px_size_y)
    return float(simplify_tolerance_px) * float(px_size)


def build_geojson_feature(geom, properties: Dict[str, Any]) -> Dict[str, Any]:
    return {"type": "Feature", "geometry": shapely_mapping(geom), "properties": properties}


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
    return None if geom.is_empty else geom


def write_geojson_stream(out_path: str, crs_name: Optional[str], feature_iter: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("{\n")
        f.write('  "type": "FeatureCollection",\n')
        if crs_name:
            f.write('  "crs": ')
            json.dump({"type": "name", "properties": {"name": crs_name}}, f, ensure_ascii=False)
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


def iter_binary_change_features(binary_tif_path: str, config: SemanticChangePipelineConfig):
    feature_id = 1
    with rasterio.open(binary_tif_path) as src:
        transform = src.transform
        crs = src.crs
        pixel_area = get_pixel_area_from_transform(transform)
        simplify_tol = get_simplify_tolerance(transform, config.simplify_tolerance_px)
        shape_iter = rasterio_shapes(rio_band(src, 1), transform=transform, connectivity=config.connectivity)

        for geom_dict, value in tqdm(shape_iter, desc="Polygonize binary_change", unit="poly", dynamic_ncols=True):
            value = int(value)
            if value != 1:
                continue
            geom = clean_geometry(shapely_shape(geom_dict), simplify_tol)
            if geom is None:
                continue
            area_px = int(round(geom.area / pixel_area)) if pixel_area > 0 else 0
            if area_px < config.min_area_px_change:
                continue
            area_m2 = float(geom.area) if crs is not None and crs.is_projected else None
            props = {
                "id": int(feature_id),
                "type": "change",
                "area_px": int(area_px),
                "area_m2": round(area_m2, 3) if area_m2 is not None else None,
                "source": "rs_prelabel_semantic_binary",
                "review": "unreviewed",
            }
            yield build_geojson_feature(geom, props)
            feature_id += 1


def iter_semantic_change_features(
    transition_tif_path: str,
    config: SemanticChangePipelineConfig,
    class_names: List[str],
):
    feature_id = 1
    transition_to_id, transition_to_color, transition_desc = build_transition_table(class_names)
    id_to_transition = {tid: pair for pair, tid in transition_to_id.items()}

    with rasterio.open(transition_tif_path) as src:
        transform = src.transform
        crs = src.crs
        pixel_area = get_pixel_area_from_transform(transform)
        simplify_tol = get_simplify_tolerance(transform, config.simplify_tolerance_px)
        shape_iter = rasterio_shapes(rio_band(src, 1), transform=transform, connectivity=config.connectivity)

        for geom_dict, value in tqdm(shape_iter, desc="Polygonize semantic_change", unit="poly", dynamic_ncols=True):
            tid = int(value)
            if tid <= 0 or tid not in id_to_transition:
                continue
            src_cls_id, dst_cls_id = id_to_transition[tid]
            geom = clean_geometry(shapely_shape(geom_dict), simplify_tol)
            if geom is None:
                continue
            area_px = int(round(geom.area / pixel_area)) if pixel_area > 0 else 0
            if area_px < config.min_area_px_semantic:
                continue
            area_m2 = float(geom.area) if crs is not None and crs.is_projected else None
            props = {
                "id": int(feature_id),
                "from_id": int(src_cls_id),
                "from_cls": class_names[src_cls_id],
                "to_id": int(dst_cls_id),
                "to_cls": class_names[dst_cls_id],
                "trans_id": int(tid),
                "trans_name": transition_desc[tid],
                "color_hex": rgb_to_hex(transition_to_color[(src_cls_id, dst_cls_id)]),
                "area_px": int(area_px),
                "area_m2": round(area_m2, 3) if area_m2 is not None else None,
                "source": "rs_prelabel_semantic",
                "review": "unreviewed",
            }
            yield build_geojson_feature(geom, props)
            feature_id += 1


def write_transition_legend_csv(output_dir: Path, class_names: List[str]) -> str:
    transition_to_id, transition_to_color, transition_desc = build_transition_table(class_names)
    out_path = output_dir / "vectors" / "transition_legend.csv"

    rows = []
    for (src, dst), tid in sorted(transition_to_id.items(), key=lambda item: item[1]):
        rows.append(
            {
                "trans_id": int(tid),
                "from_id": int(src),
                "from_cls": class_names[src],
                "to_id": int(dst),
                "to_cls": class_names[dst],
                "trans_name": transition_desc[tid],
                "color_hex": rgb_to_hex(transition_to_color[(src, dst)]),
            }
        )

    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["trans_id", "from_id", "from_cls", "to_id", "to_cls", "trans_name", "color_hex"],
        )
        writer.writeheader()
        writer.writerows(rows)
    return str(out_path)


def export_all_vectors_from_tifs(config: SemanticChangePipelineConfig, output_paths: Dict[str, str], class_names: List[str]) -> Dict[str, str]:
    vector_dir = config.output_path / "vectors"
    vector_dir.mkdir(exist_ok=True)

    with rasterio.open(output_paths["binary"]) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None
    change_map_path = str(vector_dir / "change_map.geojson")
    write_geojson_stream(change_map_path, crs_name, iter_binary_change_features(output_paths["binary"], config))

    with rasterio.open(output_paths["transition"]) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None
    semantic_path = str(vector_dir / "semantic_change.geojson")
    write_geojson_stream(
        semantic_path,
        crs_name,
        iter_semantic_change_features(output_paths["transition"], config, class_names),
    )

    legend_path = write_transition_legend_csv(config.output_path, class_names)
    return {
        "change_map_geojson": change_map_path,
        "semantic_change_geojson": semantic_path,
        "transition_legend_csv": legend_path,
    }


def run_semantic_change_pipeline(
    config: SemanticChangePipelineConfig,
    progress_callback: Optional[Callable[[str, float, str], None]] = None,
) -> Dict[str, Any]:
    def emit(stage: str, progress: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, progress, message)

    check_file_exists(config.image_a_path, "A期影像")
    check_file_exists(config.image_b_path, "B期影像")
    check_file_exists(config.classname_path, "classname 配置")
    check_file_exists(config.manifest_path, "manifest 配置")
    check_file_exists(config.change_head_ckpt, "Seg2Change change head 权重")

    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for semantic change pipeline.")
    if config.overlap_px > 0:
        raise ValueError("当前重写版 semantic change pipeline 还未接入 overlap 融合，请先将 overlap 设为 0。")
    if config.stride != config.patch_size:
        raise ValueError("当前重写版 pipeline 暂要求 stride == patch_size。")

    class_names, _, _ = load_runtime_manifest(config.manifest_path)
    seg_palette = np.array(
        [[0, 0, 0]] + [[int(item.color[i:i + 2], 16) for i in (1, 3, 5)] for item in load_runtime_manifest(config.manifest_path)[2]],
        dtype=np.uint8,
    )
    ensure_dirs(config)

    image_a_path = config.image_a_path
    image_b_path = config.image_b_path
    aligned_paths = {}

    if config.alignment_enabled:
      emit("alignment", 0.02, "正在将双时相影像转换到统一参考网格")
      reference_image = config.reference_image or config.image_a_path
      aligned_dir = config.output_path / "aligned_inputs"
      aligned_dir.mkdir(exist_ok=True)
      aligned_b = aligned_dir / "image_b_aligned.tif"
      image_b_path = align_to_reference(
          source_path=config.image_b_path,
          reference_path=reference_image,
          output_path=str(aligned_b),
          resampling=config.resampling_method,
      )
      if Path(reference_image).resolve() != Path(config.image_a_path).resolve():
          aligned_a = aligned_dir / "image_a_aligned.tif"
          image_a_path = align_to_reference(
              source_path=config.image_a_path,
              reference_path=reference_image,
              output_path=str(aligned_a),
              resampling=config.resampling_method,
          )
          aligned_paths["aligned_a"] = image_a_path
      aligned_paths["aligned_b"] = image_b_path

    emit("model_init", 0.04, "正在加载语义分割模型与变化检测头")
    seg_model = build_seg_model(config, device)
    backbone_dino, dino_dim = build_dino_backbone(config, device)
    change_head = build_change_head(config, dino_dim, device)
    output_paths = get_output_raster_paths(config)

    with rasterio.open(image_a_path) as src_a, rasterio.open(image_b_path) as src_b:
        check_same_grid(src_a, src_b)
        rows = list(range(0, src_a.height, config.stride))
        cols = list(range(0, src_a.width, config.stride))
        total_patches = len(rows) * len(cols)

        single_profile = build_single_band_profile(src_a, dtype="uint8", nodata=0)
        rgb_profile = build_rgb_profile(src_a, nodata=0)

        with ExitStack() as stack:
            dst_seg_a = stack.enter_context(rasterio.open(output_paths["seg_a"], "w", **single_profile))
            dst_seg_b = stack.enter_context(rasterio.open(output_paths["seg_b"], "w", **single_profile))
            dst_binary = stack.enter_context(rasterio.open(output_paths["binary"], "w", **single_profile))
            dst_transition = stack.enter_context(rasterio.open(output_paths["transition"], "w", **single_profile))
            dst_transition_color = stack.enter_context(
                rasterio.open(output_paths["transition_color"], "w", **rgb_profile)
            )

            pbar = tqdm(total=total_patches, desc="Semantic change inference", unit="patch", dynamic_ncols=True)
            emit("tiling", 0.10, f"开始切块推理，共 {total_patches} 个 patch")
            for row in rows:
                for col in cols:
                    patch_a_rgb, valid_h, valid_w = read_patch_rgb(src_a, row, col, config.patch_size, config.rgb_scale_mode)
                    patch_b_rgb, valid_h_b, valid_w_b = read_patch_rgb(src_b, row, col, config.patch_size, config.rgb_scale_mode)

                    if valid_h != valid_h_b or valid_w != valid_w_b:
                        raise RuntimeError(
                            f"A/B patch 有效尺寸不一致: A=({valid_h},{valid_w}), B=({valid_h_b},{valid_w_b})"
                        )

                    seg_a_np, seg_b_np, binary_np, transition_np = process_patch(
                        config,
                        seg_model,
                        backbone_dino,
                        change_head,
                        patch_a_rgb,
                        patch_b_rgb,
                        row,
                        col,
                        class_names,
                        device,
                    )

                    write_patch_outputs(
                        dst_seg_a,
                        dst_seg_b,
                        dst_binary,
                        dst_transition,
                        dst_transition_color,
                        row,
                        col,
                        valid_h,
                        valid_w,
                        seg_a_np,
                        seg_b_np,
                        binary_np,
                        transition_np,
                        class_names,
                    )
                    if config.save_tiles:
                        tile_name = f"r{row}_c{col}"
                        seg_a_color = np.transpose(build_label_color_chw(seg_a_np[:valid_h, :valid_w], seg_palette), (1, 2, 0))
                        seg_b_color = np.transpose(build_label_color_chw(seg_b_np[:valid_h, :valid_w], seg_palette), (1, 2, 0))
                        semantic_change_color = np.transpose(
                            build_semantic_color_chw(transition_np[:valid_h, :valid_w], class_names),
                            (1, 2, 0),
                        )
                        Image.fromarray(patch_a_rgb[:valid_h, :valid_w]).save(
                            config.output_path / "tiles" / "image_a" / f"{tile_name}.png"
                        )
                        Image.fromarray(patch_b_rgb[:valid_h, :valid_w]).save(
                            config.output_path / "tiles" / "image_b" / f"{tile_name}.png"
                        )
                        Image.fromarray(seg_a_color).save(
                            config.output_path / "tiles" / "seg_a_color" / f"{tile_name}.png"
                        )
                        Image.fromarray(seg_b_color).save(
                            config.output_path / "tiles" / "seg_b_color" / f"{tile_name}.png"
                        )
                        Image.fromarray(semantic_change_color).save(
                            config.output_path / "tiles" / "semantic_change_color" / f"{tile_name}.png"
                        )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    pbar.update(1)
                    patch_progress = pbar.n / max(total_patches, 1)
                    emit("tiling", 0.10 + patch_progress * 0.75, f"正在推理 patch {pbar.n}/{total_patches}")
            pbar.close()

    vector_paths = {}
    if config.save_vector:
        emit("vectorizing", 0.90, "正在生成变化矢量和转移图例")
        vector_paths = export_all_vectors_from_tifs(config, output_paths, class_names)

    emit("completed", 1.0, "语义变化检测完成")
    overlay_preview = build_raster_preview(output_paths["transition_color"])
    return {
        "rasters": output_paths,
        "vectors": vector_paths,
        "class_names": class_names,
        "aligned_inputs": aligned_paths,
        "previews": {"overlay": overlay_preview},
    }
