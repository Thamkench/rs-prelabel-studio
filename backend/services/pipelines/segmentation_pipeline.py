from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import geopandas as gpd
import numpy as np
import rasterio
from PIL import Image
import torch.nn.functional as F
from rasterio import band as rio_band
from rasterio.features import shapes as rasterio_shapes
from rasterio.transform import Affine
from rasterio.windows import Window
from shapely.geometry import mapping as shapely_mapping
from shapely.geometry import shape as shapely_shape
from tqdm import tqdm

from backend.services.pipelines.semantic_change_pipeline import (
    build_data_sample,
    build_seg_model,
    build_single_band_profile,
    check_file_exists,
    image_to_tensor,
    load_runtime_manifest,
    read_patch_rgb,
    rgb_to_hex,
    run_segmentation_on_patch,
    save_temp_patch_image,
    get_pixel_area_from_transform,
    get_simplify_tolerance,
    clean_geometry,
    write_geojson_stream,
    build_geojson_feature,
)
from backend.services.raster_preview import build_colorized_label_preview


@dataclass
class SegmentationPipelineConfig:
    image_path: str
    output_dir: str
    classname_path: str
    manifest_path: str
    device: str = "cuda"
    out_size: int = 512
    patch_size: int = 512
    stride: int = 512
    overlap_px: int = 0
    merge_method: str = "gaussian"
    slide_stride: int = 512
    slide_crop: int = 512
    prob_thd: float = 0.10
    save_vector: bool = True
    save_tiles: bool = False
    min_area_px: int = 100
    simplify_tolerance_px: float = 0.0
    connectivity: int = 8
    rgb_scale_mode: str = "auto"
    keep_temp_patches: bool = False

    @property
    def output_path(self) -> Path:
        return Path(self.output_dir)

    @property
    def temp_patch_dir(self) -> Path:
        return self.output_path / "_tmp_patch_images"


def load_segmentation_config(config_path: str) -> SegmentationPipelineConfig:
    return SegmentationPipelineConfig(**json.loads(Path(config_path).read_text(encoding="utf-8")))


def build_weight_map(size: int, method: str) -> np.ndarray:
    if method == "average":
        return np.ones((size, size), dtype=np.float32)
    if method == "hann":
        vec = np.hanning(size).astype(np.float32)
        return np.clip(np.outer(vec, vec), 1e-3, None)
    coords = np.linspace(-1.0, 1.0, size, dtype=np.float32)
    xx, yy = np.meshgrid(coords, coords)
    sigma = 0.5
    return np.clip(np.exp(-0.5 * ((xx**2 + yy**2) / (sigma**2))).astype(np.float32), 1e-3, None)


def build_sliding_positions(length: int, patch_size: int, stride: int) -> list[int]:
    if length <= patch_size:
        return [0]
    positions = list(range(0, max(1, length - patch_size + 1), max(1, stride)))
    if positions[-1] != length - patch_size:
        positions.append(length - patch_size)
    return positions


def run_segmentation_logits_on_patch(seg_model, img_tensor, patch_img_path: str, out_size: int):
    torch = __import__("torch")
    with torch.no_grad():
        seg_logits, _, _, _ = seg_model.predict(img_tensor, data_samples=[build_data_sample(patch_img_path, img_tensor)])
    if seg_logits.dim() == 4:
        seg_logits = seg_logits.squeeze(0)
    if tuple(seg_logits.shape[-2:]) != (out_size, out_size):
        seg_logits = F.interpolate(seg_logits.unsqueeze(0), size=(out_size, out_size), mode="bilinear", align_corners=False).squeeze(0)
    return seg_logits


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


def build_label_color_chw(label_map: np.ndarray, palette: np.ndarray) -> np.ndarray:
    h, w = label_map.shape
    rgb = np.zeros((3, h, w), dtype=np.uint8)
    valid = (label_map >= 0) & (label_map < len(palette))
    for channel in range(3):
        rgb[channel][valid] = palette[label_map[valid], channel]
    return rgb


def iter_segmentation_features(label_tif_path: str, config: SegmentationPipelineConfig, class_names: list[str], colors: list[str]):
    feature_id = 1
    with rasterio.open(label_tif_path) as src:
        transform: Affine = src.transform
        crs = src.crs
        pixel_area = get_pixel_area_from_transform(transform)
        simplify_tol = get_simplify_tolerance(transform, config.simplify_tolerance_px)
        shape_iter = rasterio_shapes(rio_band(src, 1), transform=transform, connectivity=config.connectivity)

        for geom_dict, value in shape_iter:
            class_id = int(value)
            if class_id <= 0 or class_id >= len(class_names):
                continue

            geom = clean_geometry(shapely_shape(geom_dict), simplify_tol)
            if geom is None:
                continue

            area_px = int(round(geom.area / pixel_area)) if pixel_area > 0 else 0
            if area_px < config.min_area_px:
                continue

            area_m2 = float(geom.area) if crs is not None and crs.is_projected else None
            props = {
                "id": feature_id,
                "class_id": class_id,
                "class_name": class_names[class_id],
                "color_hex": colors[class_id],
                "area_px": area_px,
                "area_m2": round(area_m2, 3) if area_m2 is not None else None,
            }
            yield build_geojson_feature(geom, props)
            feature_id += 1


def export_segmentation_vectors(config: SegmentationPipelineConfig, label_tif_path: str, class_names: list[str], colors: list[str]) -> dict[str, str]:
    vector_dir = config.output_path / "vectors"
    vector_dir.mkdir(exist_ok=True)

    with rasterio.open(label_tif_path) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None
        crs = src.crs

    geojson_path = str(vector_dir / "segmentation.geojson")
    features = list(iter_segmentation_features(label_tif_path, config, class_names, colors))
    write_geojson_stream(geojson_path, crs_name, iter(features))

    shp_path = str(vector_dir / "segmentation.shp")
    records = []
    for feature in features:
        props = feature["properties"].copy()
        props["geometry"] = shapely_shape(feature["geometry"])
        records.append(props)
    if records:
        gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=crs)
        gdf.to_file(shp_path)
    else:
        gdf = gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs=crs)
        gdf.to_file(shp_path)

    return {
        "vector_geojson": geojson_path,
        "vector_shp": shp_path,
    }


def run_segmentation_pipeline(
    config: SegmentationPipelineConfig,
    progress_callback: Optional[Callable[[str, float, str], None]] = None,
) -> Dict[str, Any]:
    def emit(stage: str, progress: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, progress, message)

    check_file_exists(config.image_path, "输入影像")
    check_file_exists(config.classname_path, "classname 配置")
    check_file_exists(config.manifest_path, "manifest 配置")

    device = __import__("torch").device(config.device)
    torch = __import__("torch")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for segmentation pipeline.")

    class_names, _, _ = load_runtime_manifest(config.manifest_path)
    class_specs = load_runtime_manifest(config.manifest_path)[2]
    colors = ["#000000"] + [item.color for item in class_specs]
    palette = np.array([[0, 0, 0]] + [[int(color[i:i + 2], 16) for i in (1, 3, 5)] for color in colors[1:]], dtype=np.uint8)
    config.output_path.mkdir(parents=True, exist_ok=True)
    (config.output_path / "rasters").mkdir(exist_ok=True)
    config.temp_patch_dir.mkdir(exist_ok=True)
    if config.save_tiles:
        (config.output_path / "tiles" / "images").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "labels").mkdir(parents=True, exist_ok=True)
        (config.output_path / "tiles" / "colors").mkdir(parents=True, exist_ok=True)

    emit("model_init", 0.05, "正在加载语义分割模型")
    seg_model = build_seg_model(config, device)

    output_path = config.output_path / "rasters" / "segmentation_label.tif"
    color_output_path = config.output_path / "rasters" / "segmentation_color.tif"

    with rasterio.open(config.image_path) as src:
        rows = build_sliding_positions(src.height, config.patch_size, config.stride)
        cols = build_sliding_positions(src.width, config.patch_size, config.stride)
        total_patches = len(rows) * len(cols)
        profile = build_single_band_profile(src, dtype="uint8", nodata=0)
        rgb_profile = build_rgb_profile(src, nodata=0)
        logits_profile = src.profile.copy()
        logits_profile.pop("photometric", None)
        logits_profile.pop("compress", None)
        logits_profile.pop("interleave", None)
        logits_profile.pop("jpeg_quality", None)
        logits_profile.update(
            driver="GTiff",
            height=src.height,
            width=src.width,
            count=len(class_names),
            dtype="float32",
            crs=src.crs,
            transform=src.transform,
            compress="lzw",
            nodata=0,
            BIGTIFF="IF_SAFER",
        )
        weight_profile = build_single_band_profile(src, dtype="float32", nodata=0)
        patch_weight = build_weight_map(config.patch_size, config.merge_method)
        logits_accum_path = config.output_path / "rasters" / "_seg_logits_accum.tif"
        weights_accum_path = config.output_path / "rasters" / "_seg_weights_accum.tif"

        with ExitStack() as stack:
            # These temporary accumulators are updated window-by-window and must
            # be readable during the same pass, so open them in read/write mode.
            dst_logits = stack.enter_context(rasterio.open(logits_accum_path, "w+", **logits_profile))
            dst_weights = stack.enter_context(rasterio.open(weights_accum_path, "w+", **weight_profile))
            pbar = tqdm(total=total_patches, desc="Segmentation inference", unit="patch", dynamic_ncols=True)
            emit("tiling", 0.10, f"开始单期分割，共 {total_patches} 个 patch")
            for row in rows:
                for col in cols:
                    patch_rgb, valid_h, valid_w = read_patch_rgb(src, row, col, config.patch_size, config.rgb_scale_mode)
                    img_tensor = image_to_tensor(patch_rgb, config.out_size, device)
                    patch_path = save_temp_patch_image(config, patch_rgb, "patch", row, col)
                    try:
                        seg_logits = run_segmentation_logits_on_patch(seg_model, img_tensor, patch_path, config.out_size)
                        seg_pred = seg_logits.argmax(dim=0)
                        seg_np = seg_pred.detach().cpu().numpy().astype(np.uint8)
                        color_np = build_label_color_chw(seg_np, palette)
                    finally:
                        if not config.keep_temp_patches:
                            Path(patch_path).unlink(missing_ok=True)

                    window = Window(col, row, valid_w, valid_h)
                    logits_crop = seg_logits[:, :valid_h, :valid_w].detach().cpu().numpy().astype(np.float32)
                    weight_crop = patch_weight[:valid_h, :valid_w]
                    logits_current = dst_logits.read(window=window)
                    weights_current = dst_weights.read(1, window=window)
                    logits_current += logits_crop * weight_crop[None, :, :]
                    weights_current += weight_crop
                    dst_logits.write(logits_current, window=window)
                    dst_weights.write(weights_current.astype(np.float32), 1, window=window)

                    if config.save_tiles:
                        tile_name = f"r{row}_c{col}"
                        Image.fromarray(patch_rgb[:valid_h, :valid_w]).save(config.output_path / "tiles" / "images" / f"{tile_name}.png")
                        Image.fromarray(seg_np[:valid_h, :valid_w].astype(np.uint8)).save(config.output_path / "tiles" / "labels" / f"{tile_name}.png")
                        color_hwc = np.transpose(color_np[:, :valid_h, :valid_w], (1, 2, 0))
                        Image.fromarray(color_hwc).save(config.output_path / "tiles" / "colors" / f"{tile_name}.png")

                    pbar.update(1)
                    emit("tiling", 0.10 + (pbar.n / max(total_patches, 1)) * 0.85, f"正在推理 patch {pbar.n}/{total_patches}")

            pbar.close()

        with ExitStack() as stack:
            src_logits = stack.enter_context(rasterio.open(logits_accum_path))
            src_weights = stack.enter_context(rasterio.open(weights_accum_path))
            dst_seg = stack.enter_context(rasterio.open(output_path, "w", **profile))
            dst_color = stack.enter_context(rasterio.open(color_output_path, "w", **rgb_profile))
            for _, window in src_weights.block_windows(1):
                logits_block = src_logits.read(window=window)
                weights_block = src_weights.read(1, window=window)
                safe_weights = np.where(weights_block > 0, weights_block, 1.0).astype(np.float32)
                avg_logits = logits_block / safe_weights[None, :, :]
                label_block = np.argmax(avg_logits, axis=0).astype(np.uint8)
                color_block = build_label_color_chw(label_block, palette)
                dst_seg.write(label_block, 1, window=window)
                dst_color.write(color_block, window=window)

        logits_accum_path.unlink(missing_ok=True)
        weights_accum_path.unlink(missing_ok=True)

    vectors = {}
    if config.save_vector:
        emit("vectorizing", 0.96, "正在生成语义分割矢量结果")
        vectors = export_segmentation_vectors(config, str(output_path), class_names, colors)

    emit("completed", 1.0, "语义分割完成")
    label_preview = build_colorized_label_preview(
        str(output_path),
        colors,
        suffix="segmentation_overlay",
    )
    return {
        "rasters": {
            "label_raster": str(output_path),
            "color_raster": str(color_output_path),
        },
        "vectors": vectors,
        "class_names": class_names,
        "previews": {"overlay": label_preview},
    }
