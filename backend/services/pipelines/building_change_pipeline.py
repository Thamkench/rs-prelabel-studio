from __future__ import annotations

import json
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.windows import Window
from shapely.geometry import shape as shapely_shape
from tqdm import tqdm

from backend.services.alignment import align_to_reference
from backend.services.pipelines.semantic_change_pipeline import (
    build_change_head,
    build_dino_backbone,
    build_seg_model,
    build_single_band_profile,
    check_file_exists,
    infer_binary_change_on_patch,
    image_to_tensor,
    iter_binary_change_features,
    load_runtime_manifest,
    read_patch_rgb,
    run_segmentation_on_patch,
    save_temp_patch_image,
    write_geojson_stream,
)
from backend.services.raster_preview import build_binary_preview


@dataclass
class BuildingChangePipelineConfig:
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
    stride: int = 512
    slide_stride: int = 512
    slide_crop: int = 512
    prob_thd: float = 0.10
    encoder_size: str = "base"
    dino_ft: str = "frozen"
    nclass: int = 2
    min_area_px_change: int = 100
    simplify_tolerance_px: float = 0.0
    connectivity: int = 8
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


def load_building_change_config(config_path: str) -> BuildingChangePipelineConfig:
    return BuildingChangePipelineConfig(**json.loads(Path(config_path).read_text(encoding="utf-8")))


def run_building_change_pipeline(
    config: BuildingChangePipelineConfig,
    progress_callback: Optional[Callable[[str, float, str], None]] = None,
) -> Dict[str, Dict[str, str]]:
    def emit(stage: str, progress: float, message: str) -> None:
        if progress_callback is not None:
            progress_callback(stage, progress, message)

    check_file_exists(config.image_a_path, "A期影像")
    check_file_exists(config.image_b_path, "B期影像")
    check_file_exists(config.classname_path, "classname 配置")
    check_file_exists(config.manifest_path, "manifest 配置")
    check_file_exists(config.change_head_ckpt, "Seg2Change change head 权重")
    class_names, _, _ = load_runtime_manifest(config.manifest_path)
    try:
        building_class_idx = class_names.index("building")
    except ValueError as exc:
        raise RuntimeError("manifest 中缺少 building 类，无法提取建筑变化 mask。") from exc

    torch = __import__("torch")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for building change pipeline.")

    config.output_path.mkdir(parents=True, exist_ok=True)
    (config.output_path / "rasters").mkdir(exist_ok=True)
    config.temp_patch_dir.mkdir(exist_ok=True)

    image_a_path = config.image_a_path
    image_b_path = config.image_b_path
    if config.alignment_enabled:
        emit("alignment", 0.03, "正在统一双时相参考网格")
        aligned_dir = config.output_path / "aligned_inputs"
        aligned_dir.mkdir(exist_ok=True)
        image_b_path = align_to_reference(
            source_path=config.image_b_path,
            reference_path=config.reference_image or config.image_a_path,
            output_path=str(aligned_dir / "image_b_aligned.tif"),
            resampling=config.resampling_method,
        )

    emit("model_init", 0.08, "正在加载建筑变化检测分割模型")
    seg_model = build_seg_model(config, device)
    backbone_dino, dino_dim = build_dino_backbone(config, device)
    change_head = build_change_head(config, dino_dim, device)
    output_path = config.output_path / "rasters" / "building_change.tif"

    with rasterio.open(image_a_path) as src_a, rasterio.open(image_b_path) as src_b:
        profile = build_single_band_profile(src_a, dtype="uint8", nodata=0)
        rows = list(range(0, src_a.height, config.stride))
        cols = list(range(0, src_a.width, config.stride))
        total_patches = len(rows) * len(cols)

        with ExitStack() as stack:
            dst = stack.enter_context(rasterio.open(output_path, "w", **profile))
            pbar = tqdm(total=total_patches, desc="Building change inference", unit="patch", dynamic_ncols=True)
            emit("tiling", 0.12, f"开始建筑变化检测，共 {total_patches} 个 patch")
            for row in rows:
                for col in cols:
                    patch_a_rgb, valid_h, valid_w = read_patch_rgb(src_a, row, col, config.patch_size, config.rgb_scale_mode)
                    patch_b_rgb, valid_h_b, valid_w_b = read_patch_rgb(src_b, row, col, config.patch_size, config.rgb_scale_mode)
                    if valid_h != valid_h_b or valid_w != valid_w_b:
                        raise RuntimeError("A/B patch 尺寸不一致")

                    patch_a_path = save_temp_patch_image(config, patch_a_rgb, "building_A", row, col)
                    patch_b_path = save_temp_patch_image(config, patch_b_rgb, "building_B", row, col)
                    try:
                        img_a_tensor = image_to_tensor(patch_a_rgb, config.dino_size, device)
                        img_b_tensor = image_to_tensor(patch_b_rgb, config.dino_size, device)
                        seg_a = run_segmentation_on_patch(seg_model, img_a_tensor, patch_a_path, config.out_size)
                        seg_b = run_segmentation_on_patch(seg_model, img_b_tensor, patch_b_path, config.out_size)
                        change = infer_binary_change_on_patch(
                            config,
                            change_head,
                            backbone_dino,
                            img_a_tensor,
                            img_b_tensor,
                            seg_a,
                            seg_b,
                            len(class_names),
                            device,
                            target_class_indices=[building_class_idx],
                        )
                        change_np = change.detach().cpu().numpy().astype(np.uint8)
                    finally:
                        if not config.keep_temp_patches:
                            Path(patch_a_path).unlink(missing_ok=True)
                            Path(patch_b_path).unlink(missing_ok=True)

                    window = Window(col, row, valid_w, valid_h)
                    dst.write(change_np[:valid_h, :valid_w], 1, window=window)
                    pbar.update(1)
                    emit("tiling", 0.12 + (pbar.n / max(total_patches, 1)) * 0.86, f"正在推理 patch {pbar.n}/{total_patches}")
            pbar.close()

    vector_paths: Dict[str, str] = {}
    emit("vectorizing", 0.96, "正在生成建筑变化矢量结果")
    vector_dir = config.output_path / "vectors"
    vector_dir.mkdir(exist_ok=True)
    with rasterio.open(output_path) as src:
        crs_name = src.crs.to_string() if src.crs is not None else None
        crs = src.crs
    geojson_path = str(vector_dir / "building_change.geojson")
    features = list(iter_binary_change_features(str(output_path), config))
    write_geojson_stream(geojson_path, crs_name, iter(features))
    shp_path = str(vector_dir / "building_change.shp")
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
    vector_paths = {
        "vector_geojson": geojson_path,
        "vector_shp": shp_path,
    }

    emit("completed", 1.0, "建筑变化检测完成")
    overlay_preview = build_binary_preview(str(output_path), changed_color="#FFFFFF", bg_color="#111111")
    return {
        "rasters": {"change_raster": str(output_path)},
        "vectors": vector_paths,
        "previews": {"overlay": overlay_preview},
    }
