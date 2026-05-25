from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters.base import AdapterResult, BaseAdapter
from adapters.rs_semantic_catalog import write_runtime_files


def build_whu_building_runtime_classes(payload_classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    building_prompts = ["building", "roof", "house", "apartment", "residential", "materials"]
    for item in payload_classes:
        if str(item.get("name", "")).strip() == "building":
            prompts = [str(prompt).strip() for prompt in item.get("prompts", []) if str(prompt).strip()]
            if prompts:
                building_prompts = prompts
            break

    return [
        {
            "canonical_name": "bare_land",
            "name": "bare_land",
            "display_name": "裸地",
            "color": "#C49A69",
            "prompts": ["bareland", "barren"],
        },
        {
            "canonical_name": "low_vegetation",
            "name": "low_vegetation",
            "display_name": "低矮植被",
            "color": "#9EC56A",
            "prompts": ["grass"],
        },
        {
            "canonical_name": "impervious_surface",
            "name": "impervious_surface",
            "display_name": "道路",
            "color": "#6E7279",
            "prompts": ["road"],
        },
        {
            "canonical_name": "car",
            "name": "car",
            "display_name": "车辆",
            "color": "#B0BEC5",
            "prompts": ["car"],
        },
        {
            "canonical_name": "forest",
            "name": "forest",
            "display_name": "林地",
            "color": "#2E7D4B",
            "prompts": ["tree", "forest"],
        },
        {
            "canonical_name": "water",
            "name": "water",
            "display_name": "水域",
            "color": "#3C96FF",
            "prompts": ["water", "river"],
        },
        {
            "canonical_name": "cropland",
            "name": "cropland",
            "display_name": "农田",
            "color": "#D4B26A",
            "prompts": ["cropland"],
        },
        {
            "canonical_name": "building",
            "name": "building",
            "display_name": "建筑",
            "color": "#E65A42",
            "prompts": building_prompts,
        },
    ]


class BuildingChangeAdapter(BaseAdapter):
    def run(self, payload: dict[str, Any]) -> AdapterResult:
        task_id = payload["task_id"]
        output_dir = Path("outputs") / task_id
        runtime_dir = output_dir / "runtime"
        runtime_files = write_runtime_files(runtime_dir, build_whu_building_runtime_classes(payload.get("classes", [])))
        pipeline_config_path = runtime_dir / "pipeline_config.json"
        pipeline_config = {
            "image_a_path": payload["image_a"],
            "image_b_path": payload["image_b"],
            "output_dir": str(output_dir),
            "classname_path": runtime_files["classname_path"],
            "manifest_path": runtime_files["manifest_path"],
            "change_head_ckpt": "seg2change/weights/cach/best.pth",
            "dino_small_ckpt": "seg2change/weights/dinov2/dinov2_vits14_pretrain.pth",
            "dino_base_ckpt": "seg2change/weights/dinov2/dinov2_vitb14_pretrain.pth",
            "device": "cuda",
            "dino_size": 504,
            "out_size": payload["tiling"]["tile_size"],
            "patch_size": payload["tiling"]["tile_size"],
            "stride": payload["tiling"]["tile_size"],
            "slide_stride": payload["tiling"]["tile_size"],
            "slide_crop": payload["tiling"]["tile_size"],
            "prob_thd": 0.10,
            "encoder_size": "base",
            "dino_ft": "frozen",
            "nclass": 2,
            "min_area_px_change": payload["tiling"]["min_area_px"],
            "simplify_tolerance_px": payload["tiling"]["simplify_tolerance"],
            "connectivity": 8,
            "rgb_scale_mode": "auto",
            "keep_temp_patches": False,
            "alignment_enabled": payload["alignment"]["enabled"],
            "reference_image": payload["alignment"]["reference_image"] or payload["image_a"],
            "resampling_method": payload["alignment"]["resampling"],
        }
        pipeline_config_path.write_text(json.dumps(pipeline_config, ensure_ascii=False, indent=2), encoding="utf-8")

        return AdapterResult(
            artifacts={
                "change_raster": str(output_dir / "rasters" / "building_change.tif"),
                "classname_path": runtime_files["classname_path"],
                "manifest_path": runtime_files["manifest_path"],
                "pipeline_config_path": str(pipeline_config_path),
            },
            metadata={
                "engine": "seg2change",
                "task": "building_change",
                "status": "prepared",
                "selected_class_count": 1,
                "selected_classes": ["building"],
                "pipeline_entry": "backend.services.pipelines.building_change_pipeline.run_building_change_pipeline",
                "notes": "已生成建筑变化检测任务配置，将按 Seg2Change building mask + change head 逻辑执行。",
            },
        )
