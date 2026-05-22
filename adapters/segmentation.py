from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters.base import AdapterResult, BaseAdapter
from adapters.rs_semantic_catalog import normalize_selected_classes, write_runtime_files


class SegmentationAdapter(BaseAdapter):
    def run(self, payload: dict[str, Any]) -> AdapterResult:
        task_id = payload["task_id"]
        output_dir = Path("outputs") / task_id
        runtime_dir = output_dir / "runtime"
        selected_classes = normalize_selected_classes(payload.get("classes", []))
        if not selected_classes:
            raise ValueError("单期语义分割至少需要启用一个地物类别。")
        runtime_files = write_runtime_files(runtime_dir, selected_classes)
        pipeline_config_path = runtime_dir / "pipeline_config.json"
        pipeline_config = {
            "image_path": payload["image_a"],
            "output_dir": str(output_dir),
            "classname_path": runtime_files["classname_path"],
            "manifest_path": runtime_files["manifest_path"],
            "device": "cuda",
            "out_size": payload["tiling"]["tile_size"],
            "patch_size": payload["tiling"]["tile_size"],
            "overlap_px": payload["tiling"]["overlap"],
            "merge_method": payload["tiling"]["merge_method"],
            "stride": payload["tiling"]["tile_size"] - payload["tiling"]["overlap"],
            "slide_stride": payload["tiling"]["tile_size"],
            "slide_crop": payload["tiling"]["tile_size"],
            "prob_thd": 0.10,
            "save_vector": True,
            "save_tiles": payload["outputs"]["save_tiles"],
            "min_area_px": payload["tiling"]["min_area_px"],
            "simplify_tolerance_px": payload["tiling"]["simplify_tolerance"],
            "connectivity": 8,
            "rgb_scale_mode": "auto",
            "keep_temp_patches": False,
        }
        pipeline_config_path.write_text(json.dumps(pipeline_config, ensure_ascii=False, indent=2), encoding="utf-8")

        return AdapterResult(
            artifacts={
                "label_raster": str(output_dir / "rasters" / "segmentation_label.tif"),
                "color_raster": str(output_dir / "rasters" / "segmentation_color.tif"),
                "vector_geojson": str(output_dir / "vectors" / "segmentation.geojson"),
                "vector_shp": str(output_dir / "vectors" / "segmentation.shp"),
                "classname_path": runtime_files["classname_path"],
                "manifest_path": runtime_files["manifest_path"],
                "pipeline_config_path": str(pipeline_config_path),
            },
            metadata={
                "engine": "seg2change",
                "task": "segmentation",
                "status": "prepared",
                "selected_class_count": len(selected_classes),
                "selected_classes": [item["name"] for item in selected_classes],
                "pipeline_entry": "backend.services.pipelines.segmentation_pipeline.run_segmentation_pipeline",
                "notes": "已生成单期分割任务的六类模板子集和独立分割 pipeline 配置。",
            },
        )
