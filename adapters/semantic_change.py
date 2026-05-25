from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from adapters.base import AdapterResult, BaseAdapter
from adapters.rs_semantic_catalog import normalize_selected_classes, write_runtime_files


class SemanticChangeAdapter(BaseAdapter):
    def run(self, payload: dict[str, Any]) -> AdapterResult:
        task_id = payload["task_id"]
        output_dir = Path("outputs") / task_id
        runtime_dir = output_dir / "runtime"
        selected_classes = normalize_selected_classes(payload.get("classes", []))
        if not selected_classes:
            raise ValueError("语义变化检测至少需要启用一个地物类别。")
        runtime_files = write_runtime_files(runtime_dir, selected_classes)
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
            "out_size": 512,
            "patch_size": payload["tiling"]["tile_size"],
            "overlap_px": payload["tiling"]["overlap"],
            "stride": payload["tiling"]["tile_size"],
            "slide_stride": payload["tiling"]["tile_size"],
            "slide_crop": payload["tiling"]["tile_size"],
            "prob_thd": 0.10,
            "encoder_size": "base",
            "dino_ft": "frozen",
            "nclass": 2,
            "save_vector": True,
            "save_tiles": payload["outputs"]["save_tiles"],
            "min_area_px_change": payload["tiling"]["min_area_px"],
            "min_area_px_semantic": payload["tiling"]["min_area_px"],
            "connectivity": 8,
            "simplify_tolerance_px": payload["tiling"]["simplify_tolerance"],
            "rgb_scale_mode": "auto",
            "keep_temp_patches": False,
            "alignment_enabled": payload["alignment"]["enabled"],
            "reference_image": payload["alignment"]["reference_image"] or payload["image_a"],
            "resampling_method": payload["alignment"]["resampling"],
        }
        pipeline_config_path.write_text(json.dumps(pipeline_config, ensure_ascii=False, indent=2), encoding="utf-8")

        return AdapterResult(
            artifacts={
                "seg_t1": str(output_dir / "rasters" / "seg_A_label.tif"),
                "seg_t2": str(output_dir / "rasters" / "seg_B_label.tif"),
                "binary_change": str(output_dir / "rasters" / "binary_change.tif"),
                "semantic_change_id": str(output_dir / "rasters" / "semantic_change_id.tif"),
                "semantic_change_color": str(output_dir / "rasters" / "semantic_change_color.tif"),
                "change_map_geojson": str(output_dir / "vectors" / "change_map.geojson"),
                "semantic_change": str(output_dir / "vectors" / "semantic_change.geojson"),
                "transition_legend_csv": str(output_dir / "vectors" / "transition_legend.csv"),
                "classname_path": runtime_files["classname_path"],
                "manifest_path": runtime_files["manifest_path"],
                "pipeline_config_path": str(pipeline_config_path),
            },
            metadata={
                "engine": "seg2change",
                "task": "semantic_change",
                "status": "prepared",
                "selected_class_count": len(selected_classes),
                "selected_classes": [item["name"] for item in selected_classes],
                "overlap_supported": False,
                "pipeline_entry": "backend.services.pipelines.semantic_change_pipeline.run_semantic_change_pipeline",
                "pipeline_cli": f"python scripts/run_semantic_change.py {pipeline_config_path}",
                "notes": "已生成本任务的六类模板子集、manifest 和独立语义变化 pipeline 配置，不依赖 prelabel.py。当前版本尚未接入 overlap 融合。",
            },
        )
