from __future__ import annotations

from typing import Any

from adapters.rs_semantic_catalog import build_six_class_preset


TASK_MODES: list[dict[str, Any]] = [
    {
        "id": "segmentation",
        "label": "单期语义分割",
        "description": "单景遥感影像开放词汇语义分割，支持预设类别和自定义类别混合使用。",
        "requires_pair": False,
        "preset_key": "rs_semantic_6cls",
    },
    {
        "id": "building_change",
        "label": "建筑变化检测",
        "description": "双时相建筑变化检测，输出 WHU-CD 风格二值变化结果与矢量边界。",
        "requires_pair": True,
        "preset_key": "building_change",
    },
    {
        "id": "semantic_change",
        "label": "语义变化检测",
        "description": "双时相语义变化检测，输出前后时相语义图、二值变化图和语义变化图。",
        "requires_pair": True,
        "preset_key": "rs_semantic_6cls",
    },
]


OUTPUT_FORMATS: list[dict[str, str]] = [
    {"id": "geotiff", "label": "GeoTIFF"},
    {"id": "geojson", "label": "GeoJSON"},
    {"id": "shp", "label": "Shapefile"},
]


MERGE_METHODS: list[dict[str, str]] = [
    {"id": "average", "label": "简单平均"},
    {"id": "gaussian", "label": "高斯中心加权"},
    {"id": "hann", "label": "Hann 窗加权"},
]


REMOTE_SENSING_PRESETS: list[dict[str, Any]] = [
    build_six_class_preset(),
    {
        "id": "building_change",
        "label": "建筑变化",
        "classes": [
            {
                "name": "building",
                "display_name": "建筑",
                "color": "#E65A42",
                "prompts": ["building", "roof", "house", "apartment", "residential", "materials"],
            }
        ],
    },
]


DEFAULT_FORM: dict[str, Any] = {
    "tile_size": 512,
    "overlap": 0,
    "merge_method": "gaussian",
    "save_tiles": False,
    "min_area_px": 100,
    "simplify_tolerance": 0.0,
    "output_formats": ["geotiff", "geojson", "shp"],
}
