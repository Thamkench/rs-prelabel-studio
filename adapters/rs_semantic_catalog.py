from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


CANONICAL_CLASS_ORDER = [
    "water",
    "forest",
    "low_vegetation",
    "bare_land",
    "impervious_surface",
    "building",
]


CANONICAL_CLASS_SPECS: Dict[str, Dict[str, Any]] = {
    "water": {
        "name": "water",
        "display_name": "水域",
        "color": "#3C96FF",
        "prompts": ["water", "river", "lake", "pond", "reservoir"],
        "aliases": ["water", "water_area"],
    },
    "forest": {
        "name": "forest",
        "display_name": "林地",
        "color": "#2E7D4B",
        "prompts": ["forest", "woodland", "tree", "trees"],
        "aliases": ["forest", "woodland"],
    },
    "low_vegetation": {
        "name": "low_vegetation",
        "display_name": "低矮植被",
        "color": "#9EC56A",
        "prompts": ["low vegetation", "grass", "shrub", "meadow", "cropland"],
        "aliases": ["low_vegetation", "low vegetation", "grassland"],
    },
    "bare_land": {
        "name": "bare_land",
        "display_name": "裸地",
        "color": "#C49A69",
        "prompts": ["bare land", "bareland", "barren", "soil", "sand", "ground"],
        "aliases": ["bare_land", "bare land", "barren"],
    },
    "impervious_surface": {
        "name": "impervious_surface",
        "display_name": "不透水面",
        "color": "#6E7279",
        "prompts": ["impervious surface", "road", "pavement", "concrete", "asphalt", "hardscape"],
        "aliases": ["impervious_surface", "impervious surface", "road_surface", "road"],
    },
    "building": {
        "name": "building",
        "display_name": "建筑",
        "color": "#E65A42",
        "prompts": ["building", "roof", "house"],
        "aliases": ["building", "house", "roof"],
    },
}


NAME_TO_CANONICAL = {}
for canonical_name, spec in CANONICAL_CLASS_SPECS.items():
    NAME_TO_CANONICAL[canonical_name] = canonical_name
    for alias in spec["aliases"]:
        NAME_TO_CANONICAL[alias] = canonical_name


def build_six_class_preset() -> dict[str, Any]:
    return {
        "id": "rs_semantic_6cls",
        "label": "遥感六类模板",
        "description": "背景隐式保留，默认提供水域、林地、低矮植被、裸地、不透水面、建筑六类。",
        "implicit_background": True,
        "classes": [
            {
                "name": CANONICAL_CLASS_SPECS[class_name]["name"],
                "display_name": CANONICAL_CLASS_SPECS[class_name]["display_name"],
                "color": CANONICAL_CLASS_SPECS[class_name]["color"],
                "prompts": list(CANONICAL_CLASS_SPECS[class_name]["prompts"]),
                "canonical_name": class_name,
                "enabled": True,
                "source": "preset",
            }
            for class_name in CANONICAL_CLASS_ORDER
        ],
    }


def normalize_selected_classes(raw_classes: List[dict[str, Any]]) -> List[dict[str, Any]]:
    normalized: List[dict[str, Any]] = []
    seen = set()

    for item in raw_classes:
        if not item.get("enabled", True):
            continue

        raw_name = str(item.get("name", "")).strip()
        canonical_name = NAME_TO_CANONICAL.get(raw_name, NAME_TO_CANONICAL.get(raw_name.lower()))
        if canonical_name is None:
            continue
        if canonical_name in seen:
            continue

        spec = CANONICAL_CLASS_SPECS[canonical_name]
        prompts = [str(prompt).strip() for prompt in item.get("prompts", []) if str(prompt).strip()]
        if not prompts:
            prompts = list(spec["prompts"])

        normalized.append(
            {
                "canonical_name": canonical_name,
                "name": spec["name"],
                "display_name": item.get("display_name") or spec["display_name"],
                "color": item.get("color") or spec["color"],
                "prompts": prompts,
            }
        )
        seen.add(canonical_name)

    normalized.sort(key=lambda item: CANONICAL_CLASS_ORDER.index(item["canonical_name"]))
    return normalized


def build_classname_lines(selected_classes: List[dict[str, Any]]) -> List[str]:
    lines = ["background"]
    for item in selected_classes:
        primary = item["prompts"][0]
        extra_prompts = [prompt for prompt in item["prompts"][1:] if prompt != primary]
        lines.append(",".join([primary] + extra_prompts))
    return lines


def build_runtime_manifest(selected_classes: List[dict[str, Any]]) -> dict[str, Any]:
    transition_labels = []
    for src in selected_classes:
        for dst in selected_classes:
            transition_labels.append(
                {
                    "from": src["name"],
                    "to": dst["name"],
                    "label": f"{src['name']} -> {dst['name']}",
                }
            )

    return {
        "background": {
            "name": "background",
            "display_name": "背景",
        },
        "classes": selected_classes,
        "class_names_with_background": ["background"] + [item["name"] for item in selected_classes],
        "transition_labels": transition_labels,
    }


def write_runtime_files(runtime_dir: Path, selected_classes: List[dict[str, Any]]) -> dict[str, str]:
    runtime_dir.mkdir(parents=True, exist_ok=True)

    classname_path = runtime_dir / "semantic_classes.txt"
    manifest_path = runtime_dir / "semantic_manifest.json"

    classname_lines = build_classname_lines(selected_classes)
    manifest = build_runtime_manifest(selected_classes)

    classname_path.write_text("\n".join(classname_lines), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "classname_path": str(classname_path),
        "manifest_path": str(manifest_path),
    }
