from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds


PREVIEW_ROOT = Path("uploads/previews")
PREVIEW_ROOT.mkdir(parents=True, exist_ok=True)


def _stable_preview_name(src_path: Path, suffix: str) -> str:
    digest = hashlib.md5(str(src_path.resolve()).encode("utf-8")).hexdigest()[:10]
    return f"{src_path.stem}_{digest}{suffix}"


def _to_uint8_rgb(arr_bhw: np.ndarray) -> np.ndarray:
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


def build_raster_preview(raster_path: str) -> dict[str, Any]:
    src_path = Path(raster_path)
    preview_path = PREVIEW_ROOT / _stable_preview_name(src_path, ".jpg")

    with rasterio.open(src_path) as src:
        max_dim = max(src.width, src.height)
        scale = 1.0 if max_dim <= 1024 else 1024.0 / max_dim
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))
        arr = src.read(
            out_shape=(min(src.count, 3), out_h, out_w),
            resampling=rasterio.enums.Resampling.bilinear,
        )
        rgb = _to_uint8_rgb(arr)
        Image.fromarray(rgb).save(preview_path, format="JPEG", quality=92)
        bounds = src.bounds
        try:
            bounds_4326 = transform_bounds(src.crs, "EPSG:4326", bounds.left, bounds.bottom, bounds.right, bounds.top)
            bounds_4326 = [bounds_4326[0], bounds_4326[1], bounds_4326[2], bounds_4326[3]]
        except Exception:
            bounds_4326 = None
        return {
            "preview_path": str(preview_path.resolve()),
            "preview_url": f"/preview-assets/{preview_path.name}",
            "width": src.width,
            "height": src.height,
            "crs": src.crs.to_string() if src.crs else None,
            "bounds": [bounds.left, bounds.bottom, bounds.right, bounds.top],
            "bounds_4326": bounds_4326,
            "resolution": [float(src.res[0]), float(src.res[1])],
            "count": src.count,
        }


def build_colorized_label_preview(raster_path: str, colors: list[str], suffix: str = "color") -> dict[str, Any]:
    src_path = Path(raster_path)
    preview_path = PREVIEW_ROOT / _stable_preview_name(src_path, f"_{suffix}.png")

    palette = np.array([_hex_to_rgb(color) for color in colors], dtype=np.uint8)

    with rasterio.open(src_path) as src:
        max_dim = max(src.width, src.height)
        scale = 1.0 if max_dim <= 1024 else 1024.0 / max_dim
        out_h = max(1, int(round(src.height * scale)))
        out_w = max(1, int(round(src.width * scale)))
        labels = src.read(
            1,
            out_shape=(out_h, out_w),
            resampling=rasterio.enums.Resampling.nearest,
        ).astype(np.int32)
        rgb = np.zeros((out_h, out_w, 3), dtype=np.uint8)
        valid = (labels >= 0) & (labels < len(palette))
        rgb[valid] = palette[labels[valid]]
        Image.fromarray(rgb).save(preview_path, format="PNG")
        return {
            "preview_path": str(preview_path.resolve()),
            "preview_url": f"/preview-assets/{preview_path.name}",
            "width": src.width,
            "height": src.height,
            "crs": src.crs.to_string() if src.crs else None,
        }


def build_binary_preview(raster_path: str, changed_color: str = "#FFFFFF", bg_color: str = "#111111") -> dict[str, Any]:
    return build_colorized_label_preview(raster_path, [bg_color, changed_color], suffix="binary")


def _hex_to_rgb(color: str) -> np.ndarray:
    color = color.lstrip("#")
    return np.array([int(color[0:2], 16), int(color[2:4], 16), int(color[4:6], 16)], dtype=np.uint8)


def build_generic_image_preview(image_path: str) -> dict[str, Any]:
    src_path = Path(image_path)
    preview_path = PREVIEW_ROOT / _stable_preview_name(src_path, ".jpg")

    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        width, height = rgb.size
        max_dim = max(width, height)
        scale = 1.0 if max_dim <= 1024 else 1024.0 / max_dim
        out_w = max(1, int(round(width * scale)))
        out_h = max(1, int(round(height * scale)))
        if (out_w, out_h) != (width, height):
            rgb = rgb.resize((out_w, out_h), Image.BILINEAR)
        rgb.save(preview_path, format="JPEG", quality=92)
        return {
            "preview_path": str(preview_path.resolve()),
            "preview_url": f"/preview-assets/{preview_path.name}",
            "width": width,
            "height": height,
            "crs": None,
            "bounds": None,
            "bounds_4326": None,
            "resolution": None,
            "count": 3,
        }
