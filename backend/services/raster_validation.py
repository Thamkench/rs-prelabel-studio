from __future__ import annotations

from pathlib import Path

from PIL import Image
import rasterio
from rasterio.windows import Window


def validate_raster_readable(path: str, label: str = "输入影像") -> None:
    src_path = Path(path)
    if not src_path.exists():
        raise ValueError(f"{label}不存在: {src_path}")
    if not src_path.is_file():
        raise ValueError(f"{label}不是有效文件: {src_path}")

    try:
        with rasterio.open(src_path) as src:
            if src.count <= 0 or src.width <= 0 or src.height <= 0:
                raise ValueError(f"{label}元数据异常: {src_path}")
            src.read(1, window=Window(0, 0, 1, 1), boundless=True)
    except Exception as exc:
        raise ValueError(f"{label}不可读: {src_path} ({exc})") from exc


def validate_image_readable(path: str, label: str = "输入影像") -> None:
    src_path = Path(path)
    if not src_path.exists():
        raise ValueError(f"{label}不存在: {src_path}")
    if not src_path.is_file():
        raise ValueError(f"{label}不是有效文件: {src_path}")

    try:
        validate_raster_readable(path, label)
        return
    except ValueError:
        pass

    try:
        with Image.open(src_path) as img:
            img.verify()
        with Image.open(src_path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError(f"{label}尺寸异常: {src_path}")
    except Exception as exc:
        raise ValueError(f"{label}不可读: {src_path} ({exc})") from exc
