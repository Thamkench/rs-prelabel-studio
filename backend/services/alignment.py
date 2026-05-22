from __future__ import annotations

from pathlib import Path
from typing import Literal

import rasterio
from rasterio.enums import Resampling
from rasterio.warp import reproject


RESAMPLING_MAP = {
    "nearest": Resampling.nearest,
    "bilinear": Resampling.bilinear,
    "cubic": Resampling.cubic,
}


def align_to_reference(
    source_path: str,
    reference_path: str,
    output_path: str,
    resampling: Literal["nearest", "bilinear", "cubic"] = "bilinear",
) -> str:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(reference_path) as ref, rasterio.open(source_path) as src:
        profile = src.profile.copy()
        profile.update(
            crs=ref.crs,
            transform=ref.transform,
            width=ref.width,
            height=ref.height,
            compress="lzw",
            BIGTIFF="IF_SAFER",
        )

        with rasterio.open(output, "w", **profile) as dst:
            for band in range(1, src.count + 1):
                reproject(
                    source=rasterio.band(src, band),
                    destination=rasterio.band(dst, band),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=ref.transform,
                    dst_crs=ref.crs,
                    resampling=RESAMPLING_MAP.get(resampling, Resampling.bilinear),
                )

    return str(output.resolve())
