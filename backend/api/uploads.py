from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from backend.services.raster_validation import validate_image_readable

router = APIRouter()

UPLOAD_ROOT = Path("uploads")
UPLOAD_ROOT.mkdir(exist_ok=True)


@router.post("/uploads")
async def upload_file(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "uploaded_file"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".tif", ".tiff", ".png", ".jpg", ".jpeg"}:
        raise HTTPException(status_code=400, detail="只支持 .tif、.tiff、.png、.jpg 或 .jpeg 文件")

    target_path = UPLOAD_ROOT / filename
    if target_path.exists():
        stem = target_path.stem
        ext = target_path.suffix
        index = 1
        while target_path.exists():
            target_path = UPLOAD_ROOT / f"{stem}_{index}{ext}"
            index += 1

    content = await file.read()
    target_path.write_bytes(content)
    try:
        validate_image_readable(str(target_path), "上传影像")
    except ValueError as exc:
        target_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))

    preview = None
    preview_error = None
    try:
        from backend.services.raster_preview import build_generic_image_preview, build_raster_preview

        preview = build_raster_preview(str(target_path))
    except Exception as exc:
        try:
            preview = build_generic_image_preview(str(target_path))
        except Exception:
            preview = None
            preview_error = str(exc)

    return {
      "filename": target_path.name,
      "path": str(target_path.resolve()),
      "size": len(content),
      "preview": preview,
      "preview_error": preview_error,
    }
