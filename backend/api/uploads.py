from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

router = APIRouter()

UPLOAD_ROOT = Path("uploads")
UPLOAD_ROOT.mkdir(exist_ok=True)


@router.post("/uploads")
async def upload_file(file: UploadFile = File(...)) -> dict:
    filename = file.filename or "uploaded_file"
    suffix = Path(filename).suffix.lower()
    if suffix not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="只支持 .tif 或 .tiff 文件")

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
    preview = None
    try:
        from backend.services.raster_preview import build_raster_preview

        preview = build_raster_preview(str(target_path))
    except Exception:
        preview = None

    return {
      "filename": target_path.name,
      "path": str(target_path.resolve()),
      "size": len(content),
      "preview": preview,
    }
