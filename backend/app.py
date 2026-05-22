from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request

from backend.api.routes import router as api_router
from backend.services.task_store import task_store


ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(
    title="RS Prelabel Studio",
    description="Remote sensing prelabel workbench based on Seg2Change.",
    version="0.2.0",
)

app.include_router(api_router, prefix="/api")
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR / "static")), name="static")
app.mount("/preview-assets", StaticFiles(directory=str(ROOT_DIR / "uploads" / "previews")), name="preview-assets")

templates = Jinja2Templates(directory=str(FRONTEND_DIR / "templates"))


@app.get("/", response_class=HTMLResponse)
async def index(request: Request) -> HTMLResponse:
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"app_title": "RS Prelabel Studio"},
    )
