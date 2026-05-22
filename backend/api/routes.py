from __future__ import annotations

from fastapi import APIRouter, HTTPException

from backend.schemas.tasks import AppBootstrap, TaskCreate, TaskMode
from backend.api.uploads import router as upload_router
from backend.services.catalog import DEFAULT_FORM, MERGE_METHODS, OUTPUT_FORMATS, REMOTE_SENSING_PRESETS, TASK_MODES
from backend.services.task_runner import task_runner
from backend.services.task_store import task_store


router = APIRouter()
router.include_router(upload_router)


@router.get("/bootstrap", response_model=AppBootstrap)
async def bootstrap() -> AppBootstrap:
    return AppBootstrap(
        task_modes=TASK_MODES,
        presets=REMOTE_SENSING_PRESETS,
        output_formats=OUTPUT_FORMATS,
        merge_methods=MERGE_METHODS,
        default_form=DEFAULT_FORM,
    )


@router.get("/tasks")
async def list_tasks() -> list[dict]:
    return [task.model_dump(mode="json") for task in task_store.list_tasks()]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict:
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="task not found")
    return task.model_dump(mode="json")


@router.post("/tasks")
async def create_task(payload: TaskCreate) -> dict:
    task = task_store.create_task(payload)
    return task.model_dump(mode="json")


@router.post("/tasks/alignment")
async def create_alignment_task(payload: TaskCreate) -> dict:
    payload.mode = TaskMode.ALIGNMENT
    task = task_store.create_task(payload)
    return task.model_dump(mode="json")


@router.post("/tasks/{task_id}/start")
async def start_task(task_id: str) -> dict:
    task = task_store.get_task(task_id)
    if not task:
        raise HTTPException(status_code=404, detail="task not found")
    try:
        return task_runner.start_task(task_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
