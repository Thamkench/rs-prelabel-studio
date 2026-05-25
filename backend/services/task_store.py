from __future__ import annotations

from datetime import datetime
from threading import Lock
from typing import Optional
from uuid import uuid4

from adapters.building_change import BuildingChangeAdapter
from adapters.segmentation import SegmentationAdapter
from adapters.semantic_change import SemanticChangeAdapter
from backend.schemas.tasks import TaskCreate, TaskMode, TaskRecord, TaskStatus, TaskSummary
from backend.services.raster_validation import validate_image_readable, validate_raster_readable


class TaskStore:
    def __init__(self) -> None:
        self._lock = Lock()
        self._tasks: dict[str, TaskRecord] = {}
        self._adapters = {
            TaskMode.SEGMENTATION: SegmentationAdapter(),
            TaskMode.BUILDING_CHANGE: BuildingChangeAdapter(),
            TaskMode.SEMANTIC_CHANGE: SemanticChangeAdapter(),
        }

    def list_tasks(self) -> list[TaskSummary]:
        with self._lock:
            tasks = sorted(self._tasks.values(), key=lambda item: item.created_at, reverse=True)
            return [
                TaskSummary(
                    id=task.id,
                    name=task.name,
                    mode=task.mode,
                    status=task.status,
                    progress=task.progress,
                    created_at=task.created_at,
                    stage=task.stage,
                    message=task.message,
                )
                for task in tasks
            ]

    def get_task(self, task_id: str) -> Optional[TaskRecord]:
        with self._lock:
            return self._tasks.get(task_id)

    def create_task(self, payload: TaskCreate) -> TaskRecord:
        self._validate_task_inputs(payload)
        now = datetime.utcnow()
        task_id = uuid4().hex[:12]
        stage = "alignment_queued" if payload.alignment.enabled else "queued"
        message = self._default_message(payload.mode, payload.alignment.enabled)
        task = TaskRecord(
            id=task_id,
            status=TaskStatus.PENDING,
            progress=0.0,
            created_at=now,
            updated_at=now,
            stage=stage,
            message=message,
            artifacts=self._build_default_artifacts(task_id, payload.mode),
            **payload.model_dump(),
        )
        prepared = self._prepare_task_runtime(task)
        if prepared:
            task.artifacts.update(prepared.artifacts)
            task.runtime.update(prepared.metadata)
            task.stage = "prepared"
            task.message = self._prepared_message(payload.mode)
        with self._lock:
            self._tasks[task_id] = task
        return task

    def update_task_state(
        self,
        task_id: str,
        status: TaskStatus,
        progress: float,
        stage: str,
        message: str,
    ) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.status = status
            task.progress = progress
            task.stage = stage
            task.message = message
            task.updated_at = datetime.utcnow()

    def set_task_runtime_result(self, task_id: str, result: dict) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.runtime["result"] = result
            task.updated_at = datetime.utcnow()

    def set_task_error(self, task_id: str, error_message: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.runtime["error"] = error_message
            task.updated_at = datetime.utcnow()

    def set_task_runtime_field(self, task_id: str, key: str, value) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            task.runtime[key] = value
            task.updated_at = datetime.utcnow()

    def _prepare_task_runtime(self, task: TaskRecord):
        adapter = self._adapters.get(task.mode)
        if adapter is None:
            return None
        payload = task.model_dump(mode="python")
        payload["task_id"] = task.id
        return adapter.run(payload)

    @staticmethod
    def _default_message(mode: TaskMode, alignment_enabled: bool) -> str:
        if alignment_enabled:
            return "等待开始影像对齐与重采样"
        if mode == TaskMode.SEGMENTATION:
            return "任务已创建，等待开始单期分割"
        if mode == TaskMode.BUILDING_CHANGE:
            return "任务已创建，等待开始建筑变化检测"
        if mode == TaskMode.SEMANTIC_CHANGE:
            return "任务已创建，等待开始语义变化检测"
        return "任务已创建"

    @staticmethod
    def _prepared_message(mode: TaskMode) -> str:
        if mode == TaskMode.SEGMENTATION:
            return "已生成单期分割任务的类别配置，等待接入真实推理执行。"
        if mode == TaskMode.BUILDING_CHANGE:
            return "已生成建筑变化任务骨架，等待接入真实推理执行。"
        if mode == TaskMode.SEMANTIC_CHANGE:
            return "已生成语义变化任务的六类模板子集和运行配置。"
        return "任务已准备完成。"

    @staticmethod
    def _validate_task_inputs(payload: TaskCreate) -> None:
        image_modes = {TaskMode.SEGMENTATION, TaskMode.BUILDING_CHANGE, TaskMode.SEMANTIC_CHANGE}
        validator = validate_image_readable if payload.mode in image_modes else validate_raster_readable
        if payload.image_a:
            validator(payload.image_a, "影像 A")
        if payload.mode in {TaskMode.BUILDING_CHANGE, TaskMode.SEMANTIC_CHANGE, TaskMode.ALIGNMENT} and payload.image_b:
            validator(payload.image_b, "影像 B")

    @staticmethod
    def _build_default_artifacts(task_id: str, mode: TaskMode) -> dict[str, str]:
        prefix = f"outputs/{task_id}"
        artifacts = {
            "preview": f"{prefix}/preview.png",
            "report": f"{prefix}/summary.json",
        }
        if mode == TaskMode.SEGMENTATION:
            artifacts["label_raster"] = f"{prefix}/segmentation_label.tif"
            artifacts["vector"] = f"{prefix}/segmentation.geojson"
        elif mode == TaskMode.BUILDING_CHANGE:
            artifacts["change_raster"] = f"{prefix}/building_change.tif"
            artifacts["vector"] = f"{prefix}/building_change.shp"
        elif mode == TaskMode.SEMANTIC_CHANGE:
            artifacts["seg_t1"] = f"{prefix}/seg_t1.tif"
            artifacts["seg_t2"] = f"{prefix}/seg_t2.tif"
            artifacts["binary_change"] = f"{prefix}/binary_change.tif"
            artifacts["semantic_change"] = f"{prefix}/semantic_change.geojson"
        else:
            artifacts["aligned_a"] = f"{prefix}/aligned_t1.tif"
            artifacts["aligned_b"] = f"{prefix}/aligned_t2.tif"
        return artifacts


task_store = TaskStore()
