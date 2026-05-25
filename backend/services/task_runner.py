from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import traceback
from typing import Any

from backend.schemas.tasks import TaskMode, TaskStatus
from backend.services.task_store import task_store


class TaskRunner:
    def __init__(self) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rs-prelabel")

    def start_task(self, task_id: str) -> dict[str, Any]:
        task = task_store.get_task(task_id)
        if task is None:
            raise ValueError("task not found")
        if task.status == TaskStatus.RUNNING:
            raise ValueError("task already running")

        task_store.update_task_state(task_id, TaskStatus.PENDING, 0.02, "queued", "任务已进入执行队列")
        if task.mode == TaskMode.SEMANTIC_CHANGE:
            self._executor.submit(self._run_semantic_change_task, task_id)
        elif task.mode == TaskMode.SEGMENTATION:
            self._executor.submit(self._run_segmentation_task, task_id)
        elif task.mode == TaskMode.BUILDING_CHANGE:
            self._executor.submit(self._run_building_change_task, task_id)
        else:
            raise ValueError("当前任务模式尚未接入真实执行")
        return {"task_id": task_id, "status": "queued"}

    def _run_semantic_change_task(self, task_id: str) -> None:
        task = task_store.get_task(task_id)
        if task is None:
            return
        task_store.update_task_state(task_id, TaskStatus.RUNNING, 0.03, "initializing", "开始初始化语义变化检测任务")

        config_path = task.artifacts.get("pipeline_config_path")
        if not config_path:
            task_store.update_task_state(task_id, TaskStatus.FAILED, 0.0, "failed", "缺少 pipeline_config_path")
            return

        def progress_callback(stage: str, progress: float, message: str) -> None:
            task_store.update_task_state(task_id, TaskStatus.RUNNING, progress, stage, message)

        try:
            from backend.services.pipelines.semantic_change_pipeline import (
                load_pipeline_config,
                run_semantic_change_pipeline,
            )

            config = load_pipeline_config(config_path)
            result = run_semantic_change_pipeline(config, progress_callback=progress_callback)
            task_store.set_task_runtime_result(task_id, result)
            task_store.update_task_state(task_id, TaskStatus.COMPLETED, 1.0, "completed", "语义变化检测完成")
        except Exception as exc:
            task_store.set_task_error(task_id, str(exc))
            task_store.set_task_runtime_field(task_id, "traceback", traceback.format_exc())
            task_store.update_task_state(task_id, TaskStatus.FAILED, 1.0, "failed", f"任务失败: {exc}")

    def _run_segmentation_task(self, task_id: str) -> None:
        task = task_store.get_task(task_id)
        if task is None:
            return
        task_store.update_task_state(task_id, TaskStatus.RUNNING, 0.03, "initializing", "开始初始化语义分割任务")
        config_path = task.artifacts.get("pipeline_config_path")
        if not config_path:
            task_store.update_task_state(task_id, TaskStatus.FAILED, 0.0, "failed", "缺少 pipeline_config_path")
            return

        def progress_callback(stage: str, progress: float, message: str) -> None:
            task_store.update_task_state(task_id, TaskStatus.RUNNING, progress, stage, message)

        try:
            from backend.services.pipelines.segmentation_pipeline import load_segmentation_config, run_segmentation_pipeline

            config = load_segmentation_config(config_path)
            result = run_segmentation_pipeline(config, progress_callback=progress_callback)
            task_store.set_task_runtime_result(task_id, result)
            task_store.update_task_state(task_id, TaskStatus.COMPLETED, 1.0, "completed", "语义分割完成")
        except Exception as exc:
            task_store.set_task_error(task_id, str(exc))
            task_store.set_task_runtime_field(task_id, "traceback", traceback.format_exc())
            task_store.update_task_state(task_id, TaskStatus.FAILED, 1.0, "failed", f"任务失败: {exc}")

    def _run_building_change_task(self, task_id: str) -> None:
        task = task_store.get_task(task_id)
        if task is None:
            return
        task_store.update_task_state(task_id, TaskStatus.RUNNING, 0.03, "initializing", "开始初始化建筑变化检测任务")
        config_path = task.artifacts.get("pipeline_config_path")
        if not config_path:
            task_store.update_task_state(task_id, TaskStatus.FAILED, 0.0, "failed", "缺少 pipeline_config_path")
            return

        def progress_callback(stage: str, progress: float, message: str) -> None:
            task_store.update_task_state(task_id, TaskStatus.RUNNING, progress, stage, message)

        try:
            from backend.services.pipelines.building_change_pipeline import (
                load_building_change_config,
                run_building_change_pipeline,
            )

            config = load_building_change_config(config_path)
            result = run_building_change_pipeline(config, progress_callback=progress_callback)
            task_store.set_task_runtime_result(task_id, result)
            task_store.update_task_state(task_id, TaskStatus.COMPLETED, 1.0, "completed", "建筑变化检测完成")
        except Exception as exc:
            task_store.set_task_error(task_id, str(exc))
            task_store.set_task_runtime_field(task_id, "traceback", traceback.format_exc())
            task_store.update_task_state(task_id, TaskStatus.FAILED, 1.0, "failed", f"任务失败: {exc}")


task_runner = TaskRunner()
