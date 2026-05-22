from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field, model_validator


class TaskMode(str, Enum):
    SEGMENTATION = "segmentation"
    BUILDING_CHANGE = "building_change"
    SEMANTIC_CHANGE = "semantic_change"
    ALIGNMENT = "alignment"


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class PromptClass(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    display_name: str = Field(..., min_length=1, max_length=64)
    color: str = Field(default="#3C96FF", min_length=4, max_length=16)
    prompts: list[str] = Field(default_factory=list)
    enabled: bool = True
    source: str = Field(default="custom")


class TaskOutputs(BaseModel):
    output_formats: list[str] = Field(default_factory=lambda: ["geotiff", "geojson", "shp"])
    save_tiles: bool = False
    vector_format: list[str] = Field(default_factory=lambda: ["geojson", "shp"])


class TilingConfig(BaseModel):
    tile_size: int = Field(default=512, ge=128, le=4096)
    overlap: int = Field(default=0, ge=0, le=2048)
    merge_method: str = Field(default="gaussian")
    min_area_px: int = Field(default=100, ge=0)
    simplify_tolerance: float = Field(default=0.0, ge=0.0)

    @model_validator(mode="after")
    def validate_overlap(self) -> "TilingConfig":
        if self.overlap >= self.tile_size:
            raise ValueError("overlap 必须小于 tile_size")
        return self


class AlignmentOptions(BaseModel):
    enabled: bool = False
    reference_image: Optional[str] = None
    resampling: str = "bilinear"
    target_crs: Optional[str] = None


class TaskCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    mode: TaskMode
    image_a: Optional[str] = None
    image_b: Optional[str] = None
    classes: list[PromptClass] = Field(default_factory=list)
    preset_id: Optional[str] = None
    tiling: TilingConfig = Field(default_factory=TilingConfig)
    outputs: TaskOutputs = Field(default_factory=TaskOutputs)
    alignment: AlignmentOptions = Field(default_factory=AlignmentOptions)
    notes: str = ""

    @model_validator(mode="after")
    def validate_images(self) -> "TaskCreate":
        if self.mode == TaskMode.ALIGNMENT:
            if not self.image_a or not self.image_b:
                raise ValueError("alignment 任务需要同时提供 image_a 和 image_b")
            return self

        if not self.image_a:
            raise ValueError("必须提供 image_a")

        if self.mode in {TaskMode.BUILDING_CHANGE, TaskMode.SEMANTIC_CHANGE} and not self.image_b:
            raise ValueError("双时相任务必须提供 image_b")

        return self


class TaskRecord(TaskCreate):
    id: str
    status: TaskStatus
    progress: float = 0.0
    created_at: datetime
    updated_at: datetime
    stage: str = "queued"
    message: str = ""
    artifacts: dict[str, str] = Field(default_factory=dict)
    runtime: dict[str, Any] = Field(default_factory=dict)


class TaskSummary(BaseModel):
    id: str
    name: str
    mode: TaskMode
    status: TaskStatus
    progress: float
    created_at: datetime
    stage: str
    message: str


class AppBootstrap(BaseModel):
    task_modes: list[dict]
    presets: list[dict]
    output_formats: list[dict]
    merge_methods: list[dict]
    default_form: dict
