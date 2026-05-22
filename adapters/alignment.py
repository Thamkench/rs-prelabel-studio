from __future__ import annotations

from typing import Any

from adapters.base import AdapterResult, BaseAdapter


class AlignmentAdapter(BaseAdapter):
    def run(self, payload: dict[str, Any]) -> AdapterResult:
        return AdapterResult(
            artifacts={
                "aligned_a": "outputs/placeholder/aligned_t1.tif",
                "aligned_b": "outputs/placeholder/aligned_t2.tif",
            },
            metadata={
                "engine": "local_preprocess",
                "task": "alignment",
                "status": "stub",
                "notes": "下一步在这里接重投影、重采样、配准和同网格检查。",
            },
        )
