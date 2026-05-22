from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class AdapterResult:
    artifacts: dict[str, str]
    metadata: dict[str, Any]


class BaseAdapter(ABC):
    """Business-level adapter boundary.

    The backend should depend on task capabilities instead of third-party
    internals such as SAM3 modules or SegEarth-OV3 subcomponents.
    """

    engine_root = Path("seg2change")

    @abstractmethod
    def run(self, payload: dict[str, Any]) -> AdapterResult:
        raise NotImplementedError
