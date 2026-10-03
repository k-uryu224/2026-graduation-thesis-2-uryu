from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping


MetricValue = float | int | str | bool | None


@dataclass(frozen=True)
class TaskOutcome:
    success: bool
    success_frame: int | None
    failure_phase: str | None
    failure_reason: str | None
    metrics: dict[str, MetricValue]


class TaskAdapter(ABC):
    """Task-specific state tracking and success evaluation."""

    @abstractmethod
    def reset(
        self,
        *,
        data: Any,
    ) -> None:
        """Initialize task tracking after simulation reset."""

    @abstractmethod
    def update(
        self,
        *,
        data: Any,
        frame_index: int,
    ) -> Mapping[str, MetricValue]:
        """Update task state after one control frame."""

    @abstractmethod
    def finalize(
        self,
    ) -> TaskOutcome:
        """Return the final task outcome."""
