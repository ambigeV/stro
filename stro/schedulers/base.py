# stro/schedulers/base.py
from __future__ import annotations
from typing import Protocol, Sequence
from stro.state.task_state import TaskState

class SchedulerBase(Protocol):
    def next_task(self, states: Sequence[TaskState]) -> int:
        """Return the next task_id to advance by one evaluation."""
        ...
