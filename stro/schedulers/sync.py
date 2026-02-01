# stro/schedulers/sync.py
from __future__ import annotations
from typing import Sequence
from stro.state.task_state import TaskState
from stro.schedulers.base import SchedulerBase

class SyncScheduler:
    """Not used directly for per-step; sync loop advances all tasks each round."""
    def next_task(self, states: Sequence[TaskState]) -> int:
        raise RuntimeError("SyncScheduler is not used with next_task(); use sync loop.")
