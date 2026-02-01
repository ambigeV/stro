# stro/schedulers/async_.py
from __future__ import annotations
from typing import Sequence
from stro.state.task_state import TaskState
import torch

class AsyncScheduler:
    """Simple default: always pick the task with smallest budget (that isn't done)."""
    def next_task(self, states: Sequence[TaskState]) -> int:
        candidates = [s for s in states if not s.is_done()]
        if not candidates:
            raise StopIteration("All tasks are done.")
        budgets = torch.tensor([s.budget for s in candidates], dtype=torch.long)
        pick = int(torch.argmin(budgets).item())
        return candidates[pick].task_id
