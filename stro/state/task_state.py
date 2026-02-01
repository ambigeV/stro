from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import torch

@dataclass
class TaskState:
    task_id: int
    X: torch.Tensor                 # (n, d)
    Y: torch.Tensor                 # (n, m)
    budget: int = 0                 # number of evaluations
    max_budget: Optional[int] = None
    # K-vector: relationship to all tasks (including self). Set by MTO from forward/method task-relation matrix.
    task_relation: Optional[torch.Tensor] = None  # (K,) when set

    def __post_init__(self) -> None:
        if self.budget == 0:
            self.budget = int(self.X.shape[0])

    def add_observation(self, x_new: torch.Tensor, y_new: torch.Tensor) -> None:
        """
        x_new: (1, d) or (d,)
        y_new: (1, m) or (m,)
        """
        if x_new.ndim == 1:
            x_new = x_new.unsqueeze(0)
        if y_new.ndim == 1:
            y_new = y_new.unsqueeze(0)
        self.X = torch.cat([self.X, x_new], dim=0)
        self.Y = torch.cat([self.Y, y_new], dim=0)
        self.budget += 1

    def is_done(self) -> bool:
        return self.max_budget is not None and self.budget >= self.max_budget
