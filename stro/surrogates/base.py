from __future__ import annotations
from typing import Protocol, Sequence, Optional, Tuple
import torch
from stro.state.task_state import TaskState


class ForwardSurrogateBase(Protocol):
    def fit(self, states: Sequence[TaskState]) -> None:
        """Fit/update forward surrogates from current per-task datasets."""
        ...

    def score(self, task_id: int, Xcand: torch.Tensor) -> torch.Tensor:
        """
        Score candidate points for a given task (e.g. LCB or mean of scalarized objective).
        returns: (N,) scores (lower is better for minimization).
        """
        ...

    def next_sample(
        self,
        task_id: int,
        sol_dim: int,
        opt_iter: int,
        num_restart: int,
    ) -> torch.Tensor:
        """
        Propose next x for task_id (e.g. by minimizing score over x: LCB or mean).
        returns: (sol_dim,) tensor in [0, 1].
        """
        ...

class InverseSurrogateBase(Protocol):
    def fit(self, states: Sequence[TaskState]) -> None:
        """Fit/update inverse surrogate that maps (weight, task)->x distribution/params."""
        ...

    def predict(self, task_id: int, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        W: (K, m) weights (or your inverse input)
        returns: (K, d) mean, (K, d) std
        """
        ...
