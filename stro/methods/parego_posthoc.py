# stro/methods/parego_posthoc.py
"""ParEGO posthoc: forward-only method, no inverse for proposal. Posthoc inverse can be fitted elsewhere for evaluation (e.g. RMSE)."""
from __future__ import annotations
from typing import Sequence, Optional
import torch

from stro.methods.base import MTOMethodBase
from stro.state.task_state import TaskState
from stro.surrogates.base import ForwardSurrogateBase, InverseSurrogateBase


class ParEGOPosthoc(MTOMethodBase):
    """
    ParEGO-style method: propose next x by minimizing forward LCB (single-task GP).
    Weight vector is handled internally by the forward surrogate (Dirichlet each fit).
    No inverse model used for proposal; a posthoc loop can fit an inverse at selected
    iterations for evaluation-only (e.g. RMSE on Pareto front).
    """

    def __init__(
        self,
        opt_iter: int = 200,
        num_restart: int = 8,
    ) -> None:
        self.opt_iter = opt_iter
        self.num_restart = num_restart

    def propose_next_x(
        self,
        task_id: int,
        states: Sequence[TaskState],
        forward: ForwardSurrogateBase,
        inverse: Optional[InverseSurrogateBase],
    ) -> torch.Tensor:
        """Propose next x for task_id via forward.next_sample (ForwardSurrogateBase)."""
        sol_dim = states[task_id].X.shape[1]
        return forward.next_sample(
            task_id, sol_dim, self.opt_iter, self.num_restart
        )
