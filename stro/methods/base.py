from __future__ import annotations
from typing import Protocol, Sequence, Optional
import torch
from stro.state.task_state import TaskState
from stro.surrogates.base import ForwardSurrogateBase, InverseSurrogateBase

class MTOMethodBase(Protocol):
    def propose_next_x(
        self,
        task_id: int,
        states: Sequence[TaskState],
        forward: ForwardSurrogateBase,
        inverse: Optional[InverseSurrogateBase],
    ) -> torch.Tensor:
        """
        returns: (d,) or (1,d) tensor for the next evaluation on task_id
        """
        ...
