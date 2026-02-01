from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol, Optional, Tuple
import torch

class Problem(Protocol):
    """A single task problem."""
    name: str
    n_dim: int
    n_obj: int

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, d) float tensor in [0,1] (or your domain)
        returns: (N, m) objectives tensor
        """
        ...
