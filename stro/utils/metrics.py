"""Quality indicators for multi-objective results (all objectives minimized)."""
from __future__ import annotations
import torch


def igd_plus(front: torch.Tensor, solutions: torch.Tensor) -> float:
    """
    IGD+ (Ishibuchi et al., 2015) for minimization. Lower is better.

    For every reference point z on the front, take the closest solution a under the
    modified distance d+(z, a) = || max(a - z, 0) ||_2, then average over the front.
    Only objectives where the solution is worse than the reference point count, so a
    solution set that weakly dominates the whole front scores 0.

    front:     (n_ref, m) reference Pareto front
    solutions: (n_sol, m) evaluated objective vectors. Dominated points do not change
               the value, so the full evaluation history can be passed as is.
    """
    if front.ndim != 2 or solutions.ndim != 2:
        raise ValueError(
            f"front and solutions must be 2-d, got {tuple(front.shape)} and {tuple(solutions.shape)}"
        )
    if front.shape[1] != solutions.shape[1]:
        raise ValueError(
            f"objective count differs: front has {front.shape[1]}, solutions have {solutions.shape[1]}"
        )
    if front.shape[0] == 0 or solutions.shape[0] == 0:
        raise ValueError("front and solutions must both be non-empty")
    front = front.to(dtype=torch.float64)
    solutions = solutions.to(device=front.device, dtype=torch.float64)
    # (n_ref, n_sol, m): how much worse each solution is than each reference point
    worse_by = (solutions.unsqueeze(0) - front.unsqueeze(1)).clamp_min(0.0)
    dist = worse_by.norm(dim=2)
    return dist.min(dim=1).values.mean().item()
