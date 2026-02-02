"""Pareto front extraction and weight computation for inverse MTGP (from refine_new / multi_main)."""
from __future__ import annotations
import torch
import numpy as np

from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting


def non_dominated_indices(Y: torch.Tensor) -> torch.Tensor:
    """
    Indices of rows that are on the Pareto front (minimization).
    Y: (n, m) objectives; returns 1-d long tensor of indices.
    Uses pymoo NonDominatedSorting (first front only).
    """
    if Y.shape[0] == 0:
        return torch.zeros(0, dtype=torch.long, device=Y.device)
    nds = NonDominatedSorting()
    idx_nds = nds.do(Y.cpu().numpy())
    if not idx_nds:
        return torch.zeros(0, dtype=torch.long, device=Y.device)
    return torch.from_numpy(idx_nds[0]).to(device=Y.device)


def non_dominated_fronts(Y: torch.Tensor) -> list[torch.Tensor]:
    """
    Non-dominated sorting: return list of fronts (minimization).
    fronts[0] = Pareto front indices, fronts[1] = second front, etc.
    Y: (n, m) objectives; returns list of 1-d long tensors of indices.
    Uses pymoo NonDominatedSorting.
    """
    if Y.shape[0] == 0:
        return []
    nds = NonDominatedSorting()
    idx_nds = nds.do(Y.cpu().numpy())
    device = Y.device
    return [torch.from_numpy(f).to(device=device) for f in idx_nds]


def pareto_weights(
    pareto_obj: torch.Tensor,
    pareto_sol: torch.Tensor,
    if_align: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Map Pareto (objectives, solutions) to (weights, solutions) for inverse learning.
    Matches refine_new._pareto_weights: weights sum to 1 per row.
    pareto_obj: (n, m), pareto_sol: (n, d).
    Returns: (weights (n, m), solutions (n, d)).
    """
    pareto_min = torch.min(pareto_obj, dim=0).values.unsqueeze(0)
    if if_align:
        pareto_delta = pareto_obj + 1e-10
    else:
        pareto_delta = pareto_obj + 1e-10 - pareto_min
    pareto_sum = torch.sum(pareto_delta, dim=1).unsqueeze(1)
    weights = pareto_delta / pareto_sum
    return weights, pareto_sol


def extract_pareto_weights_and_solutions(
    X: torch.Tensor,
    Y: torch.Tensor,
    if_align: bool = False,
    min_points: int = 2,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """
    From (X, Y) for one task, get Pareto (and near-Pareto) rows then (weights, solutions).
    If the first front has fewer than min_points points, adds the second front, then
    third, etc., until we have at least min_points (or run out of points).
    X: (n, d), Y: (n, m). Returns (w (n_used, m), x (n_used, d)) or None if total < min_points.
    """
    if X.shape[0] < min_points:
        return None
    fronts = non_dominated_fronts(Y)
    if not fronts:
        return None
    # Collect indices from front 0, then 1, ... until we have at least min_points
    idx_list: list[torch.Tensor] = []
    n_collected = 0
    for front in fronts:
        idx_list.append(front)
        n_collected += front.shape[0]
        if n_collected >= min_points:
            break
    if n_collected < min_points:
        return None
    idx = torch.cat(idx_list, dim=0)
    y_used = Y[idx]
    x_used = X[idx]
    # Normalize objectives for weight computation (refine_new style) on the combined set
    y_min = y_used.min(dim=0).values.unsqueeze(0)
    y_max = y_used.max(dim=0).values.unsqueeze(0)
    norm_y = (y_used - y_min) / (y_max - y_min + 1e-10)
    w, x = pareto_weights(norm_y, x_used, if_align=if_align)
    return w, x


def extract_pareto_solutions_with_front_topping(
    X: torch.Tensor,
    Y: torch.Tensor,
    min_points: int = 2,
) -> np.ndarray | None:
    """
    From (X, Y) for one task, get solution matrix (Pareto + next fronts until >= min_points).
    For AMT: fit ProbabilisticModel on the returned solutions.
    X: (n, d), Y: (n, m). Returns (n_used, d) numpy float or None if total < min_points.
    """
    if X.shape[0] < min_points:
        return None
    fronts = non_dominated_fronts(Y)
    if not fronts:
        return None
    idx_list: list[torch.Tensor] = []
    n_collected = 0
    for front in fronts:
        idx_list.append(front)
        n_collected += front.shape[0]
        if n_collected >= min_points:
            break
    if n_collected < min_points:
        return None
    idx = torch.cat(idx_list, dim=0)
    x_used = X[idx].cpu().numpy().astype(np.float64)
    return x_used


def extract_pareto_solutions_whole_fronts_min_size(
    X: torch.Tensor,
    Y: torch.Tensor,
    min_size: int = 12,
) -> np.ndarray | None:
    """
    Non-dominated sort; add whole fronts to the solution set (one front at a time)
    until the set has size >= min_size. Never adds a partial front.
    X: (n, d), Y: (n, m). Returns (n_used, d) numpy float or None if no points.
    """
    if X.shape[0] == 0:
        return None
    fronts = non_dominated_fronts(Y)
    if not fronts:
        return None
    idx_list: list[torch.Tensor] = []
    n_collected = 0
    for front in fronts:
        idx_list.append(front)
        n_collected += front.shape[0]
        if n_collected >= min_size:
            break
    idx = torch.cat(idx_list, dim=0)
    x_used = X[idx].cpu().numpy().astype(np.float64)
    return x_used
