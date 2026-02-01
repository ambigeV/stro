"""Weight sampling and ParEGO-style Chebyshev scalarization (minimal, self-contained)."""
from __future__ import annotations
import torch
import numpy as np


def sample_weight(n_obj: int, size: int = 1, device: torch.device | None = None) -> torch.Tensor:
    """
    Sample weight vector(s) from Dirichlet(1,...,1). One weight per (round/iteration).

    n_obj: number of objectives
    size: number of weight vectors (default 1)
    returns: (size, n_obj) float tensor, non-negative, rows sum to 1
    """
    w = np.random.dirichlet(np.ones(n_obj), size=size).astype(np.float32)
    t = torch.from_numpy(w)
    if device is not None:
        t = t.to(device)
    return t


def chebyshev_scalarize(Y: torch.Tensor, weight: torch.Tensor, rho: float = 0.05) -> torch.Tensor:
    """
    ParEGO-style Chebyshev scalarization: max(w*y) + rho * sum(w*y).

    Matches: train_y = max(temp_y * weight_vector, dim=1).values
             + cheby_weight * sum(temp_y * weight_vector, dim=1)

    Y: (N, m) objectives
    weight: (m,) or (1, m) non-negative weights
    rho: small weight on sum term (cheby_weight)
    returns: (N,) scalar
    """
    if weight.ndim == 1:
        weight = weight.unsqueeze(0)
    wY = Y * weight
    return wY.max(dim=1).values + rho * wY.sum(dim=1)
