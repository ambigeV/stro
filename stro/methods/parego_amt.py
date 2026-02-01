# stro/methods/parego_amt.py
"""ParEGO-AMT: single-task forward GP + AMT (ProbabilisticModel per task, MixtureModel) to enrich candidate set. Replicates refine_new AMT post-processing."""
from __future__ import annotations
import math
from typing import Sequence, Optional, List, Any
import torch
import numpy as np

from stro.methods.base import MTOMethodBase
from stro.state.task_state import TaskState
from stro.surrogates.base import ForwardSurrogateBase, InverseSurrogateBase
from stro.utils.pareto import extract_pareto_solutions_with_front_topping
from stro.utils.scalarization import chebyshev_scalarize


class ParEGOAMT(MTOMethodBase):
    """
    ParEGO with Adaptive Model Transfer (AMT): forward is single-task GP.
    Each round we build AMT from Pareto sets (with front topping until >= min_points),
    then propose: ParEGO next_sample + offspring from MixtureModel(amt_models), score with forward LCB, return best.
    No inverse surrogate; AMT is built inside the method from states.
    """

    def __init__(
        self,
        opt_iter: int = 200,
        num_restart: int = 8,
        min_points: int = 5,
        n_offspring: int = 500,
        model_type: str = "mvarnorm",
        elite_rate: float = 0.1,
        cheby_weight: float = 0.05,
    ) -> None:
        self.opt_iter = opt_iter
        self.num_restart = num_restart
        self.min_points = min_points
        self.n_offspring = n_offspring
        self.model_type = model_type
        self.elite_rate = elite_rate
        self.cheby_weight = cheby_weight

    def _extract_elite_solutions(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        weight: torch.Tensor,
    ) -> np.ndarray | None:
        """Top elite_rate solutions by Tchebycheff scalarization; at least min_points (threshold 5)."""
        n = X.shape[0]
        if n < 2:
            return None
        scalar = chebyshev_scalarize(Y, weight, rho=self.cheby_weight)
        n_elite = min(n, max(math.ceil(self.elite_rate * n), self.min_points))
        n_elite = max(2, n_elite)
        _, idx = torch.sort(scalar, dim=0)
        elite_idx = idx[:n_elite].squeeze(-1)
        solutions_np = X[elite_idx].cpu().numpy().astype(np.float64)
        return solutions_np

    def _build_amt_from_states(
        self,
        states: Sequence[TaskState],
        forward: Optional[ForwardSurrogateBase] = None,
    ) -> tuple[List[Any], List[np.ndarray]]:
        """Build amt_model_list and distribution_solution_list. Uses elite selection when weight available, else Pareto+front topping."""
        from stro.surrogates.ProbabilisticModel import ProbabilisticModel

        n_tasks = len(states)
        amt_model_list: List[Any] = []
        distribution_solution_list: List[np.ndarray] = []
        weight = None
        if forward is not None:
            fn = getattr(forward, "get_current_weight", None)
            if callable(fn):
                weight = fn()
        for task_id in range(n_tasks):
            X = states[task_id].X
            Y = states[task_id].Y
            solutions_np = None
            if weight is not None and X.shape[0] >= 2:
                solutions_np = self._extract_elite_solutions(X, Y, weight)
            if solutions_np is None or solutions_np.shape[0] < self.min_points:
                solutions_np = extract_pareto_solutions_with_front_topping(
                    X, Y, min_points=self.min_points
                )
            if solutions_np is None or solutions_np.shape[0] < self.min_points:
                solutions_np = np.clip(
                    np.random.rand(self.min_points, X.shape[1]).astype(np.float64), 0.0, 1.0
                )
            distribution_solution_list.append(solutions_np)
            prob_model = ProbabilisticModel(self.model_type)
            prob_model.buildModel(solutions=solutions_np)
            amt_model_list.append(prob_model)
        return amt_model_list, distribution_solution_list

    def propose_next_x(
        self,
        task_id: int,
        states: Sequence[TaskState],
        forward: ForwardSurrogateBase,
        inverse: Optional[InverseSurrogateBase],
    ) -> torch.Tensor:
        """ParEGO proposal + AMT offspring, score with forward LCB, return best."""
        sol_dim = states[task_id].X.shape[1]
        device = states[task_id].X.device
        dtype = states[task_id].X.dtype

        amt_model_list, distribution_solution_list = self._build_amt_from_states(states, forward=forward)

        params = forward.next_sample(
            task_id, sol_dim, self.opt_iter, self.num_restart
        )
        if params.dim() == 1:
            params = params.unsqueeze(0)

        from stro.surrogates.ProbabilisticModel import MixtureModel

        mix_model = MixtureModel(amt_model_list, task_id=task_id + 1)
        mix_model.createTable(
            distribution_solution_list[task_id], True, self.model_type
        )
        mix_model.EMstacking()
        mix_model.mutate()
        offspring_np = mix_model.sample(self.n_offspring)
        offspring = torch.from_numpy(offspring_np).float().to(device=device, dtype=dtype)
        candidates = torch.cat([params, offspring], dim=0)
        candidates = candidates.clamp(0.0, 1.0)

        scores = forward.score(task_id, candidates)
        best_idx = scores.argmin().item()
        return candidates[best_idx]

    def get_task_relation_matrix(
        self,
        states: Sequence[TaskState],
        forward: Optional[ForwardSurrogateBase] = None,
    ) -> torch.Tensor | None:
        """(K, K) row i = synergy to target i (vec_j = synergy from task j to i). Built by stacking columns per target."""
        import torch as _torch
        from stro.surrogates.ProbabilisticModel import MixtureModel

        n_tasks = len(states)
        if n_tasks == 0:
            return None
        amt_model_list, distribution_solution_list = self._build_amt_from_states(states, forward=forward)
        device = states[0].X.device
        cols = []
        for i in range(n_tasks):
            mix_model = MixtureModel(amt_model_list, task_id=i + 1)
            mix_model.createTable(distribution_solution_list[i], True, self.model_type)
            mix_model.EMstacking()
            alpha = _torch.from_numpy(mix_model.alpha).float().to(device)
            cols.append(alpha)
        matrix = _torch.stack(cols, dim=1)
        return matrix.T
