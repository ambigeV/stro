"""Single-task inverse GP: one independent VanillaGP per (task, dimension) for (weight -> x_dim). From multi_main single_hadamard_parallel (inverse direction)."""
from __future__ import annotations
from typing import Sequence, List, Tuple
import torch
import gpytorch

from stro.state.task_state import TaskState
from stro.surrogates.base import InverseSurrogateBase
from stro.surrogates.gp import VanillaGP
from stro.surrogates.forward_gp import _train_gp
from stro.utils.pareto import extract_pareto_weights_and_solutions


class SingleTaskInverseGP(InverseSurrogateBase):
    """
    Inverse surrogate: map (weight, task_id) -> (mean, std) for x.
    One independent VanillaGP per (task_id, dimension): (w) -> x_dim. No task correlation.
    Matches multi_main single_hadamard_parallel for inverse (STGP mode in _compute_rmse).
    """

    def __init__(
        self,
        train_iter: int = 200,
        if_align: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self.train_iter = train_iter
        self.if_align = if_align
        self.device = device or torch.device("cpu")
        self._model_list: List[VanillaGP] = []
        self._likelihood_list: List[gpytorch.likelihoods.GaussianLikelihood] = []
        self._n_tasks = 0
        self._sol_dim = 0

    def fit(self, states: Sequence[TaskState]) -> None:
        """Build (w, x) from Pareto per task; train one VanillaGP per (task_id, dim) on (w, x_dim)."""
        self._model_list = []
        self._likelihood_list = []
        n_tasks = len(states)
        if n_tasks == 0:
            self._sol_dim = 0
            return
        self._sol_dim = states[0].X.shape[1]
        w_list: List[torch.Tensor] = []
        x_list: List[torch.Tensor] = []
        for task_id in range(n_tasks):
            s = states[task_id]
            X = s.X.to(self.device)
            Y = s.Y.to(self.device)
            out = extract_pareto_weights_and_solutions(X, Y, if_align=self.if_align)
            if out is None:
                w_list.append(torch.zeros(1, Y.shape[1], device=self.device))
                x_list.append(torch.zeros(1, X.shape[1], device=self.device))
            else:
                w, x = out
                w_list.append(w.to(self.device))
                x_list.append(x.to(self.device))
        for task_id in range(n_tasks):
            w = w_list[task_id]
            x = x_list[task_id]
            for dim in range(self._sol_dim):
                y = x[:, dim] if x.dim() > 1 else x.squeeze(-1)
                lik = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
                model = VanillaGP(w, y, lik).to(self.device)
                _train_gp(model, lik, w, y, self.train_iter)
                self._model_list.append(model)
                self._likelihood_list.append(lik)
        self._n_tasks = n_tasks

    def predict(self, task_id: int, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """W: (K, m). Returns (mean (K, d), std (K, d)) using independent GP per (task_id, dim)."""
        W = W.to(self.device)
        K = W.shape[0]
        d = self._sol_dim
        if not self._model_list:
            mean = torch.full((K, d), 0.5, device=self.device, dtype=W.dtype)
            std = torch.full((K, d), 0.1, device=self.device, dtype=W.dtype)
            return mean, std
        means: List[torch.Tensor] = []
        stds: List[torch.Tensor] = []
        for dim in range(d):
            idx = task_id * self._sol_dim + dim
            model = self._model_list[idx]
            likelihood = self._likelihood_list[idx]
            model.eval()
            likelihood.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                pred = likelihood(model(W))
            means.append(pred.mean.detach().unsqueeze(1))
            stds.append(pred.variance.clamp_min(1e-12).sqrt().detach().unsqueeze(1))
        mean = torch.cat(means, dim=1)
        std = torch.cat(stds, dim=1)
        return mean, std
