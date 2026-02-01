"""Inverse MTGP surrogate: (weight, task) -> x distribution. Built from Pareto (w, x) via Hadamard GP per dimension (multi_main.multi_hadamard).
Also InverseTransferTGP: independent GP per (task, dim) + optional TransferGP per task (target, source)."""
from __future__ import annotations
from typing import Sequence, List, Tuple
import torch
import gpytorch

from stro.state.task_state import TaskState
from stro.surrogates.base import InverseSurrogateBase
from stro.surrogates.hadamard_gp import (
    HadamardGPModel,
    TransferGPModel,
    build_inverse_hadamard_models,
    build_inverse_transfer_models_for_target,
    _multi_evaluation,
    _transfer_evaluation,
)
from stro.utils.pareto import extract_pareto_weights_and_solutions


class InverseMTGP(InverseSurrogateBase):
    """
    Inverse surrogate: map (weight, task_id) -> (mean, std) for x.
    Fit: from each task's Pareto set build (w, x), then one Hadamard GP per solution
    dimension (weight + task index -> x_dim). Matches multi_main.multi_hadamard.
    """

    def __init__(
        self,
        train_iter: int = 200,
        if_fixed: bool = False,
        if_noise: bool = False,
        if_align: bool = False,
        device: torch.device | None = None,
    ) -> None:
        self.train_iter = train_iter
        self.if_fixed = if_fixed
        self.if_noise = if_noise
        self.if_align = if_align
        self.device = device or torch.device("cpu")
        self._model_list: List[HadamardGPModel] = []
        self._likelihood_list: List[gpytorch.likelihoods.GaussianLikelihood] = []
        self._task_mask: torch.Tensor | None = None
        self._effective_task_ids: List[int] = []
        self._sol_dim: int = 0

    def fit(self, states: Sequence[TaskState]) -> None:
        """Build (w_list, x_list) from Pareto sets per task, then train Hadamard GP per dimension."""
        self._model_list = []
        self._likelihood_list = []
        self._effective_task_ids = []
        n_tasks = len(states)
        if n_tasks == 0:
            self._task_mask = torch.zeros(n_tasks, device=self.device)
            return

        w_list: List[torch.Tensor] = []
        x_list: List[torch.Tensor] = []
        task_mask = torch.ones(n_tasks, device=self.device)
        for task_id in range(n_tasks):
            s = states[task_id]
            X = s.X.to(self.device)
            Y = s.Y.to(self.device)
            out = extract_pareto_weights_and_solutions(X, Y, if_align=self.if_align)
            if out is None:
                task_mask[task_id] = 0
                w_list.append(torch.zeros(1, Y.shape[1], device=self.device))
                x_list.append(torch.zeros(1, X.shape[1], device=self.device))
            else:
                w, x = out
                w_list.append(w.to(self.device))
                x_list.append(x.to(self.device))

        effective = int(task_mask.sum().item())
        if effective < 2:
            self._task_mask = torch.zeros(n_tasks, device=self.device)
            self._sol_dim = states[0].X.shape[1] if states else 0
            return

        self._effective_task_ids = [i for i in range(n_tasks) if task_mask[i] > 0]
        self._sol_dim = x_list[self._effective_task_ids[0]].shape[1]
        model_list, likelihood_list, task_mask = build_inverse_hadamard_models(
            w_list,
            x_list,
            task_mask,
            training_iter=self.train_iter,
            if_fixed=self.if_fixed,
            if_noise=self.if_noise,
            device=self.device,
        )
        self._model_list = model_list
        self._likelihood_list = likelihood_list
        self._task_mask = task_mask

    def predict(self, task_id: int, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        W: (K, m) weights. Returns (mean (K, d), std (K, d)) for solution x.
        """
        W = W.to(self.device)
        if len(self._model_list) == 0:
            d = self._sol_dim or W.shape[1]
            K = W.shape[0]
            mean = torch.full((K, d), 0.5, device=self.device, dtype=W.dtype)
            std = torch.full((K, d), 0.1, device=self.device, dtype=W.dtype)
            return mean, std

        try:
            effective_idx = self._effective_task_ids.index(task_id)
        except ValueError:
            K, m = W.shape
            d = self._sol_dim
            mean = torch.full((K, d), 0.5, device=self.device, dtype=W.dtype)
            std = torch.full((K, d), 0.1, device=self.device, dtype=W.dtype)
            return mean, std

        K = W.shape[0]
        test_id = torch.full((K, 1), effective_idx, dtype=torch.long, device=self.device)
        means: List[torch.Tensor] = []
        stds: List[torch.Tensor] = []
        for model, likelihood in zip(self._model_list, self._likelihood_list):
            mu, s = _multi_evaluation(model, likelihood, W, test_id)
            means.append(mu.unsqueeze(1))
            stds.append(s.unsqueeze(1))
        mean = torch.cat(means, dim=1)
        std = torch.cat(stds, dim=1)
        return mean, std


class InverseTransferTGP(InverseSurrogateBase):
    """
    Inverse transfer TGP: two-fold training.
    Fold 1: train one ExactBaseGP per (task, dim) — single_hadamard_parallel (if_pair=True).
    Fold 2: for each target task, train (T-1)*D TransferGPs (one per source per dim), init from target.
    Predict: combine target GP with all (T-1) transfer GPs per dim via precision-weighted formula.
    From multi_main single_hadamard_parallel + multi_transfer_parallel (inverse direction).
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
        self._base_models: List[gpytorch.models.ExactGP] = []
        self._base_likelihoods: List[gpytorch.likelihoods.GaussianLikelihood] = []
        # Per target: list of (T-1)*sol_dim (model, lik) — order source_0 dim_0..D-1, source_1 dim_0..D-1, ...
        self._transfer_models: List[List[Tuple[TransferGPModel, gpytorch.likelihoods.GaussianLikelihood]]] = []
        self._n_tasks = 0
        self._sol_dim = 0

    def fit(self, states: Sequence[TaskState]) -> None:
        """Fold 1: one ExactBaseGP per (task, dim). Fold 2: for each target, (T-1)*D TransferGPs (one per source per dim)."""
        from stro.surrogates.gp import ExactBaseGP
        from stro.surrogates.forward_gp import _train_gp

        self._base_models = []
        self._base_likelihoods = []
        self._transfer_models = []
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
        # Fold 1: independent GP per (task, dim)
        for task_id in range(n_tasks):
            for dim in range(self._sol_dim):
                w = w_list[task_id]
                x = x_list[task_id]
                y = x[:, dim] if x.dim() > 1 else x.squeeze(-1)
                lik = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
                model = ExactBaseGP(w, y, lik).to(self.device)
                _train_gp(model, lik, w, y, self.train_iter)
                self._base_models.append(model)
                self._base_likelihoods.append(lik)
        # Fold 2: for each target, (T-1)*D TransferGPs
        if n_tasks >= 2:
            for target_id in range(n_tasks):
                trans_list, trans_lik_list = build_inverse_transfer_models_for_target(
                    w_list,
                    x_list,
                    target_id,
                    self._sol_dim,
                    self._base_models,
                    training_iter=self.train_iter,
                    device=self.device,
                )
                self._transfer_models.append(list(zip(trans_list, trans_lik_list)))
        else:
            self._transfer_models = [[] for _ in range(n_tasks)]
        self._n_tasks = n_tasks

    def predict(self, task_id: int, W: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """W: (K, m). Combine target GP with all (T-1) transfer GPs per dim via precision-weighted formula."""
        W = W.to(self.device)
        K = W.shape[0]
        d = self._sol_dim
        if not self._base_models:
            mean = torch.full((K, d), 0.5, device=self.device, dtype=W.dtype)
            std = torch.full((K, d), 0.1, device=self.device, dtype=W.dtype)
            return mean, std

        n_sources = self._n_tasks - 1
        pair_list = self._transfer_models[task_id] if task_id < len(self._transfer_models) else []

        if not pair_list:
            # No transfer: use base only
            means, stds = [], []
            for dim in range(d):
                idx = task_id * d + dim
                model = self._base_models[idx]
                likelihood = self._base_likelihoods[idx]
                model.eval()
                likelihood.eval()
                with torch.no_grad(), gpytorch.settings.fast_pred_var():
                    pred = likelihood(model(W))
                means.append(pred.mean.detach().unsqueeze(1))
                stds.append(pred.variance.clamp_min(1e-12).sqrt().detach().unsqueeze(1))
            return torch.cat(means, dim=1), torch.cat(stds, dim=1)

        # Combined per dim: truth = base[task_id*d+dim], transfer indices = dim, d+dim, 2d+dim, ...
        means_list: List[torch.Tensor] = []
        stds_list: List[torch.Tensor] = []
        for dim in range(d):
            truth_model = self._base_models[task_id * d + dim]
            truth_lik = self._base_likelihoods[task_id * d + dim]
            truth_model.eval()
            truth_lik.eval()
            with torch.no_grad(), gpytorch.settings.fast_pred_var():
                pred = truth_lik(truth_model(W))
            truth_mean = pred.mean.detach()
            truth_std = pred.variance.clamp_min(1e-12).sqrt().detach()

            transfer_means_list: List[torch.Tensor] = []
            transfer_stds_list: List[torch.Tensor] = []
            for s in range(n_sources):
                trans_model, trans_lik = pair_list[s * d + dim]
                mu, s_std = _transfer_evaluation(trans_model, trans_lik, W, task_id=0)
                transfer_means_list.append(mu)
                transfer_stds_list.append(s_std)
            transfer_means = torch.stack(transfer_means_list, dim=0)
            transfer_stds = torch.stack(transfer_stds_list, dim=0)
            # Bayesian committee: inv_var = (1 - n_sources)*truth_std^-2 + sum(transfer_std^-2)
            inv_var = (1 - n_sources) * torch.pow(truth_std, -2) + torch.sum(torch.pow(transfer_stds, -2), dim=0)
            combined_var = torch.clamp(inv_var, min=1e-12).reciprocal()
            combined_mean = combined_var * (
                truth_mean * (1 - n_sources) * torch.pow(truth_std, -2)
                + torch.sum(torch.pow(transfer_stds, -2) * transfer_means, dim=0)
            )
            means_list.append(combined_mean.unsqueeze(1))
            stds_list.append(torch.sqrt(combined_var).unsqueeze(1))
        return torch.cat(means_list, dim=1), torch.cat(stds_list, dim=1)
