"""Forward MTGP surrogate: one Hadamard GP over (x, task_id) -> scalarized Y. From multi_main multi_hadamard(multi_x_list, multi_y_list).
Also ForwardTransferTGP: two-fold (single GP per task + (T-1) TransferGPs per target), combined inference."""
from __future__ import annotations
from typing import Sequence, List, Tuple
import random
import torch
import gpytorch

from stro.state.task_state import TaskState
from stro.surrogates.base import ForwardSurrogateBase
from stro.surrogates.hadamard_gp import (
    HadamardGPModel,
    TransferGPModel,
    _train_hadamard_gp,
    _multi_evaluation,
    _transfer_evaluation,
    build_forward_transfer_gp,
    extract_task_correlation_matrix_cholesky,
)
from stro.surrogates.gp import ExactBaseGP
from stro.surrogates.forward_gp import _train_gp, _score_candidates
from stro.utils.scalarization import chebyshev_scalarize, sample_weight


class ForwardMTGP(ForwardSurrogateBase):
    """
    Forward surrogate: one Hadamard MTGP over (x, task_id) -> scalarized objective.
    Fit: one weight sampled; for each task (X, Y) -> scalarized Y, normalize; concat (x, task_id) and y.
    Score: LCB at (Xcand, task_id). Next_sample: minimize score over x (restarts).
    """

    def __init__(
        self,
        cheby_weight: float = 0.05,
        train_iter: int = 200,
        lcb_beta: float = 0.5,
        use_lcb: bool = True,
        device: torch.device | None = None,
    ) -> None:
        self.cheby_weight = cheby_weight
        self.train_iter = train_iter
        self.lcb_beta = lcb_beta
        self.use_lcb = use_lcb
        self.device = device or torch.device("cpu")
        self._model: HadamardGPModel | None = None
        self._likelihood: gpytorch.likelihoods.GaussianLikelihood | None = None
        self._n_tasks = 0
        self._current_weight: torch.Tensor | None = None

    def fit(self, states: Sequence[TaskState]) -> None:
        """One Hadamard GP: (x, task_id) -> scalarized y. One weight for all tasks."""
        self._model = None
        self._likelihood = None
        n_tasks = len(states)
        if n_tasks == 0:
            return
        n_obj = states[0].Y.shape[1]
        weight = sample_weight(n_obj, size=1, device=self.device).squeeze(0)
        self._current_weight = weight
        x_list: list[torch.Tensor] = []
        y_list: list[torch.Tensor] = []
        for task_id, s in enumerate(states):
            X = s.X.to(self.device)
            Y = s.Y.to(self.device)
            scalar_y = chebyshev_scalarize(Y, weight, rho=self.cheby_weight)
            norm_y = (scalar_y - scalar_y.mean()) / (scalar_y.std() + 1e-8)
            x_list.append(X)
            y_list.append(norm_y)
        train_x_data = torch.cat(x_list, dim=0)
        task_ind_list: list[torch.Tensor] = []
        for task_id, X in enumerate(x_list):
            n = X.shape[0]
            task_ind_list.append(
                torch.full((n, 1), task_id, dtype=torch.long, device=self.device)
            )
        train_x_ind = torch.cat(task_ind_list, dim=0)
        train_y = torch.cat(y_list, dim=0)
        train_x = (train_x_data, train_x_ind)
        lik = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
        model = HadamardGPModel(train_x, train_y, lik, num_tasks=n_tasks).to(self.device)
        _train_hadamard_gp(model, lik, train_x, train_y, self.train_iter)
        self._model = model
        self._likelihood = lik
        self._n_tasks = n_tasks

    def get_current_weight(self) -> torch.Tensor | None:
        """Weight used for scalarization in the last fit. (n_obj,) or None if not fitted."""
        return self._current_weight

    def get_task_relation_matrix(self) -> torch.Tensor | None:
        """Task correlation matrix (K, K) from IndexKernel via Cholesky; None if not fitted."""
        if self._model is None:
            return None
        return extract_task_correlation_matrix_cholesky(self._model).to(self.device)

    def score(self, task_id: int, Xcand: torch.Tensor) -> torch.Tensor:
        """Score at Xcand for task_id (LCB or mean); shape (N,) — lower is better."""
        if self._model is None or self._likelihood is None:
            return torch.full(
                (Xcand.shape[0],),
                float("inf"),
                device=Xcand.device,
                dtype=Xcand.dtype,
            )
        Xcand = Xcand.to(self.device)
        N = Xcand.shape[0]
        test_id = torch.full((N, 1), task_id, dtype=torch.long, device=self.device)
        mean, std = _multi_evaluation(self._model, self._likelihood, Xcand, test_id)
        if self.use_lcb:
            return mean - self.lcb_beta * std
        return mean

    def next_sample(
        self,
        task_id: int,
        sol_dim: int,
        opt_iter: int = 20,
        num_restart: int = 8,
    ) -> torch.Tensor:
        """Propose next x by minimizing score (LCB or mean) over x. Returns (sol_dim,) in [0,1]."""
        if self._model is None or self._likelihood is None:
            return torch.rand(sol_dim, device=self.device)
        dtype = self._model.train_inputs[0].dtype
        solutions = torch.rand(num_restart, sol_dim, device=self.device, dtype=dtype)
        solutions.requires_grad_(True)
        optimizer = torch.optim.Adam([solutions], lr=1e-2)
        self._model.eval()
        self._likelihood.eval()
        for _ in range(opt_iter):
            optimizer.zero_grad()
            with torch.enable_grad():
                acq = self.score(task_id, solutions)
                loss = acq.sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                solutions.clamp_(0.0, 1.0)
        with torch.no_grad():
            acq_final = self.score(task_id, solutions)
        best_idx = acq_final.argmin().item()
        return solutions[best_idx].detach()


class ForwardTransferTGP(ForwardSurrogateBase):
    """
    Forward transfer TGP: two-fold training.
    Fold 1: train one ExactBaseGP per task (single_hadamard_parallel with if_pair=True).
    Fold 2: for each target task, train (T-1) TransferGPs (one per source) init-from-target, freeze mean/lengthscale/noise.
    Score: combine target GP with all (T-1) transfer GP predictions via precision-weighted formula, then LCB.
    From multi_main single_hadamard_parallel + multi_transfer_parallel (forward direction).
    """

    def __init__(
        self,
        cheby_weight: float = 0.05,
        train_iter: int = 600,
        lcb_beta: float = 0.5,
        use_lcb: bool = True,
        transfer_aggregate: str = "min",  # "min" / "max" / "avg" for |similarity| over transfer models
        device: torch.device | None = None,
    ) -> None:
        self.cheby_weight = cheby_weight
        self.train_iter = train_iter
        self.lcb_beta = lcb_beta
        self.use_lcb = use_lcb
        self.transfer_aggregate = transfer_aggregate
        self.device = device or torch.device("cpu")
        self._single_models: List[ExactBaseGP] = []
        self._single_likelihoods: List[gpytorch.likelihoods.GaussianLikelihood] = []
        # Per target: list of (T-1) (model, lik) — one TransferGP per source
        self._transfer_models: List[List[Tuple[TransferGPModel, gpytorch.likelihoods.GaussianLikelihood]]] = []
        self._n_tasks = 0
        self._current_weight: torch.Tensor | None = None

    def fit(self, states: Sequence[TaskState]) -> None:
        """Fold 1: one ExactBaseGP per task. Fold 2: for each target, (T-1) TransferGPs (one per source), init from target."""
        self._single_models = []
        self._single_likelihoods = []
        self._transfer_models = []
        n_tasks = len(states)
        if n_tasks == 0:
            return
        n_obj = states[0].Y.shape[1]
        weight = sample_weight(n_obj, size=1, device=self.device).squeeze(0)
        self._current_weight = weight
        x_list: List[torch.Tensor] = []
        y_list: List[torch.Tensor] = []
        for s in states:
            X = s.X.to(self.device)
            Y = s.Y.to(self.device)
            scalar_y = chebyshev_scalarize(Y, weight, rho=self.cheby_weight)
            norm_y = (scalar_y - scalar_y.mean()) / (scalar_y.std() + 1e-8)
            x_list.append(X)
            y_list.append(norm_y)
        # Fold 1: independent GP per task
        for task_id in range(n_tasks):
            lik = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
            model = ExactBaseGP(x_list[task_id], y_list[task_id], lik).to(self.device)
            _train_gp(model, lik, x_list[task_id], y_list[task_id], self.train_iter)
            self._single_models.append(model)
            self._single_likelihoods.append(lik)
        # Fold 2: for each target, (T-1) TransferGPs (one per source)
        if n_tasks >= 2:
            for target_id in range(n_tasks):
                pair_list: List[Tuple[TransferGPModel, gpytorch.likelihoods.GaussianLikelihood]] = []
                for source_id in range(n_tasks):
                    if source_id == target_id:
                        continue
                    trans_model, trans_lik = build_forward_transfer_gp(
                        x_list[target_id],
                        y_list[target_id],
                        x_list[source_id],
                        y_list[source_id],
                        training_iter=self.train_iter,
                        init_from_target_gp=self._single_models[target_id],
                        device=self.device,
                    )
                    pair_list.append((trans_model, trans_lik))
                self._transfer_models.append(pair_list)
        else:
            self._transfer_models = [[] for _ in range(n_tasks)]
        self._n_tasks = n_tasks

    def get_current_weight(self) -> torch.Tensor | None:
        """Weight used for scalarization in the last fit. (n_obj,) or None if not fitted."""
        return self._current_weight

    def get_task_relation_matrix(self) -> torch.Tensor | None:
        """(K, K): diag 1; row i has TransferKernel similarity at [i, source] for each source."""
        if not self._transfer_models or all(not pair_list for pair_list in self._transfer_models):
            return None
        K = torch.eye(self._n_tasks, device=self.device, dtype=torch.float32)
        for target_id in range(self._n_tasks):
            pair_list = self._transfer_models[target_id]
            # pair_list order: source 0, 1, ..., target_id-1, target_id+1, ..., T-1
            sources = [s for s in range(self._n_tasks) if s != target_id]
            for idx, (trans_model, _) in enumerate(pair_list):
                source_id = sources[idx]
                tc = trans_model.task_covar_module
                sim = getattr(tc, "similarity", None)
                if sim is not None:
                    corr = sim.detach().squeeze().item() if sim.numel() == 1 else sim.detach().item()
                    K[target_id, source_id] = corr
        return K

    def _combined_score(
        self,
        truth_mean: torch.Tensor,
        truth_std: torch.Tensor,
        transfer_means: torch.Tensor,
        transfer_stds: torch.Tensor,
    ) -> torch.Tensor:
        """Bayesian committee / generalized PoE: inv_var = (1-L)*truth_std^-2 + sum(transfer_std^-2); mean = var * ((1-L)*truth_mean*truth_std^-2 + sum(transfer_means*transfer_std^-2))."""
        list_size = transfer_means.shape[0]
        inv_var = (1 - list_size) * torch.pow(truth_std, -2) + torch.sum(torch.pow(transfer_stds, -2), dim=0)
        combined_var = torch.clamp(inv_var, min=1e-12).reciprocal()
        combined_mean = combined_var * (
            truth_mean * (1 - list_size) * torch.pow(truth_std, -2)
            + torch.sum(torch.pow(transfer_stds, -2) * transfer_means, dim=0)
        )
        if self.use_lcb:
            return combined_mean - self.lcb_beta * torch.sqrt(combined_var)
        return combined_mean

    def score(self, task_id: int, Xcand: torch.Tensor) -> torch.Tensor:
        """Combine target GP with all (T-1) transfer GPs via precision-weighted formula, then LCB (or mean)."""
        Xcand = Xcand.to(self.device)
        model_eval = self._single_models[task_id]
        model_eval.eval()
        self._single_likelihoods[task_id].eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            pred = self._single_likelihoods[task_id](model_eval(Xcand))
        truth_mean = pred.mean.detach()
        truth_std = pred.variance.clamp_min(1e-12).sqrt().detach()

        pair_list = self._transfer_models[task_id] if task_id < len(self._transfer_models) else []
        if not pair_list:
            if self.use_lcb:
                return truth_mean - self.lcb_beta * truth_std
            return truth_mean

        transfer_means_list: List[torch.Tensor] = []
        transfer_stds_list: List[torch.Tensor] = []
        for trans_model, trans_lik in pair_list:
            mean, std = _transfer_evaluation(trans_model, trans_lik, Xcand, task_id=0)
            transfer_means_list.append(mean)
            transfer_stds_list.append(std)
        transfer_means = torch.stack(transfer_means_list, dim=0)
        transfer_stds = torch.stack(transfer_stds_list, dim=0)
        return self._combined_score(truth_mean, truth_std, transfer_means, transfer_stds)

    def next_sample(
        self,
        task_id: int,
        sol_dim: int,
        opt_iter: int = 20,
        num_restart: int = 8,
    ) -> torch.Tensor:
        """Propose next x by minimizing score. Returns (sol_dim,) in [0,1]."""
        if not self._single_models:
            return torch.rand(sol_dim, device=self.device)
        dtype = self._single_models[0].train_inputs[0].dtype
        solutions = torch.rand(num_restart, sol_dim, device=self.device, dtype=dtype)
        solutions.requires_grad_(True)
        optimizer = torch.optim.Adam([solutions], lr=1e-2)
        for _ in range(opt_iter):
            optimizer.zero_grad()
            with torch.enable_grad():
                acq = self.score(task_id, solutions)
                loss = acq.sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                solutions.clamp_(0.0, 1.0)
        with torch.no_grad():
            acq_final = self.score(task_id, solutions)
        return solutions[acq_final.argmin().item()].detach()
