# stro/surrogates/forward_gp.py
"""Single-task forward GP surrogate: one VanillaGP per task, ParEGO-style scalarization.
Integrates train, LCB scoring, and next_sample (LCB minimization) so the forward surrogate
fully implements ForwardSurrogateBase without depending on gp.py helpers beyond VanillaGP.
"""
from __future__ import annotations
from typing import Sequence
import torch
import gpytorch
from torch.optim import lr_scheduler

from stro.state.task_state import TaskState
from stro.utils.scalarization import chebyshev_scalarize, sample_weight
from stro.surrogates.gp import VanillaGP


def _train_gp(
    model: VanillaGP,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    train_x: torch.Tensor,
    train_y: torch.Tensor,
    training_iter: int,
    if_fixed: bool = False,
) -> None:
    """Train single-task GP by maximizing marginal log likelihood."""
    if if_fixed:
        model.mean_module.constant.data = torch.tensor(0.5, device=train_x.device)
        model.mean_module.constant.requires_grad = False
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-1)
    sched = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(training_iter * 0.5), int(training_iter * 0.75)],
        gamma=0.1,
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    prev_loss = 0.0
    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(train_x)
        loss = -mll(output, train_y)
        cur_loss = loss.detach().item()
        loss.backward(retain_graph=False)
        optimizer.step()
        sched.step()
        if i > training_iter // 2 and abs(cur_loss - prev_loss) < 1e-4:
            break
        prev_loss = cur_loss


def _score_candidates(
    model: VanillaGP,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    test_x: torch.Tensor,
    beta: float = 0.5,
    use_lcb: bool = True,
) -> torch.Tensor:
    """
    Score at test_x; shape (N,). Lower is better (for minimization).
    use_lcb=True: LCB = mean - beta * std.
    use_lcb=False: mean only.
    No torch.no_grad so gradients flow when needed for optimization.
    """
    pred = likelihood(model(test_x))
    mean = pred.mean
    if use_lcb:
        std = pred.variance.clamp_min(1e-12).sqrt()
        return mean - beta * std
    return mean


class SingleTaskForwardGP:
    """
    Forward surrogate: one GP per task on (X, scalarized Y).
    Implements ForwardSurrogateBase (fit, score, next_sample).
    Weight is sampled internally (Dirichlet) each fit.
    score/next_sample use LCB (use_lcb=True) or mean only (use_lcb=False).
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
        self._model_list: list[VanillaGP] = []
        self._likelihood_list: list[gpytorch.likelihoods.GaussianLikelihood] = []
        self._n_obj: int | None = None
        self._current_weight: torch.Tensor | None = None

    def fit(self, states: Sequence[TaskState]) -> None:
        """Fit one VanillaGP per task on (X, scalarized Y) with one sampled weight."""
        self._model_list = []
        self._likelihood_list = []
        n_tasks = len(states)
        if n_tasks == 0:
            return
        n_obj = states[0].Y.shape[1]
        self._n_obj = n_obj
        weight = sample_weight(n_obj, size=1, device=self.device).squeeze(0)
        self._current_weight = weight
        for s in states:
            X = s.X.to(self.device)
            Y = s.Y.to(self.device)
            scalar_y = chebyshev_scalarize(Y, weight, rho=self.cheby_weight)
            norm_y = (scalar_y - scalar_y.mean()) / (scalar_y.std() + 1e-8)
            norm_y = norm_y.to(self.device)
            likelihood = gpytorch.likelihoods.GaussianLikelihood().to(self.device)
            model = VanillaGP(X, norm_y, likelihood).to(self.device)
            _train_gp(model, likelihood, X, norm_y, self.train_iter, if_fixed=False)
            self._model_list.append(model)
            self._likelihood_list.append(likelihood)

    def get_current_weight(self) -> torch.Tensor | None:
        """Weight used for scalarization in the last fit. (n_obj,) or None if not fitted."""
        return self._current_weight

    def score(self, task_id: int, Xcand: torch.Tensor) -> torch.Tensor:
        """Score at Xcand for task_id (LCB or mean); shape (N,) — lower is better."""
        Xcand = Xcand.to(self.device)
        model = self._model_list[task_id]
        likelihood = self._likelihood_list[task_id]
        model.eval()
        likelihood.eval()
        return _score_candidates(
            model,
            likelihood,
            Xcand,
            beta=self.lcb_beta,
            use_lcb=self.use_lcb,
        )

    def next_sample(
        self,
        task_id: int,
        sol_dim: int,
        opt_iter: int = 20,
        num_restart: int = 8,
    ) -> torch.Tensor:
        """Propose next x by minimizing score (LCB or mean). Returns (sol_dim,) in [0,1]."""
        model = self._model_list[task_id]
        likelihood = self._likelihood_list[task_id]
        dtype = model.train_inputs[0].dtype
        solutions = torch.rand(
            num_restart, sol_dim, device=self.device, dtype=dtype
        )
        solutions.requires_grad_(True)
        optimizer = torch.optim.Adam([solutions], lr=1e-2)
        model.eval()
        likelihood.eval()
        for _ in range(opt_iter):
            optimizer.zero_grad()
            with torch.enable_grad():
                acq = _score_candidates(
                    model, likelihood, solutions,
                    beta=self.lcb_beta, use_lcb=self.use_lcb,
                )
                loss = acq.sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                solutions.clamp_(0.0, 1.0)
        with torch.no_grad():
            acq_final = _score_candidates(
                model, likelihood, solutions,
                beta=self.lcb_beta, use_lcb=self.use_lcb,
            )
            best_idx = acq_final.argmin().item()
        return solutions[best_idx].detach()
