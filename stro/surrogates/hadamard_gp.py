"""Hadamard (index) multitask GP: input (x, task_id), output scalar. From multimodel.HadamardGPModel and multi_main.multi_hadamard."""
from __future__ import annotations
from typing import Tuple, List, Optional
import torch
import gpytorch
from torch.optim import lr_scheduler
from gpytorch.constraints import Interval
from gpytorch.kernels.kernel import Kernel
from linear_operator.operators import InterpolatedLinearOperator


class HadamardGPModel(gpytorch.models.ExactGP):
    """
    Hadamard multitask GP: input (x_data, x_ind) where x_ind is task index.
    Covariance = RBF(x) * IndexKernel(task). One scalar output per (x, task).
    """

    def __init__(
        self,
        train_x: Tuple[torch.Tensor, torch.Tensor],
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
        num_tasks: int,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.RBFKernel()
        self.task_covar_module = gpytorch.kernels.IndexKernel(num_tasks=num_tasks, rank=1)
        self._num_tasks = num_tasks

    @property
    def num_tasks(self) -> int:
        return self._num_tasks

    def forward(self, x: torch.Tensor, task_id: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        covar_i = self.task_covar_module(task_id)
        covar = covar_x.mul(covar_i)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar)


def extract_task_correlation_matrix_cholesky(model) -> torch.Tensor:
    """
    Extract task correlation matrix from a model whose task kernel is IndexKernel.
    Builds full task covariance K via task_covar_module(task_ids), then
    correlation C = D^{-1/2} K D^{-1/2} with D = diag(K).
    Returns (num_tasks, num_tasks) correlation matrix.
    """
    device = next(model.parameters()).device
    T = model.num_tasks
    task_ids = torch.arange(T, device=device, dtype=torch.long).unsqueeze(-1)
    K = model.task_covar_module(task_ids).to_dense().detach()
    d = torch.sqrt(torch.diag(K).clamp_min(1e-12))
    C = K / torch.outer(d, d)
    return C


def _train_hadamard_gp(
    model: HadamardGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    train_x: Tuple[torch.Tensor, torch.Tensor],
    train_y: torch.Tensor,
    training_iter: int,
    if_fixed: bool = False,
    if_debug: bool = False,
) -> None:
    """Train Hadamard GP by MLL. train_x = (x_data, x_ind)."""
    if if_fixed:
        model.mean_module.constant.data = torch.tensor(0.5, device=train_x[0].device)
        model.mean_module.constant.requires_grad = False
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    scheduler = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(training_iter * 0.5), int(training_iter * 0.75)],
        gamma=0.1,
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    stop_eps = 1e-4
    prev_loss = 0.0
    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(*train_x)
        loss = -mll(output, train_y)
        cur_loss = loss.detach().item()
        loss.backward(retain_graph=False)
        optimizer.step()
        scheduler.step()
        if i > training_iter // 2 and abs(cur_loss - prev_loss) < stop_eps:
            break
        prev_loss = cur_loss


class TransferKernel(Kernel):
    """
    Transfer kernel for TGP: k(i,j) = [[1, lambda], [lambda, 1]].
    Two tasks only. Learns similarity coefficient in [-1, 1].
    """

    def __init__(self, lam: Optional[float] = None, **kwargs):
        super().__init__(**kwargs)
        var_constraint = Interval(upper_bound=1.0, lower_bound=-1.0)
        self.register_parameter(
            name="raw_similarity",
            parameter=torch.nn.Parameter(1.0986 * torch.ones(*self.batch_shape, 1)),
        )
        self.register_constraint("raw_similarity", var_constraint)

    @property
    def similarity(self):
        return self.raw_similarity_constraint.transform(self.raw_similarity)

    @similarity.setter
    def similarity(self, value):
        self.initialize(raw_similarity=self.raw_similarity_constraint.inverse_transform(value))

    def _eval_covar_matrix(self) -> torch.Tensor:
        lam = self.similarity
        if lam.dim() > 0:
            lam = lam.squeeze()
        var1 = torch.tensor([[0.0, 1.0], [1.0, 0.0]], device=lam.device, dtype=lam.dtype) * lam
        var2 = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=lam.device, dtype=lam.dtype)
        return var1 + var2

    def forward(self, i1: torch.Tensor, i2: torch.Tensor, **params) -> torch.Tensor:
        covar_matrix = self._eval_covar_matrix()
        i1, i2 = i1.long(), i2.long()
        batch_shape = torch.broadcast_shapes(i1.shape[:-2], i2.shape[:-2], self.batch_shape)
        return InterpolatedLinearOperator(
            base_linear_op=covar_matrix,
            left_interp_indices=i1.expand(batch_shape + i1.shape[-2:]),
            right_interp_indices=i2.expand(batch_shape + i2.shape[-2:]),
        )


class TransferGPModel(gpytorch.models.ExactGP):
    """
    Two-task transfer GP: (x, task_id) with task_id in {0=target, 1=source}.
    Same structure as HadamardGPModel with num_tasks=2; uses RBFKernel (no ScaleKernel)
    to match original transfermodel. Optional init from target GP and freeze.
    """

    def __init__(
        self,
        train_x: Tuple[torch.Tensor, torch.Tensor],
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.RBFKernel()
        self.task_covar_module = TransferKernel()

    def forward(self, x: torch.Tensor, task_id: torch.Tensor):
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        covar_i = self.task_covar_module(task_id)
        covar = covar_x.mul(covar_i)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar)


def _train_transfer_gp(
    model: TransferGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    train_x: Tuple[torch.Tensor, torch.Tensor],
    train_y: torch.Tensor,
    training_iter: int,
    init_from_target_gp: gpytorch.models.ExactGP | None = None,
) -> None:
    """Train transfer GP. If init_from_target_gp is set, copy mean/lengthscale/noise and freeze."""
    if init_from_target_gp is not None:
        model.mean_module.constant.data = model.mean_module.constant.data.new(
            init_from_target_gp.mean_module.constant.data.clone()
        )
        src_covar = init_from_target_gp.covar_module
        if hasattr(src_covar, "base_kernel"):
            src_covar = src_covar.base_kernel
        if hasattr(src_covar, "lengthscale"):
            model.covar_module.lengthscale = src_covar.lengthscale.detach().clone()
        if hasattr(init_from_target_gp, "likelihood") and hasattr(
            init_from_target_gp.likelihood.noise_covar, "raw_noise"
        ):
            with torch.no_grad():
                model.likelihood.noise_covar.raw_noise.copy_(
                    init_from_target_gp.likelihood.noise_covar.raw_noise.detach()
                )
        model.mean_module.constant.requires_grad = False
        model.likelihood.noise_covar.raw_noise.requires_grad = False
        if hasattr(model.covar_module, "raw_lengthscale"):
            model.covar_module.raw_lengthscale.requires_grad = False
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    scheduler = lr_scheduler.MultiStepLR(
        optimizer,
        milestones=[int(training_iter * 0.5), int(training_iter * 0.75)],
        gamma=0.1,
    )
    mll = gpytorch.mlls.ExactMarginalLogLikelihood(likelihood, model)
    for i in range(training_iter):
        optimizer.zero_grad()
        output = model(*train_x)
        loss = -mll(output, train_y)
        loss.backward(retain_graph=False)
        optimizer.step()
        scheduler.step()


def build_forward_transfer_gp(
    target_x: torch.Tensor,
    target_y: torch.Tensor,
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    training_iter: int = 200,
    init_from_target_gp: gpytorch.models.ExactGP | None = None,
    device: torch.device | None = None,
) -> Tuple[TransferGPModel, gpytorch.likelihoods.GaussianLikelihood]:
    """Build one TransferGP for forward (x -> scalar y): task 0 = target, task 1 = source."""
    device = device or torch.device("cpu")
    target_x = target_x.to(device)
    target_y = target_y.to(device)
    source_x = source_x.to(device)
    source_y = source_y.to(device)
    train_x_data = torch.cat([target_x, source_x], dim=0)
    train_x_ind = torch.cat(
        [
            torch.zeros(target_x.shape[0], 1, dtype=torch.long, device=device),
            torch.ones(source_x.shape[0], 1, dtype=torch.long, device=device),
        ],
        dim=0,
    )
    train_y = torch.cat([target_y, source_y], dim=0)
    train_x = (train_x_data, train_x_ind)
    lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
    model = TransferGPModel(train_x, train_y, lik).to(device)
    _train_transfer_gp(
        model, lik, train_x, train_y, training_iter, init_from_target_gp=init_from_target_gp
    )
    return model, lik


def build_inverse_transfer_models(
    w_list: List[torch.Tensor],
    x_list: List[torch.Tensor],
    source_id: int,
    target_id: int,
    sol_dim: int,
    training_iter: int = 200,
    device: torch.device | None = None,
    init_from_target_gp_list: Optional[List[gpytorch.models.ExactGP]] = None,
) -> Tuple[List[TransferGPModel], List[gpytorch.likelihoods.GaussianLikelihood]]:
    """
    Build TransferGP per dimension for inverse (w -> x_dim): target=0, source=1.
    If init_from_target_gp_list is provided (length sol_dim), use those as target GPs;
    else train independent ExactBaseGPs per dim and init from them.
    """
    device = device or torch.device("cpu")
    from stro.surrogates.gp import ExactBaseGP
    from stro.surrogates.forward_gp import _train_gp

    transfer_models: List[TransferGPModel] = []
    transfer_likelihoods: List[gpytorch.likelihoods.GaussianLikelihood] = []
    for dim in range(sol_dim):
        target_w = w_list[target_id].to(device)
        target_x = x_list[target_id].to(device)
        target_y = target_x[:, dim] if target_x.dim() > 1 else target_x.squeeze(-1)
        source_w = w_list[source_id].to(device)
        source_x = x_list[source_id].to(device)
        source_y = source_x[:, dim] if source_x.dim() > 1 else source_x.squeeze(-1)
        if init_from_target_gp_list is not None:
            target_gp = init_from_target_gp_list[dim]
        else:
            target_lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
            target_gp = ExactBaseGP(target_w, target_y, target_lik).to(device)
            _train_gp(target_gp, target_lik, target_w, target_y, training_iter)
        # Transfer: (target_w, 0) + (source_w, 1) -> target_y + source_y
        transfer_train_x = torch.cat([target_w, source_w], dim=0)
        transfer_train_i = torch.cat(
            [
                torch.zeros(target_w.shape[0], 1, dtype=torch.long, device=device),
                torch.ones(source_w.shape[0], 1, dtype=torch.long, device=device),
            ],
            dim=0,
        )
        transfer_train_y = torch.cat([target_y, source_y], dim=0)
        lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
        trans = TransferGPModel(
            (transfer_train_x, transfer_train_i), transfer_train_y, lik
        ).to(device)
        _train_transfer_gp(
            trans,
            lik,
            (transfer_train_x, transfer_train_i),
            transfer_train_y,
            training_iter,
            init_from_target_gp=target_gp,
        )
        transfer_models.append(trans)
        transfer_likelihoods.append(trans.likelihood)
    return transfer_models, transfer_likelihoods


def build_inverse_transfer_models_for_target(
    w_list: List[torch.Tensor],
    x_list: List[torch.Tensor],
    target_id: int,
    sol_dim: int,
    base_models: List[gpytorch.models.ExactGP],
    training_iter: int = 200,
    device: torch.device | None = None,
) -> Tuple[List[TransferGPModel], List[gpytorch.likelihoods.GaussianLikelihood]]:
    """
    Build (T-1)*sol_dim TransferGPs for one target: one per (source, dim).
    Order: source_0 dim_0..D-1, source_1 dim_0..D-1, ... (sources != target_id).
    Uses base_models[target_id*sol_dim + dim] as init for each dim.
    """
    device = device or torch.device("cpu")
    n_tasks = len(w_list)
    target_gp_list = [base_models[target_id * sol_dim + dim] for dim in range(sol_dim)]
    all_models: List[TransferGPModel] = []
    all_likelihoods: List[gpytorch.likelihoods.GaussianLikelihood] = []
    for source_id in range(n_tasks):
        if source_id == target_id:
            continue
        trans_list, trans_lik_list = build_inverse_transfer_models(
            w_list,
            x_list,
            source_id,
            target_id,
            sol_dim,
            training_iter=training_iter,
            device=device,
            init_from_target_gp_list=target_gp_list,
        )
        all_models.extend(trans_list)
        all_likelihoods.extend(trans_lik_list)
    return all_models, all_likelihoods


def _multi_evaluation(
    model: HadamardGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    test_x: torch.Tensor,
    test_id: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predict mean and std at (test_x, test_id). Returns (mean, std) each (N,)."""
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed = likelihood(model(test_x, test_id))
    mean = observed.mean.detach()
    std = observed.variance.clamp_min(1e-12).sqrt().detach()
    return mean, std


def _transfer_evaluation(
    model: TransferGPModel,
    likelihood: gpytorch.likelihoods.GaussianLikelihood,
    test_x: torch.Tensor,
    task_id: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Predict mean and std at test_x for target task (task_id=0). Returns (mean, std) each (N,)."""
    device = test_x.device
    N = test_x.shape[0]
    test_id = torch.full((N, 1), task_id, dtype=torch.long, device=device)
    model.eval()
    likelihood.eval()
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        observed = likelihood(model(test_x, test_id))
    mean = observed.mean.detach()
    std = observed.variance.clamp_min(1e-12).sqrt().detach()
    return mean, std


def build_inverse_hadamard_models(
    w_list: List[torch.Tensor],
    x_list: List[torch.Tensor],
    task_mask: torch.Tensor,
    training_iter: int = 200,
    if_fixed: bool = False,
    if_noise: bool = False,
    device: torch.device | None = None,
) -> Tuple[List[HadamardGPModel], List[gpytorch.likelihoods.GaussianLikelihood], torch.Tensor]:
    """
    Build one Hadamard GP per solution dimension for inverse mapping (weight, task) -> x_dim.
    w_list[i]: (n_i, n_obj), x_list[i]: (n_i, sol_dim). Only tasks with task_mask[i] > 0.
    Returns (model_list, likelihood_list, task_mask).
    """
    device = device or torch.device("cpu")
    n_tasks = len(w_list)
    if n_tasks == 0 or w_list[0].dim() == 1:
        sol_dim = 1
    else:
        sol_dim = x_list[0].shape[1]
    effective = int(task_mask.sum().item())
    if effective < 2:
        return [], [], task_mask

    model_list: List[HadamardGPModel] = []
    likelihood_list: List[gpytorch.likelihoods.GaussianLikelihood] = []

    for dim in range(sol_dim):
        x_data_list: List[torch.Tensor] = []
        x_ind_list: List[torch.Tensor] = []
        y_list: List[torch.Tensor] = []
        index_val = 0
        for ind in range(n_tasks):
            if task_mask[ind] <= 0:
                continue
            w = w_list[ind].to(device)
            x = x_list[ind].to(device)
            if sol_dim == 1:
                y = x.squeeze(-1) if x.dim() > 1 else x
            else:
                y = x[:, dim]
            x_data_list.append(w)
            n = w.shape[0]
            x_ind_list.append(torch.full((n, 1), index_val, dtype=torch.long, device=device))
            y_list.append(y)
            index_val += 1

        train_x_data = torch.cat(x_data_list, dim=0)
        train_x_ind = torch.cat(x_ind_list, dim=0)
        train_y = torch.cat(y_list, dim=0)
        train_x = (train_x_data, train_x_ind)

        if if_noise:
            lik = gpytorch.likelihoods.GaussianLikelihood(
                noise_constraint=Interval(lower_bound=0.005, upper_bound=10.0)
            ).to(device)
        else:
            lik = gpytorch.likelihoods.GaussianLikelihood().to(device)
        model = HadamardGPModel(train_x, train_y, lik, num_tasks=effective).to(device)
        _train_hadamard_gp(model, lik, train_x, train_y, training_iter, if_fixed=if_fixed)
        model_list.append(model)
        likelihood_list.append(lik)

    return model_list, likelihood_list, task_mask
