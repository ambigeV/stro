# stro/surrogates/gp.py
"""Minimal single-task exact GP models: ExactBaseGP (RBF only), VanillaGP (ScaleKernel+RBF). Train/LCB/next_sample live in forward_gp."""
from __future__ import annotations
import torch
import gpytorch


class ExactBaseGP(gpytorch.models.ExactGP):
    """Single-task exact GP with ConstantMean + RBFKernel (no ScaleKernel). Used as base in transfer fold 1."""

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.RBFKernel()

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


class VanillaGP(gpytorch.models.ExactGP):
    """Single-task exact GP with ConstantMean + RBF (ScaleKernel)."""

    def __init__(
        self,
        train_x: torch.Tensor,
        train_y: torch.Tensor,
        likelihood: gpytorch.likelihoods.GaussianLikelihood,
    ):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)
