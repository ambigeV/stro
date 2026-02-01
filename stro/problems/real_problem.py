# stro/problems/real_problem.py
"""
Problem container: get_problem(name), problems dict, get_problem_list(problem_id).
Supports: mDTLZ1/2/3, P1T1..P7T2, RE21; hyper/method via yahpo_gym (no path set).
All concrete problems conform to stro.problems.base.Problem.
"""
from __future__ import annotations
import os
import math
from typing import List, Tuple
import numpy as np
import torch

from stro.problems.base import Problem

try:
    from stro.problems.hyper import hyper
except ImportError:
    hyper = None

# --- Helpers (for ref_and_obj / decomposition) ---
DTLZ_pref_list = [62, 18, 12, 9, 9]


def read_matrix_from_file(filename: str) -> List[List[float]]:
    matrix = []
    with open(filename, "r") as f:
        for line in f:
            row = list(map(float, line.split()))
            matrix.append(row)
    return matrix


def generate_norm(source_tensor: torch.Tensor) -> torch.Tensor:
    norm_tensor = torch.norm(source_tensor, dim=1).unsqueeze(1)
    return source_tensor / norm_tensor


def ref_points(obj_num: int, granularity: int, if_norm: bool = True) -> torch.Tensor:
    """Reference vectors for decomposition (MOEA/D, NSGA-III style)."""
    dp_list = []
    for i in range(granularity + 1):
        dp_list.append(torch.tensor([i]).unsqueeze(0))
    for i in range(2, obj_num + 1):
        for j in range(granularity + 1):
            if j == 0:
                dp_list[j] = torch.cat(
                    (torch.zeros_like(dp_list[j])[:, 0].unsqueeze(1), dp_list[j]), dim=1
                )
            else:
                dp_list[j] = torch.cat(
                    (torch.zeros_like(dp_list[j])[:, 0].unsqueeze(1), dp_list[j]), dim=1
                )
                dp_tmp = torch.zeros_like(dp_list[j - 1])
                dp_tmp[:, 0] = 1
                dp_tmp = dp_tmp + dp_list[j - 1]
                dp_list[j] = torch.cat((dp_list[j], dp_tmp), dim=0)
    dp_list[-1] = dp_list[-1] / granularity
    if if_norm:
        return dp_list[-1] / torch.norm(dp_list[-1], dim=1).unsqueeze(1)
    return dp_list[-1]


# --- mDTLZ1 ---
class mDTLZ1(Problem):
    def __init__(self, m: int, n: int, s: float, p: float, p_ind: int = 0):
        assert n >= m and s <= 1 and 0 <= p <= 1
        self.m = int(m)
        self.n_obj = self.m
        self.n = int(n)
        self.n_dim = self.n
        self.name = self.current_name = "DTLZ1"
        self.s, self.p, self.k = s, p, n + 1 - m
        self.p_ind = p_ind
        self.p_vec = None if p_ind == 0 else torch.arange(1, self.k + 1).float() / (p_ind * self.k)

    def pareto_set(self, sample_size: int) -> torch.Tensor:
        x_I = torch.pow(torch.rand(sample_size, self.m - 1), 1.0 / self.s)
        x_II = torch.ones(sample_size, self.k) * self.p if self.p_ind == 0 else torch.zeros(sample_size, self.k) + self.p_vec
        return torch.cat((x_I, x_II), dim=1)

    def g(self, x_II: torch.Tensor) -> torch.Tensor:
        g_a, g_b, g_c = 1, 1, 2
        if self.p_ind == 0:
            g1 = torch.pow(x_II - self.p, 2)
            g2 = g_b * torch.cos(g_c * torch.pi * (x_II - self.p))
        else:
            g1 = torch.pow(x_II - self.p_vec.to(x_II.device), 2)
            g2 = g_b * torch.cos(g_c * torch.pi * (x_II - self.p_vec.to(x_II.device)))
        return g_a * (self.k + torch.sum(g1 - g2, dim=1).unsqueeze(1))

    def h(self, x_I: torch.Tensor) -> torch.Tensor:
        n, _ = x_I.shape
        x_new = torch.pow(x_I, self.s)
        prod = torch.cumprod(x_new, dim=1)
        minus = 1 - x_new
        ones = torch.ones(n, 1, device=x_I.device)
        return 0.5 * torch.flip(torch.cat((ones, prod), dim=1) * torch.cat((minus, ones), dim=1), [1])

    def evaluate(self, solution: torch.Tensor, if_ans: bool = True, sample_size: int = 5000) -> torch.Tensor:
        if if_ans:
            x_I, x_II = solution[:, : (self.m - 1)], solution[:, (self.m - 1) :]
            return (self.g(x_II) + 1) * self.h(x_I)
        ps = self.pareto_set(sample_size)
        return (self.g(ps[:, (self.m - 1) :]) + 1) * self.h(ps[:, : (self.m - 1)])

    def ref_and_obj(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert 3 <= self.m <= 7
        ref_vec = ref_points(self.m, DTLZ_pref_list[self.m - 3], if_norm=False)
        obj_vec = 0.5 * ref_vec
        return ref_vec, obj_vec

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        ref_vec, obj_vec = self.ref_and_obj()
        return obj_vec, ref_vec


# --- mDTLZ2 ---
class mDTLZ2(Problem):
    def __init__(self, m: int, n: int, s: float, p: float, p_ind: int = 0):
        assert n >= m and s <= 1 and 0 <= p <= 1
        self.m = int(m)
        self.n_obj = self.m
        self.n = int(n)
        self.n_dim = self.n
        self.name = self.current_name = "DTLZ2"
        self.s, self.p, self.k = s, p, n + 1 - m
        self.p_ind = p_ind
        self.p_vec = None if p_ind == 0 else torch.arange(1, self.k + 1).float() / (p_ind * self.k)

    def pareto_set(self, sample_size: int) -> torch.Tensor:
        x_I = torch.rand(sample_size, self.m - 1)
        x_II = torch.ones(sample_size, self.k) * self.p if self.p_ind == 0 else torch.zeros(sample_size, self.k) + self.p_vec
        return torch.cat((x_I, x_II), dim=1)

    def g(self, x_II: torch.Tensor) -> torch.Tensor:
        if self.p_ind == 0:
            g1 = torch.pow(x_II - self.p, 2)
        else:
            g1 = torch.pow(x_II - self.p_vec.to(x_II.device), 2)
        return torch.sum(g1, dim=1).unsqueeze(1)

    def h(self, x_I: torch.Tensor) -> torch.Tensor:
        n, _ = x_I.shape
        x_new = torch.pow(x_I, self.s) * np.pi / 2
        prod = torch.cumprod(torch.cos(x_new), dim=1)
        minus = torch.sin(x_new)
        ones = torch.ones(n, 1, device=x_I.device)
        return torch.flip(torch.cat((ones, prod), dim=1) * torch.cat((minus, ones), dim=1), [1])

    def evaluate(self, solution: torch.Tensor, if_ans: bool = True, sample_size: int = 5000) -> torch.Tensor:
        if if_ans:
            x_I, x_II = solution[:, : (self.m - 1)], solution[:, (self.m - 1) :]
            return (self.g(x_II) + 1) * self.h(x_I)
        ps = self.pareto_set(sample_size)
        return (self.g(ps[:, (self.m - 1) :]) + 1) * self.h(ps[:, : (self.m - 1)])

    def ref_and_obj(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert 3 <= self.m <= 7
        ref_vec = ref_points(self.m, DTLZ_pref_list[self.m - 3], if_norm=False)
        obj_vec = generate_norm(ref_vec)
        return ref_vec, obj_vec

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        ref_vec, obj_vec = self.ref_and_obj()
        return obj_vec, ref_vec


# --- mDTLZ3 ---
class mDTLZ3(Problem):
    def __init__(self, m: int, n: int, s: float, p: float, p_ind: int = 0):
        assert n >= m and s <= 1 and 0 <= p <= 1
        self.m = int(m)
        self.n_obj = self.m
        self.n = int(n)
        self.n_dim = self.n
        self.name = self.current_name = "DTLZ3"
        self.s, self.p, self.k = s, p, n + 1 - m
        self.p_ind = p_ind
        self.p_vec = None if p_ind == 0 else torch.arange(1, self.k + 1).float() / (p_ind * self.k)

    def pareto_set(self, sample_size: int) -> torch.Tensor:
        x_I = torch.rand(sample_size, self.m - 1)
        x_II = torch.ones(sample_size, self.k) * self.p if self.p_ind == 0 else torch.zeros(sample_size, self.k) + self.p_vec
        return torch.cat((x_I, x_II), dim=1)

    def g(self, x_II: torch.Tensor) -> torch.Tensor:
        g_a, g_b, g_c = 0.1, 0.1, 2
        if self.p_ind == 0:
            g1 = torch.pow(x_II - self.p, 2)
            g2 = g_b * torch.cos(g_c * torch.pi * (x_II - self.p))
        else:
            g1 = torch.pow(x_II - self.p_vec.to(x_II.device), 2)
            g2 = g_b * torch.cos(g_c * torch.pi * (x_II - self.p_vec.to(x_II.device)))
        return g_a * (self.k + torch.sum(g1 - g2, dim=1).unsqueeze(1))

    def h(self, x_I: torch.Tensor) -> torch.Tensor:
        n, _ = x_I.shape
        x_new = torch.pow(x_I, self.s) * np.pi / 2
        prod = torch.cumprod(torch.cos(x_new), dim=1)
        minus = torch.sin(x_new)
        ones = torch.ones(n, 1, device=x_I.device)
        return torch.flip(torch.cat((ones, prod), dim=1) * torch.cat((minus, ones), dim=1), [1])

    def evaluate(self, solution: torch.Tensor, if_ans: bool = True, sample_size: int = 5000) -> torch.Tensor:
        if if_ans:
            x_I, x_II = solution[:, : (self.m - 1)], solution[:, (self.m - 1) :]
            return (self.g(x_II) + 1) * self.h(x_I)
        ps = self.pareto_set(sample_size)
        return (self.g(ps[:, (self.m - 1) :]) + 1) * self.h(ps[:, : (self.m - 1)])

    def ref_and_obj(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert 3 <= self.m <= 7
        ref_vec = ref_points(self.m, DTLZ_pref_list[self.m - 3], if_norm=False)
        obj_vec = generate_norm(ref_vec)
        return ref_vec, obj_vec

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        ref_vec, obj_vec = self.ref_and_obj()
        return obj_vec, ref_vec


# --- PT base (needs mdata/; optional) ---
def _mdata_path(*parts: str) -> str:
    base = os.path.join(os.path.dirname(__file__), "mdata")
    return os.path.join(base, *parts)


class PT:
    """Base for P problems; loads matrices from stro/problems/mdata/ if present."""

    def __init__(self):
        self.M_cm2 = self.M_pm1 = self.M_pm2 = self.M_nm2 = None
        self.S_cm2 = self.S_pm1 = self.S_ph2 = self.S_pl2 = None
        for name, f in [
            ("M_CIMS_2.txt", "M_cm2"),
            ("M_PIMS_1.txt", "M_pm1"),
            ("M_PIMS_2.txt", "M_pm2"),
            ("M_NIMS_2.txt", "M_nm2"),
            ("S_CIMS_2.txt", "S_cm2"),
            ("S_PIMS_1.txt", "S_pm1"),
            ("S_PIHS_2.txt", "S_ph2"),
            ("S_PILS_2.txt", "S_pl2"),
        ]:
            path = _mdata_path(name)
            if os.path.isfile(path):
                setattr(self, f, torch.tensor(read_matrix_from_file(path)))
            else:
                setattr(self, f, torch.zeros(1, 1))  # placeholder


# --- P1T1, P1T2 ---
class P1T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P1T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -100
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 100
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 1 + self.coef * torch.sum(torch.square(x), dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        y_ref = y / torch.sum(y, dim=1, keepdim=True)
        return y, y_ref

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x


class P1T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P1T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -100
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 100
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 1 + self.coef * torch.sum(torch.abs(x), dim=1) * 9 / (self.n_dim - 1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.square(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P2T1, P2T2 ---
class P2T1(PT, Problem):
    def __init__(self, n_dim: int = 10):
        super().__init__()
        self.name = self.current_name = "P2T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -5
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 5
        self.coef_1, self.coef_2 = 100, 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        x_plus, x_minus = x[:, 1:], x[:, :-1]
        return 1 + torch.sum(
            self.coef_1 * torch.square(torch.square(x_minus) - x_plus)
            + self.coef_2 * torch.square(1 - x_minus),
            dim=1,
        )

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.6
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.square(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.6
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P2T2(PT, Problem):
    def __init__(self, n_dim: int = 10):
        super().__init__()
        self.name = self.current_name = "P2T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -5
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 5
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.S_cm2.to(x.device)) @ self.M_cm2.T.to(x.device)
        return 1 + self.coef * torch.sum(torch.abs(z), dim=1) * 9 / (self.n_dim - 1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device)
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.6
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        lb, ub = self.lbound.to(x.device), self.ubound.to(x.device)
        x[:, 1:] = (self.S_cm2.to(x.device) - lb[1:]) / (ub[1:] - lb[1:])
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P3T1, P3T2 ---
class P3T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P3T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -2
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 2
        self.coef_1, self.coef_2 = 1, 10

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 1 + self.coef_1 * torch.sum(torch.square(x) - self.coef_2 * torch.cos(2 * torch.pi * x) + 10, dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P3T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P3T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -1
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 1
        self.coef_1 = self.coef_2 = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return (
            21
            + math.exp(1)
            - 20 * torch.exp(-self.coef_1 * torch.sqrt(torch.sum(torch.square(x), dim=1) / (self.n_dim - 1)))
            - self.coef_2 * torch.exp(torch.sum(torch.cos(2 * torch.pi * x), dim=1) / (self.n_dim - 1))
        )

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.sqrt(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P4T1, P4T2 ---
class P4T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P4T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -100
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 100
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 1 + self.coef * torch.sum(torch.square(x), dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.sqrt(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P4T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P4T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -100
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 100
        self.coef_1, self.coef_2 = 1, 10

    def q(self, x: torch.Tensor) -> torch.Tensor:
        z = x - self.S_ph2.to(x.device)
        return 1 + self.coef_1 * torch.sum(torch.square(z) - self.coef_2 * torch.cos(2 * torch.pi * z) + 10, dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device)
        full[:, 1:] = (self.S_ph2.to(x.device) - self.lbound[1:].to(x.device)) / (
            self.ubound[1:].to(x.device) - self.lbound[1:].to(x.device)
        )
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.sqrt(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        lb, ub = self.lbound.to(x.device), self.ubound.to(x.device)
        x[:, 1:] = (self.S_ph2.to(x.device) - lb[1:]) / (ub[1:] - lb[1:])
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P5T1, P5T2 ---
class P5T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P5T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, 0
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 1
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        z = (x - self.S_pm1.to(x.device)) @ self.M_pm1.T.to(x.device)
        return 1 + self.coef * torch.sum(torch.square(z), dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device)
        full[:, 1:] = (self.S_pm1.to(x.device) - self.lbound[1:].to(x.device)) / (
            self.ubound[1:].to(x.device) - self.lbound[1:].to(x.device)
        )
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        lb, ub = self.lbound.to(x.device), self.ubound.to(x.device)
        x[:, 1:] = (self.S_pm1.to(x.device) - lb[1:]) / (ub[1:] - lb[1:])
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P5T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P5T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, 0
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 1
        self.coef_1, self.coef_2 = 1, 10

    def q(self, x: torch.Tensor) -> torch.Tensor:
        z = x @ self.M_pm2.T.to(x.device)
        return 1 + self.coef_1 * torch.sum(torch.square(z) - self.coef_2 * torch.cos(2 * torch.pi * z) + 10, dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.square(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P6T1, P6T2 ---
class P6T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P6T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -50
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 50

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 2 + torch.sum(torch.square(x), dim=1) / 4000 - torch.prod(
            torch.cos(x / torch.sqrt(1 + torch.arange(x.shape[1], device=x.device).float())), dim=1
        )

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P6T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P6T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -100
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 100
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        z = x - self.S_pl2.to(x.device)
        return (
            21
            + math.exp(1)
            - 20 * torch.exp(-0.2 * torch.sqrt(torch.sum(torch.square(z), dim=1) / (self.n_dim - 1)))
            - torch.exp(torch.sum(torch.cos(2 * torch.pi * z), dim=1) / (self.n_dim - 1))
        )

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        lb, ub = self.lbound.to(x.device), self.ubound.to(x.device)
        x[:, 1:] = (self.S_pl2.to(x.device) - lb[1:]) / (ub[1:] - lb[1:])
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- P7T1, P7T2 ---
class P7T1(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P7T1"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -80
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 80
        self.coef_1, self.coef_2, self.coef_3 = 100, 1, 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        x_plus, x_minus = x[:, 1:], x[:, :-1]
        return 1 + self.coef_3 * torch.sum(
            self.coef_1 * torch.square(torch.square(x_minus) - x_plus)
            + self.coef_2 * torch.square(1 - x_minus),
            dim=1,
        )

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, 1:] = (1 - self.lbound[1:].to(x.device)) / (
            self.ubound[1:].to(x.device) - self.lbound[1:].to(x.device)
        )
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = self.q(full[:, 1:]) * torch.cos(torch.pi * full[:, 0] / 2)
        f2 = self.q(full[:, 1:]) * torch.sin(torch.pi * full[:, 0] / 2)
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        lb, ub = self.lbound.to(x.device), self.ubound.to(x.device)
        x[:, 1:] = (1 - lb[1:]) / (ub[1:] - lb[1:])
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


class P7T2(PT, Problem):
    def __init__(self, n_dim: int = 50):
        super().__init__()
        self.name = self.current_name = "P7T2"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.ones(n_dim)
        self.lbound[0], self.lbound[1:] = 0, -80
        self.ubound = torch.ones(n_dim)
        self.ubound[1:] = 80
        self.coef = 1

    def q(self, x: torch.Tensor) -> torch.Tensor:
        return 1 + self.coef * torch.sum(torch.square(x), dim=1)

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        n, d = x.shape
        full = torch.ones(n, self.n_dim, device=x.device) * 0.5
        full[:, :d] = x
        full = full * (self.ubound.to(x.device) - self.lbound.to(x.device)) + self.lbound.to(x.device)
        f1 = full[:, 0]
        f2 = self.q(full[:, 1:]) * (1 - torch.sqrt(full[:, 0] / self.q(full[:, 1:])))
        return torch.stack([f1, f2], dim=1)

    def pareto_x(self, sample_size: int = 500) -> torch.Tensor:
        x = torch.ones(sample_size, self.n_dim) * 0.5
        x[:, 0] = torch.arange(sample_size, device=x.device).float() / sample_size
        return x

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API."""
        x = self.pareto_x(2000)
        y = self.evaluate(x)
        return y, y / torch.sum(y, dim=1, keepdim=True)


# --- RE21 ---
class RE21(Problem):
    def __init__(self, n_dim: int = 4, F: float = 10.0, sigma: float = 10.0, L: float = 200.0, E: float = 2e5):
        tmp = F / sigma
        self.F, self.E, self.L = F, E, L
        self.name = self.current_name = "real_one"
        self.n_dim, self.n_obj = n_dim, 2
        self.lbound = torch.tensor([tmp, np.sqrt(2.0) * tmp, np.sqrt(2.0) * tmp, tmp]).float()
        self.ubound = (torch.ones(n_dim) * 3 * tmp).float()

    def evaluate(self, x: torch.Tensor) -> torch.Tensor:
        if isinstance(x, np.ndarray):
            x = torch.from_numpy(x).float()
        if x.ndim == 1:
            x = x.unsqueeze(0)
        lb = self.lbound.to(x.device)
        ub = self.ubound.to(x.device)
        x = x * (ub - lb) + lb
        f1 = self.L * (2 * x[:, 0] + np.sqrt(2.0) * x[:, 1] + torch.sqrt(x[:, 2]) + x[:, 3])
        f1_max = self.L * (2 * ub[0] + np.sqrt(2.0) * ub[1] + torch.sqrt(ub[2]) + ub[3])
        f2 = (self.F * self.L / self.E) * (
            2.0 / x[:, 0] + 2.0 * np.sqrt(2.0) / x[:, 1] - 2.0 * np.sqrt(2.0) / x[:, 2] + 2.0 / x[:, 3]
        )
        f2_max = (self.F * self.L / self.E) * (
            2.0 / lb[0] + 2.0 * np.sqrt(2.0) / lb[1] - 2.0 * np.sqrt(2.0) / ub[2] + 2.0 / lb[3]
        )
        f1, f2 = f1 / f1_max, f2 / f2_max
        return torch.stack([f1, f2], dim=1)

    def pareto_y(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (front, weights) for ground truth. Unified API. Placeholder for RE21 (no analytic front)."""
        front = torch.zeros(1, self.n_obj)
        weights = torch.ones(1, self.n_obj) / self.n_obj
        return front, weights


# --- Registry: only names we support (mDTLZ, P, RE21). Hyper/method stubbed. ---
PROBLEM = {
    "mdtlz1_4_1": lambda: mDTLZ1(m=3, n=6, s=0.35, p=0.5, p_ind=0),
    "mdtlz1_4_2": lambda: mDTLZ1(m=3, n=6, s=0.30, p=0.5, p_ind=1),
    "mdtlz1_4_3": lambda: mDTLZ1(m=3, n=6, s=0.25, p=0.5, p_ind=2),
    "mdtlz1_4_4": lambda: mDTLZ1(m=3, n=6, s=0.20, p=0.5, p_ind=3),
    "mdtlz2_4_1": lambda: mDTLZ2(m=3, n=6, s=1.0, p=0.5, p_ind=0),
    "mdtlz2_4_2": lambda: mDTLZ2(m=3, n=6, s=0.75, p=0.5, p_ind=1),
    "mdtlz2_4_3": lambda: mDTLZ2(m=3, n=6, s=0.50, p=0.5, p_ind=2),
    "mdtlz2_4_4": lambda: mDTLZ2(m=3, n=6, s=0.25, p=0.5, p_ind=3),
    "mdtlz3_4_1": lambda: mDTLZ3(m=3, n=6, s=0.20, p=0.5, p_ind=0),
    "mdtlz3_4_2": lambda: mDTLZ3(m=3, n=6, s=0.18, p=0.5, p_ind=1),
    "mdtlz3_4_3": lambda: mDTLZ3(m=3, n=6, s=0.16, p=0.5, p_ind=2),
    "mdtlz3_4_4": lambda: mDTLZ3(m=3, n=6, s=0.14, p=0.5, p_ind=3),
    "p1t1": lambda: P1T1(),
    "p1t2": lambda: P1T2(),
    "p2t1": lambda: P2T1(),
    "p2t2": lambda: P2T2(),
    "p3t1": lambda: P3T1(),
    "p3t2": lambda: P3T2(),
    "p4t1": lambda: P4T1(),
    "p4t2": lambda: P4T2(),
    "p5t1": lambda: P5T1(),
    "p5t2": lambda: P5T2(),
    "p6t1": lambda: P6T1(),
    "p6t2": lambda: P6T2(),
    "p7t1": lambda: P7T1(),
    "p7t2": lambda: P7T2(),
    "re21_t1": lambda: RE21(),
    "re21_t2": lambda: RE21(F=10, sigma=8, L=200, E=1.8e5),
    "re21_t3": lambda: RE21(F=8, sigma=5, L=200, E=1.5e5),
}


def _hyper_stub(name: str):
    raise NotImplementedError(f"Problem '{name}' requires yahpo_gym. Install it or use mDTLZ/P/RE21 only.")


if hyper is not None:
    PROBLEM["hyper1"] = lambda: hyper(task_id=0, if_gbtree=True)
    PROBLEM["hyper2"] = lambda: hyper(task_id=1, if_gbtree=True)
    PROBLEM["hyper3"] = lambda: hyper(task_id=2, if_gbtree=True)
    PROBLEM["hyper1_dart"] = lambda: hyper(task_id=0, if_gbtree=False)
    PROBLEM["hyper2_dart"] = lambda: hyper(task_id=1, if_gbtree=False)
    PROBLEM["hyper3_dart"] = lambda: hyper(task_id=2, if_gbtree=False)
    PROBLEM["hyper_r1"] = lambda: hyper(task_id=0, instance="iaml_ranger")
    PROBLEM["hyper_r2"] = lambda: hyper(task_id=1, instance="iaml_ranger")
    PROBLEM["hyper_r3"] = lambda: hyper(task_id=2, instance="iaml_ranger")
    PROBLEM["method1_1"] = lambda: hyper(task_num=2, task_id=0, if_methods=True, problem_two_inner_id=0)
    PROBLEM["method1_2"] = lambda: hyper(task_num=2, task_id=1, if_methods=True, problem_two_inner_id=0)
    PROBLEM["method2_1"] = lambda: hyper(task_num=2, task_id=0, if_methods=True, problem_two_inner_id=1)
    PROBLEM["method2_2"] = lambda: hyper(task_num=2, task_id=1, if_methods=True, problem_two_inner_id=1)
    PROBLEM["method3_1"] = lambda: hyper(task_num=2, task_id=0, if_methods=True, problem_two_inner_id=2)
    PROBLEM["method3_2"] = lambda: hyper(task_num=2, task_id=1, if_methods=True, problem_two_inner_id=2)
else:
    for key in [
        "hyper1", "hyper2", "hyper3",
        "hyper1_dart", "hyper2_dart", "hyper3_dart",
        "hyper_r1", "hyper_r2", "hyper_r3",
        "method1_1", "method1_2", "method2_1", "method2_2", "method3_1", "method3_2",
    ]:
        PROBLEM[key] = (lambda k: lambda: _hyper_stub(k))(key)


# Standard run: problem_name_list = problems[problem_id]; problem_list = [get_problem(n) for n in problem_name_list]
problems: dict[int, List[str]] = {
    0: ["mdtlz1_4_1", "mdtlz1_4_2", "mdtlz1_4_3", "mdtlz1_4_4"],
    1: ["mdtlz2_4_1", "mdtlz2_4_2", "mdtlz2_4_3", "mdtlz2_4_4"],
    2: ["mdtlz3_4_1", "mdtlz3_4_2", "mdtlz3_4_3", "mdtlz3_4_4"],
    3: ["p1t1", "p1t2"],
    4: ["p2t1", "p2t2"],
    5: ["p3t1", "p3t2"],
    6: ["p4t1", "p4t2"],
    7: ["p5t1", "p5t2"],
    8: ["p6t1", "p6t2"],
    9: ["p7t1", "p7t2"],
    10: ["hyper1", "hyper2", "hyper3"],
    11: ["hyper1_dart", "hyper2_dart", "hyper3_dart"],
    12: ["hyper_r1", "hyper_r2", "hyper_r3"],
    13: ["method1_1", "method1_2"],
    14: ["method2_1", "method2_2"],
    15: ["method3_1", "method3_2"],
    16: ["re21_t1", "re21_t2", "re21_t3"],
}


def get_problem(name: str):
    """Return problem instance for given name (lowercase)."""
    name = name.lower()
    if name not in PROBLEM:
        raise KeyError(f"Problem not found: {name}")
    return PROBLEM[name]()


def get_problem_list(problem_id: int) -> List:
    """Return list of problem instances for problem_id (same as original: problems[problem_id] -> get_problem each)."""
    if problem_id not in problems:
        raise KeyError(f"problem_id not found: {problem_id}")
    return [get_problem(n) for n in problems[problem_id]]
