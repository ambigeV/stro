# stro/problems/get_problem.py
"""
Single entry: get_problem(name), get_problem_list(problem_id), get_problem_with_front(name),
get_reference_fronts(problem_id).
Uses real_problem.get_problem; supports all names in real_problem.PROBLEM including hyper/method/re21.
"""
from __future__ import annotations
import os
from typing import List, Tuple, Any
import numpy as np
import torch
from stro.problems.base import Problem
from stro.problems.real_problem import get_problem, get_problem_list, problems

# Ground-truth fronts for problems without an analytic front (HPO 10-15, RE21 16)
_GROUND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ground")


def get_problem_with_front(
    name: str,
    ground_dir: str | None = None,
    problem_id: int | None = None,
    problem_name: str | None = None,
) -> Tuple[Problem, torch.Tensor, torch.Tensor]:
    """
    Return (problem, ref_weights, ref_front) for ground truth / posthoc evaluation.
    For hyper: pass ground_dir (e.g. './ground'), problem_id, problem_name to load
    from ground_dir/{problem_id}_{problem_name}_truth.pth when available.
    """
    p = get_problem(name)
    if hasattr(p, "pareto_y"):
        if hasattr(p, "hyper_info"):
            ref_front, ref_w = p.pareto_y(
                ground_dir=ground_dir,
                problem_id=problem_id,
                problem_name=problem_name,
            )
        else:
            ref_front, ref_w = p.pareto_y()
        return p, ref_w, ref_front
    return p, torch.zeros(1, p.n_obj), torch.zeros(1, p.n_obj)


def get_reference_fronts(problem_id: int, ground_dir: str | None = None) -> List[torch.Tensor]:
    """
    Reference Pareto front of every task of problem_id, each (n_ref, n_obj), e.g. for IGD+.
    If ground_dir/{problem_id}_{current_name}_truth.pth exists (HPO problems 10-15 and RE21,
    which have no analytic front) the front of task i is its "front"[i]; otherwise the
    analytic problem.pareto_y() is used. ground_dir defaults to stro/problems/ground.
    """
    ground_dir = ground_dir or _GROUND_DIR
    fronts: List[torch.Tensor] = []
    ground = None
    for task_index, p in enumerate(get_problem_list(problem_id)):
        path = os.path.join(ground_dir, f"{problem_id}_{getattr(p, 'current_name', '')}_truth.pth")
        if os.path.isfile(path):
            if ground is None:
                ground = torch.load(path, weights_only=False)
            f = ground["front"][task_index]
            if not isinstance(f, torch.Tensor):
                f = torch.from_numpy(np.asarray(f))
            front = f[:, : p.n_obj].float()
        else:
            front, _ = p.pareto_y()
        if front.numel() == 0:
            raise FileNotFoundError(
                f"No reference front for problem_id {problem_id} task {task_index}: expected {path}"
            )
        fronts.append(front)
    return fronts


__all__ = [
    "get_problem",
    "get_problem_list",
    "problems",
    "get_problem_with_front",
    "get_reference_fronts",
]
