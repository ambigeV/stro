# stro/problems/get_problem.py
"""
Single entry: get_problem(name), get_problem_list(problem_id), get_problem_with_front(name).
Uses real_problem.get_problem; supports all names in real_problem.PROBLEM including hyper/method/re21.
"""
from __future__ import annotations
from typing import Tuple, Any
import torch
from stro.problems.base import Problem
from stro.problems.real_problem import get_problem, get_problem_list, problems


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


__all__ = ["get_problem", "get_problem_list", "problems", "get_problem_with_front"]
