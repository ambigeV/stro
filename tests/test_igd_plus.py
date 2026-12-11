"""
Tests for stro.utils.metrics.igd_plus and the reference fronts it is computed against.

Run from project root:
  python -m pytest tests/test_igd_plus.py -v
  python tests/test_igd_plus.py
"""
from __future__ import annotations

import os
import sys

import torch

# Ensure stro is importable
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

from stro.utils.metrics import igd_plus


def test_hand_computed_value():
    # z=(0,1): a-z=(0.5,-0.5) -> (0.5,0) -> 0.5 ; z=(1,0): (-0.5,0.5) -> (0,0.5) -> 0.5
    front = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
    solutions = torch.tensor([[0.5, 0.5]])
    assert abs(igd_plus(front, solutions) - 0.5) < 1e-12


def test_zero_when_solutions_dominate_front():
    torch.manual_seed(0)
    front = torch.rand(40, 3)
    assert igd_plus(front, front.clone()) == 0.0
    assert igd_plus(front, front - 0.1) == 0.0


def test_positive_when_solutions_are_worse():
    # Linear front f1 + f2 = 1 shifted by 0.1 in both objectives: the closest solution to
    # each reference point is its own shifted copy, at distance sqrt(0.1^2 + 0.1^2).
    t = torch.linspace(0.0, 1.0, 21, dtype=torch.float64)
    front = torch.stack([t, 1.0 - t], dim=1)
    expected = (2 * 0.1**2) ** 0.5
    assert abs(igd_plus(front, front + 0.1) - expected) < 1e-12


def test_matches_pymoo():
    from pymoo.indicators.igd_plus import IGDPlus

    torch.manual_seed(1)
    for m in (2, 3):
        front = torch.rand(60, m, dtype=torch.float64)
        solutions = torch.rand(25, m, dtype=torch.float64)
        expected = float(IGDPlus(front.numpy())(solutions.numpy()))
        assert abs(igd_plus(front, solutions) - expected) < 1e-10


def test_dominated_points_do_not_change_value():
    torch.manual_seed(2)
    front = torch.rand(30, 2)
    solutions = torch.rand(10, 2)
    with_dominated = torch.cat([solutions, solutions + 0.3], dim=0)
    assert abs(igd_plus(front, solutions) - igd_plus(front, with_dominated)) < 1e-12


def test_never_increases_with_more_evaluations():
    torch.manual_seed(3)
    front = torch.rand(30, 3)
    Y = torch.rand(40, 3)
    values = [igd_plus(front, Y[:n]) for n in range(1, Y.shape[0] + 1)]
    assert all(b <= a + 1e-12 for a, b in zip(values, values[1:]))


def test_rejects_bad_shapes():
    for front, solutions in [
        (torch.rand(5, 2), torch.rand(5, 3)),
        (torch.rand(0, 2), torch.rand(5, 2)),
        (torch.rand(5, 2), torch.rand(0, 2)),
        (torch.rand(5), torch.rand(5, 2)),
    ]:
        try:
            igd_plus(front, solutions)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for {tuple(front.shape)} vs {tuple(solutions.shape)}")


def test_reference_front_for_every_task():
    """Every task of every problem_id has a non-empty reference front of width n_obj."""
    from stro.problems.get_problem import get_problem_list, get_reference_fronts, problems

    for problem_id, names in problems.items():
        try:
            problem_list = get_problem_list(problem_id)
        except NotImplementedError:
            continue  # HPO problems without yahpo_gym installed
        fronts = get_reference_fronts(problem_id)
        assert len(fronts) == len(names)
        for p, front in zip(problem_list, fronts):
            assert front.ndim == 2 and front.shape[0] > 1, f"{problem_id} {p.name}: {tuple(front.shape)}"
            assert front.shape[1] == p.n_obj, f"{problem_id} {p.name}: {tuple(front.shape)}"
            assert torch.isfinite(front).all(), f"{problem_id} {p.name}: non-finite front"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print("ok", name)
