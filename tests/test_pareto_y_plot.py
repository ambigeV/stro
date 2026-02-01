"""
Test that each problem yields a valid pareto_y (front + weights) and plot the fronts.

Run from project root:
  python -m pytest tests/test_pareto_y_plot.py -v
  python tests/test_pareto_y_plot.py

Plotting requires: pip install matplotlib
"""
from __future__ import annotations

import os
import sys

import torch

# Ensure stro is importable
_project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _project_root)

# Set yahpo_gym data path so it finds stro/problems/yahpo_data (encoding.json etc.)
# regardless of cwd (e.g. when running from tests/).
try:
    from yahpo_gym import local_config
    _yahpo_data = os.path.join(_project_root, "stro", "problems", "yahpo_data")
    if os.path.isdir(_yahpo_data):
        local_config.init_config()
        local_config.set_data_path(_yahpo_data)
except ImportError:
    pass

from stro.problems.real_problem import get_problem, problems

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    plt = None
    _HAS_MPL = False


# Ground-truth files in stro/problems/ground use stems like "hp", "hp_ranger", "two_first_new".
# Map problem_id -> stem so pareto_y(ground_dir, problem_id, problem_name=stem) finds the file.
GROUND_STEM: dict[int, str] = {
    10: "hp",
    11: "hp",
    12: "hp_ranger",
    13: "two_first_new",
    14: "two_second_new",
    15: "two_third_new",
    16: "real_one",
}


def _ground_dir() -> str:
    """Path to stro/problems/ground (so 10_hp_truth.pth etc. are found)."""
    return os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "stro", "problems", "ground",
    )


def _get_front_and_weights(problem_id: int, problem_name: str, problem, task_id: int = 0):
    """Return (front, weights) for this problem. Uses ground file for hyper/method/RE21 when available."""
    if hasattr(problem, "hyper_info"):
        stem = GROUND_STEM.get(problem_id)
        print(problem_id, problem_name, stem)
        if stem is not None:
            front, weights = problem.pareto_y(
                ground_dir=_ground_dir(),
                problem_id=problem_id,
                problem_name=stem,
            )
        else:
            front, weights = problem.pareto_y()
    else:
        front, weights = problem.pareto_y()
        # RE21 (problem_id 16): load from file if present so plot shows real front
        if problem_id in GROUND_STEM:
            path = os.path.join(_ground_dir(), f"{problem_id}_{GROUND_STEM[problem_id]}_truth.pth")
            print(path)
            if os.path.isfile(path):
                import numpy as np
                data = torch.load(path, weights_only=False)
                f = data["front"][task_id]
                if isinstance(f, torch.Tensor):
                    front = f[:, : problem.n_obj].float()
                else:
                    front = torch.from_numpy(np.asarray(f)[:, : problem.n_obj]).float()
                w = data["weight"][task_id]
                weights = w.float() if isinstance(w, torch.Tensor) else torch.tensor(w).float()
    return front, weights


def _plot_front_2d(ax, front: torch.Tensor, title: str, weights: torch.Tensor | None = None):
    """Plot 2-objective front (and optional weight vectors)."""
    f = front.detach().cpu().numpy()
    if f.size == 0:
        ax.text(0.5, 0.5, "No front", ha="center", va="center", transform=ax.transAxes)
        return
    ax.scatter(f[:, 0], f[:, 1], s=8, alpha=0.8, label="front")
    if weights is not None and weights.numel() > 0:
        w = weights.detach().cpu().numpy()
        if w.ndim == 1:
            w = w.reshape(1, -1)
        if w.shape[0] <= 20:
            ax.scatter(w[:, 0], w[:, 1], s=30, marker="*", c="orange", label="weights", zorder=5)
    ax.set_title(title)
    ax.set_xlabel("f1")
    ax.set_ylabel("f2")
    ax.legend(loc="best", fontsize=8)
    ax.grid(True, alpha=0.3)


def _plot_front_3d(ax, front: torch.Tensor, title: str):
    """Plot 3-objective front."""
    f = front.detach().cpu().numpy()
    if f.size == 0:
        ax.text2D(0.5, 0.5, "No front", ha="center", va="center", transform=ax.transAxes)
        return
    ax.scatter(f[:, 0], f[:, 1], f[:, 2], s=8, alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("f1")
    ax.set_ylabel("f2")
    ax.set_zlabel("f3")


def test_pareto_y_per_problem_id():
    """For each problem_id, obtain pareto_y for each task and assert non-empty where expected."""
    ground_dir = _ground_dir()
    print(ground_dir)
    for problem_id, problem_name_list in problems.items():
        print(problem_id, problem_name_list)
        for task_id, problem_name in enumerate(problem_name_list):
            try:
                p = get_problem(problem_name)
            except NotImplementedError:
                continue
            print(p)
            front, weights = _get_front_and_weights(problem_id, problem_name, p, task_id=task_id)
            if problem_id <= 9:
                assert front.numel() > 0, f"{problem_id} {problem_name}: expected non-empty front"
            if problem_id in GROUND_STEM:
                path = os.path.join(ground_dir, f"{problem_id}_{GROUND_STEM[problem_id]}_truth.pth")
                if os.path.isfile(path):
                    assert front.numel() > 0, f"{problem_id} {problem_name}: expected non-empty front from {path}"


def run_plots(out_dir: str | None = None):
    """Obtain pareto_y for each problem group and plot fronts. Call from script."""
    if not _HAS_MPL:
        print("Skipping plots: matplotlib not installed. pip install matplotlib to plot.")
        return
    if out_dir is None:
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "plots")
    os.makedirs(out_dir, exist_ok=True)

    for problem_id, problem_name_list in problems.items():
        try:
            problem_list = [get_problem(n) for n in problem_name_list]
        except NotImplementedError:
            print(f"Skipping problem_id={problem_id} (e.g. yahpo_gym not available)")
            continue
        n_obj = problem_list[0].n_obj
        n_tasks = len(problem_list)

        if n_obj == 2:
            fig, axes = plt.subplots(1, n_tasks, figsize=(4 * n_tasks, 4))
            if n_tasks == 1:
                axes = [axes]
            for t, (ax, name, p) in enumerate(zip(axes, problem_name_list, problem_list)):
                front, weights = _get_front_and_weights(problem_id, name, p, task_id=t)
                _plot_front_2d(ax, front, f"pid={problem_id} {name}", weights)
            fig.suptitle(f"problem_id={problem_id} (n_obj=2)", y=1.02)
        else:
            fig, axes = plt.subplots(1, n_tasks, subplot_kw={"projection": "3d"}, figsize=(4 * n_tasks, 4))
            if n_tasks == 1:
                axes = [axes]
            for t, (ax, name, p) in enumerate(zip(axes, problem_name_list, problem_list)):
                front, weights = _get_front_and_weights(problem_id, name, p, task_id=t)
                _plot_front_3d(ax, front, f"pid={problem_id} {name}")
            fig.suptitle(f"problem_id={problem_id} (n_obj=3)", y=1.02)

        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, f"pareto_y_pid_{problem_id}.png"), dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_dir}/pareto_y_pid_{problem_id}.png")

    print(f"Plots written to {os.path.abspath(out_dir)}")


if __name__ == "__main__":
    # Always run the test (obtain pareto_y for each problem)
    test_pareto_y_per_problem_id()
    # Then plot if matplotlib is available
    run_plots()
