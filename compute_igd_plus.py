"""
IGD+ of saved runs: reads data/{problem_id}/{method}/trial_*/result.pth (written by
run_minimal.py) and compares every task's evaluated objectives with its reference front
(analytic for problems 0-9, stro/problems/ground for 10-16).

  python compute_igd_plus.py --problem_id 16 --method parego
  python compute_igd_plus.py --problem_id 16        # every method found under data/16/
"""
import argparse
import glob
import os
import re

import torch

from stro.problems.get_problem import get_reference_fronts, problems
from stro.utils.metrics import igd_plus


def find_trials(method_dir: str) -> list[tuple[int, str]]:
    """(trial_id, result path) for every trial_*/result.pth under method_dir, sorted by trial id."""
    trials = []
    for path in glob.glob(os.path.join(method_dir, "trial_*", "result.pth")):
        m = re.fullmatch(r"trial_(\d+)", os.path.basename(os.path.dirname(path)))
        if m:
            trials.append((int(m.group(1)), path))
    return sorted(trials)


def igd_plus_per_task(result_path: str, fronts: list[torch.Tensor]) -> list[float]:
    """IGD+ of each task's evaluated objectives Y against its reference front."""
    Y = torch.load(result_path, weights_only=True)["Y"]
    if len(Y) != len(fronts):
        raise ValueError(f"{result_path}: {len(Y)} tasks saved, but the problem has {len(fronts)}")
    return [igd_plus(front, y.cpu()) for front, y in zip(fronts, Y)]


def main():
    parser = argparse.ArgumentParser(description="IGD+ of saved runs (mean and std over trials).")
    parser.add_argument("--problem_id", type=int, required=True, help="Key in problems dict.")
    parser.add_argument("--method", type=str, default=None, help="Method name; default: every method found.")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory of saved runs.")
    args = parser.parse_args()

    if args.problem_id not in problems:
        raise KeyError(f"problem_id {args.problem_id} not in problems. Valid keys: {list(problems.keys())}")
    problem_dir = os.path.join(args.data_dir, str(args.problem_id))
    if args.method is not None:
        methods = [args.method]
    else:
        methods = sorted(
            d for d in (os.listdir(problem_dir) if os.path.isdir(problem_dir) else [])
            if find_trials(os.path.join(problem_dir, d))
        )
    runs = {m: find_trials(os.path.join(problem_dir, m)) for m in methods}
    runs = {m: t for m, t in runs.items() if t}
    if not runs:
        raise FileNotFoundError(
            f"No trial_*/result.pth found under {os.path.join(problem_dir, args.method or '<method>')}"
        )

    task_names = problems[args.problem_id]
    fronts = get_reference_fronts(args.problem_id)
    print(f"Problem {args.problem_id}: {', '.join(task_names)}")
    for method, trials in runs.items():
        # values[trial][task]
        values = torch.tensor([igd_plus_per_task(path, fronts) for _, path in trials], dtype=torch.float64)
        n = values.shape[0]
        print(f"Method {method}: {n} trial(s) {[t for t, _ in trials]}")
        for task_id, name in enumerate(task_names):
            col = values[:, task_id]
            spread = f" +- {col.std().item():.4f} (sample std)" if n > 1 else ""
            print(f"  task {task_id} ({name}): IGD+ {col.mean().item():.4f}{spread}")


if __name__ == "__main__":
    main()
