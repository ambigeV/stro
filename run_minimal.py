"""
Minimal run: multi-task via get_problem_list(problem_id); method from METHOD registry.
Method zoo: parego, inverse_parego, full_mtgp, quasi_mtgp, zero_mtgp, inv_mtgp, parego_amt.
Saves under data/{problem_id}/{method_name}/trial_{trial_id}/ with config and result.
"""
import argparse
import json
import os

import torch
from scipy.stats import qmc

from stro.problems.real_problem import problems
from stro.problems.get_problem import get_problem_list
from stro.surrogates import (
    SingleTaskForwardGP,
    SingleTaskInverseGP,
    ForwardMTGP,
    ForwardTransferTGP,
    InverseMTGP,
)
from stro.methods import METHOD, FullMTGP, ParEGOPosthoc, ParEGOAMT
from stro.schedulers import AsyncScheduler, TransferAwareScheduler
from mto import MTO, MTOConfig

# Pool size for all inverse-pool methods; single-task train_iter=200, multitask train_iter=600
POOL_SIZE = 10000
SINGLE_TRAIN_ITER = 200
MULTI_TRAIN_ITER = 600

METHOD_ZOO_NAMES = {"parego", "inverse_parego", "full_mtgp", "quasi_mtgp", "zero_mtgp", "inv_mtgp", "parego_amt"}


def build_method_zoo(method_name: str, device: torch.device):
    """
    Build (forward, inverse, method) for the method zoo.
    Valid names: parego, inverse_parego, full_mtgp, quasi_mtgp, zero_mtgp, inv_mtgp, parego_amt.
    """
    cheby_weight = 0.05
    lcb_beta = 0.5
    if method_name == "parego":
        forward = SingleTaskForwardGP(
            cheby_weight=cheby_weight,
            train_iter=SINGLE_TRAIN_ITER,
            device=device,
        )
        inverse = None
        method = ParEGOPosthoc(opt_iter=15, num_restart=4)
        return forward, inverse, method
    if method_name == "parego_amt":
        forward = SingleTaskForwardGP(
            cheby_weight=cheby_weight,
            train_iter=SINGLE_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = None
        method = ParEGOAMT(
            opt_iter=20, num_restart=8, min_points=5, n_offspring=500,
            model_type="mvarnorm", elite_rate=0.1, cheby_weight=0.05,
        )
        return forward, inverse, method
    if method_name == "inverse_parego":
        forward = SingleTaskForwardGP(
            cheby_weight=cheby_weight,
            train_iter=SINGLE_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = SingleTaskInverseGP(train_iter=SINGLE_TRAIN_ITER, device=device)
        method = FullMTGP(pool_size=POOL_SIZE)
        return forward, inverse, method
    if method_name == "full_mtgp":
        forward = ForwardMTGP(
            cheby_weight=cheby_weight,
            train_iter=MULTI_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = InverseMTGP(train_iter=MULTI_TRAIN_ITER, device=device)
        method = FullMTGP(pool_size=POOL_SIZE)
        return forward, inverse, method
    if method_name == "quasi_mtgp":
        forward = ForwardTransferTGP(
            cheby_weight=cheby_weight,
            train_iter=MULTI_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = InverseMTGP(train_iter=MULTI_TRAIN_ITER, device=device)
        method = FullMTGP(pool_size=POOL_SIZE)
        return forward, inverse, method
    if method_name == "zero_mtgp":
        forward = ForwardMTGP(
            cheby_weight=cheby_weight,
            train_iter=MULTI_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = SingleTaskInverseGP(train_iter=SINGLE_TRAIN_ITER, device=device)
        method = FullMTGP(pool_size=POOL_SIZE)
        return forward, inverse, method
    if method_name == "inv_mtgp":
        forward = SingleTaskForwardGP(
            cheby_weight=cheby_weight,
            train_iter=SINGLE_TRAIN_ITER,
            lcb_beta=lcb_beta,
            device=device,
        )
        inverse = InverseMTGP(train_iter=MULTI_TRAIN_ITER, device=device)
        method = FullMTGP(pool_size=POOL_SIZE)
        return forward, inverse, method
    raise KeyError(f"Unknown method zoo name: {method_name!r}")


def build_async_scheduler(
    forward,
    method,
    per_task_budget: int,
    threshold: float = 0.0,
    if_adapt: bool = False,
    strategy: str = "softmax",
):
    """Async scheduler: TransferAwareScheduler when forward/method expose task relation, else AsyncScheduler (single-task forward)."""
    has_forward = callable(getattr(forward, "get_task_relation_matrix", None))
    has_method = callable(getattr(method, "get_task_relation_matrix", None))
    if has_forward or has_method:
        return TransferAwareScheduler(
            budget_limit=per_task_budget,
            threshold=threshold,
            if_adapt=if_adapt,
            strategy=strategy,
        )
    return AsyncScheduler()


def main():
    parser = argparse.ArgumentParser(description="Minimal MTO run with multi-task problem list.")
    parser.add_argument("--problem_id", type=int, default=16, help="Key in problems dict (e.g. 16 = re21_t1,t2,t3).")
    parser.add_argument(
        "--method", type=str, default="parego",
        help=f"Method name. Zoo: {sorted(METHOD_ZOO_NAMES)}; or METHOD: {list(METHOD.keys())}.",
    )
    parser.add_argument("--trial", type=int, default=0, help="Trial number for saving under data/problem/method/trial_{trial}/.")
    parser.add_argument("--data_dir", type=str, default="data", help="Root directory for saving experiment data.")
    parser.add_argument("--sample_size", type=int, default=5, help="LHS initial points per task.")
    parser.add_argument("--max_iters", type=int, default=10, help="Max optimization rounds (sync) or steps (async).")
    parser.add_argument("--async_run", action="store_true", help="Use async loop; scheduler from task relation when available.")
    parser.add_argument("--device", type=str, default="cpu", help="Device for tensors.")
    args = parser.parse_args()

    device = torch.device(args.device)
    problem_id = args.problem_id
    method_name = args.method
    trial_id = args.trial
    data_dir = args.data_dir
    sample_size = args.sample_size
    max_iters = args.max_iters
    async_run = getattr(args, "async_run", False)

    if problem_id not in problems:
        raise KeyError(f"problem_id {problem_id} not in problems. Valid keys: {list(problems.keys())}")
    if method_name not in METHOD and method_name not in METHOD_ZOO_NAMES:
        raise KeyError(
            f"method {method_name!r} not in METHOD or method zoo. "
            f"Valid: {list(METHOD.keys())} or {METHOD_ZOO_NAMES}"
        )

    # Multi-task: get problem list for this problem_id
    problem_list = get_problem_list(problem_id)
    problem_names = problems[problem_id]
    n_tasks = len(problem_list)
    n_dim = problem_list[0].n_dim
    n_obj = problem_list[0].n_obj
    per_task_budget = sample_size + max_iters

    # LHS init per task (design in [0, 1]^n_dim)
    sampler = qmc.LatinHypercube(d=n_dim)
    X_inits = []
    Y_inits = []
    for p in problem_list:
        X_init = torch.tensor(sampler.random(n=sample_size), dtype=torch.float32)
        Y_init = p.evaluate(X_init)
        X_inits.append(X_init)
        Y_inits.append(Y_init)

    if method_name in METHOD_ZOO_NAMES:
        forward, inverse, method = build_method_zoo(method_name, device)
    elif method_name in METHOD:
        forward = SingleTaskForwardGP(cheby_weight=0.05, train_iter=SINGLE_TRAIN_ITER, device=device)
        inverse = None
        method_cls = METHOD[method_name]
        method = method_cls(opt_iter=15, num_restart=4)
    else:
        raise KeyError(f"method {method_name!r} not found")

    config = MTOConfig(
        synchronous=not async_run,
        max_iters=max_iters,
        per_task_budget=per_task_budget,
    )
    scheduler = None
    if async_run:
        scheduler = build_async_scheduler(forward, method, per_task_budget)

    mto = MTO(
        problems=problem_list,
        X_init=X_inits,
        Y_init=Y_inits,
        forward=forward,
        method=method,
        inverse=inverse,
        scheduler=scheduler,
        config=config,
        device=device,
    )
    result = mto.run()

    # Save under data/{problem_id}/{method_name}/trial_{trial_id}/ with config and result
    trial_dir = os.path.join(data_dir, str(problem_id), method_name, f"trial_{trial_id}")
    os.makedirs(trial_dir, exist_ok=True)

    config_dict = {
        "problem_id": problem_id,
        "problem_names": problem_names,
        "method": method_name,
        "trial": trial_id,
        "sample_size": sample_size,
        "max_iters": max_iters,
        "per_task_budget": per_task_budget,
        "synchronous": config.synchronous,
        "n_tasks": n_tasks,
        "n_dim": n_dim,
        "n_obj": n_obj,
    }
    config_path = os.path.join(trial_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(config_dict, f, indent=2)
    print("Wrote", config_path)

    result_path = os.path.join(trial_dir, "result.pth")
    torch.save(
        {
            "X": result["X"],
            "Y": result["Y"],
            "budgets": result["budgets"],
            "history": result["history"],
        },
        result_path,
    )
    print("Wrote", result_path)

    print("Problem id:", problem_id, "names:", problem_names)
    for t in range(n_tasks):
        print(f"  task {t}: X {result['X'][t].shape}, Y {result['Y'][t].shape}, budget {result['budgets'][t]}")
    print("history (round, task_id):", result["history"])


if __name__ == "__main__":
    main()
