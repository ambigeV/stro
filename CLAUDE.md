# CLAUDE.md

Guidance for Claude Code and other coding agents working in this repository. `README.md` is the full reference (argument tables, problem list, output format, troubleshooting). This file is the short version of what to know before running or changing anything.

## What this is

STRO is a framework for multi-task, multi-objective Bayesian optimization with Gaussian-process surrogates (PyTorch + GPyTorch). A `problem_id` selects a group of 2–4 related tasks that are optimized together. Designs live in `[0, 1]^d` and all objectives are **minimized**.

## Commands

Run everything from the repository root; `run_minimal.py` imports `stro` and `mto` relative to it.

```bash
pip install -r requirements.txt                                   # Python 3.10, pinned versions
python run_minimal.py --problem_id 16 --method parego --trial 0   # one optimization, ~15 s
python compute_igd_plus.py --problem_id 16 --method parego        # IGD+ of the saved run
python tests/test_igd_plus.py                                     # tests, plain script, no pytest
```

Methods: `parego`, `parego_amt`, `inverse_parego`, `full_mtgp`, `quasi_mtgp`, `zero_mtgp`, `inv_mtgp`. Problems: `0`–`16`. Add `--async_run` for the asynchronous loop.

## Before running anything

- **Tracked build and result files.** `__pycache__/`, `data/16/` and `tests/plots/` are committed. To avoid dirtying the tree, set `PYTHONDONTWRITEBYTECODE=1` and pass `--data_dir <temp dir>` to both `run_minimal.py` and `compute_igd_plus.py`. `tests/test_pareto_y_plot.py` rewrites the PNGs in `tests/plots/`.
- **Keep budgets small** while checking that something runs: `--max_iters 1` or `2`. Problem 16 is the fastest (4 dimensions, 3 tasks).
- **Allow time for the big ones.** One round of `quasi_mtgp` took about 80 s on problem 3 (50 dimensions) and about 5 min on problem 0 (4 tasks) on a laptop CPU. Problems 5–9 and 1–2 have the same sizes.
- **Use the pinned environment.** The HPO problems (10–15) depend on the `ConfigSpace` and `numpy` versions in `requirements.txt`.

## Layout

| Path | Role |
|------|------|
| `run_minimal.py` | Entry point; `build_method_zoo` maps a method name to surrogates + method |
| `mto.py` | `MTO` loop: fit surrogates, update task relations, sync/async stepping |
| `compute_igd_plus.py` | Scores saved runs against reference fronts |
| `stro/surrogates/` | Forward and inverse GP surrogates (`forward_gp.py`, `forward_mtgp.py`, `hadamard_gp.py`, `inverse_*.py`) |
| `stro/methods/` | Proposal logic (`ParEGOPosthoc`, `ParEGOAMT`, `FullMTGP`) |
| `stro/schedulers/` | Task selection for the asynchronous loop |
| `stro/problems/` | Problem classes, the `problems` registry (`real_problem.py`), reference fronts (`ground/`), bundled YAHPO data |
| `stro/utils/` | Scalarization, non-dominated sorting, `metrics.igd_plus` |

## Things that have already gone wrong here

- **`stro/refine_new.py` is legacy and not runnable.** It imports modules that are not in this repository. Do not try to make it work by guessing them; use `run_minimal.py`.
- **GP prediction needs eval mode.** Call `model.eval()` and `likelihood.eval()` before predicting on new inputs, otherwise GPyTorch raises "You must train on the training inputs!".
- **Do not assign a plain tensor to a GPyTorch parameter** such as `raw_noise`. Copy in place under `torch.no_grad()` with `.copy_(...)`.
- **Use `linear_operator` operators, not `gpytorch.lazy.*`.** With the pinned GPyTorch the old lazy-tensor shims recurse without end (see `TransferKernel.forward` in `stro/surrogates/hadamard_gp.py`).
- **`if_gbtree` defaults to `False` in `stro/problems/hyper.py`.** The two-task HPO problems (13–15) rely on that default; changing it breaks them with an `IndexError`.

## Facts that affect results

- Runs are **not seeded**; repeated runs give different numbers.
- The default budget (`--sample_size 5 --max_iters 10`) is a smoke test. The budget of the original experiments is `--sample_size 20 --max_iters 80` over trials 0–9.
- IGD+ is the standard indicator for minimization, lower is better, and matches `pymoo.indicators.igd_plus.IGDPlus`. Values are raw, with no log transform.
- Problems 13–15 have 3 objectives here.

## Verifying a change

1. `python tests/test_igd_plus.py` passes (8 tests).
2. One short run for every method you touched, for example `python run_minimal.py --problem_id 16 --method quasi_mtgp --max_iters 2 --data_dir <temp dir>`. If you changed an HPO problem, also run one of problems 10–15.
3. `git status` shows only the files you meant to change.
