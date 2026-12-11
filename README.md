# STRO — Multi-Task Surrogate Optimization

A Python framework for **multi-task, multi-objective Bayesian optimization** with Gaussian-process surrogates. It supports ParEGO-style scalarization, Hadamard multitask GPs, transfer GPs, inverse models (weight → solution), and transfer-aware asynchronous scheduling.

This README is written so that a person or an AI coding assistant (Claude and similar) can set the project up and run it without reading the source first. Every command below is meant to be run **from the repository root**.

## Quick start

```bash
# 1. Install (Python 3.10; versions are pinned)
pip install -r requirements.txt

# 2. Run one optimization (about 15 s on a laptop CPU)
python run_minimal.py --problem_id 16 --method parego --trial 0

# 3. Score it with IGD+
python compute_igd_plus.py --problem_id 16 --method parego

# 4. Run the tests (plain scripts, pytest not required)
python tests/test_igd_plus.py
```

Step 2 ends with output of this shape:

```
Wrote data/16/parego/trial_0/config.json
Wrote data/16/parego/trial_0/result.pth
Problem id: 16 names: ['re21_t1', 're21_t2', 're21_t3']
  task 0: X torch.Size([15, 4]), Y torch.Size([15, 2]), budget 15
  task 1: X torch.Size([15, 4]), Y torch.Size([15, 2]), budget 15
  task 2: X torch.Size([15, 4]), Y torch.Size([15, 2]), budget 15
history (round, task_id): [(0, 0), (0, 1), (0, 2), (1, 0), ...]
```

Step 3 prints one line per task, for example `task 0 (re21_t1): IGD+ 0.0782`. Runs are not seeded, so the numbers differ from run to run.

## Concepts

- **Task:** one multi-objective problem. A `problem_id` selects a group of 2–4 related tasks that are optimized together.
- **Conventions:** designs `x` live in `[0, 1]^d`; all objectives are **minimized**.
- **Forward surrogate:** maps `x` (and optionally the task id) to a Chebyshev-scalarized objective.
- **Inverse surrogate:** maps a weight vector `w` and a task id to a distribution over solutions (mean, std), used to generate candidates.
- **Method:** proposes the next `x` for a task (LCB minimization, inverse sampling, AMT mixture).
- **Loop:** synchronous (every task gets one evaluation per round) or asynchronous (a scheduler picks one task per step).
- **Task relation matrix:** optional K×K matrix (task correlation or transfer similarity) that the asynchronous scheduler uses to pick the next task.

## Repository layout

| Path | Description |
|------|-------------|
| `run_minimal.py` | Entry point: builds problem + method, runs the optimization, saves results |
| `compute_igd_plus.py` | IGD+ of saved runs against each task's reference front |
| `mto.py` | `MTO` backbone: fit surrogates, update task relations, sync/async loop |
| `stro/surrogates/` | Forward (`SingleTaskForwardGP`, `ForwardMTGP`, `ForwardTransferTGP`) and inverse (`SingleTaskInverseGP`, `InverseMTGP`, `InverseTransferTGP`) GP surrogates |
| `stro/methods/` | Proposal logic: `ParEGOPosthoc`, `ParEGOAMT`, `FullMTGP` |
| `stro/schedulers/` | `AsyncScheduler`, `TransferAwareScheduler` |
| `stro/problems/` | Problems, the `problems` registry, reference fronts (`ground/`), bundled YAHPO data (`yahpo_data/`) |
| `stro/state/` | `TaskState`: X, Y, budget, optional `task_relation` |
| `stro/utils/` | Scalarization, non-dominated sorting, `metrics.igd_plus` |
| `tests/` | `test_igd_plus.py`, `test_pareto_y_plot.py` |
| `stro/refine_new.py` | **Legacy** experiment script kept for reference. It is **not runnable** here, see [Known limitations](#known-limitations) |

## Running an optimization

```bash
python run_minimal.py --problem_id 16 --method parego --trial 0

# Asynchronous run with the transfer-aware scheduler
python run_minimal.py --problem_id 16 --method quasi_mtgp --async_run --trial 0
```

| Argument | Default | Meaning |
|----------|---------|---------|
| `--problem_id` | `16` | Task group, see [Problems](#problems) |
| `--method` | `parego` | One of the names in [Methods](#methods) |
| `--trial` | `0` | Trial index, only used in the output path |
| `--sample_size` | `5` | Latin-hypercube initial points per task |
| `--max_iters` | `10` | Sync: rounds, each task gets one evaluation per round. Async: total steps shared by all tasks |
| `--async_run` | off | Use the asynchronous loop |
| `--data_dir` | `data` | Root directory for results |
| `--device` | `cpu` | Torch device |

The defaults are a small smoke-test budget. The legacy script `stro/refine_new.py` is configured for 20 initial points and 100 evaluations per task in total, over 10 trials; the same budget in synchronous mode here is `--sample_size 20 --max_iters 80`, repeated with `--trial 0` … `--trial 9`.

There is no seed argument: Latin-hypercube samples, weight vectors and optimizer restarts are random, so repeated runs give different results.

### Output

Each run writes `data/{problem_id}/{method}/trial_{trial}/`:

- `config.json`: problem id and task names, method, trial, `sample_size`, `max_iters`, `per_task_budget`, `synchronous`, `n_tasks`, `n_dim`, `n_obj`.
- `result.pth`: a dict, load it with `torch.load(path, weights_only=True)`.

| Key | Type | Content |
|-----|------|---------|
| `X` | list of K tensors `(n_k, d)` | Evaluated designs per task, in evaluation order. The first `sample_size` rows are the initial samples |
| `Y` | list of K tensors `(n_k, m)` | Objective values for the same rows |
| `budgets` | list of K ints | Number of evaluations per task |
| `history` | list of `(round_or_step, task_id)` | One entry per evaluation after the initial samples |

### Methods

| `--method` | Forward | Inverse | Notes |
|------------|---------|---------|-------|
| `parego` | SingleTaskForwardGP | — | ParEGO, next sample by LCB minimization |
| `parego_amt` | SingleTaskForwardGP | — | ParEGO + AMT mixture, task relation from EM stacking |
| `inverse_parego` | SingleTaskForwardGP | SingleTaskInverseGP | Candidate pool from the inverse model, scored by the forward GP |
| `full_mtgp` | ForwardMTGP (Hadamard) | InverseMTGP | One MTGP over (x, task id); task correlation from the IndexKernel |
| `quasi_mtgp` | ForwardTransferTGP | InverseMTGP | Transfer GPs per target task, Bayesian-committee combination |
| `zero_mtgp` | ForwardMTGP | SingleTaskInverseGP | MTGP forward, single-task inverse |
| `inv_mtgp` | SingleTaskForwardGP | InverseMTGP | Single-task forward, Hadamard inverse |

Fixed settings in `run_minimal.py`: single-task GPs train for 200 iterations, multitask and transfer GPs for 600, inverse-pool methods score 10000 candidates.

### Problems

| `problem_id` | Tasks | Family | `n_dim` | `n_obj` | Reference front |
|--------------|-------|--------|---------|---------|-----------------|
| 0, 1, 2 | 4 | mDTLZ1 / mDTLZ2 / mDTLZ3 | 6 | 3 | analytic |
| 3, 5, 6, 7, 8, 9 | 2 | P1, P3–P7 multi-task benchmarks | 50 | 2 | analytic |
| 4 | 2 | P2 multi-task benchmark | 10 | 2 | analytic |
| 10 | 3 | HPO, XGBoost (gbtree), 3 datasets | 10 | 3 | `ground/10_hp_truth.pth` |
| 11 | 3 | HPO, XGBoost (dart), 3 datasets | 12 | 3 | `ground/11_hp_truth.pth` |
| 12 | 3 | HPO, ranger, 3 datasets | 5 | 3 | `ground/12_hp_ranger_truth.pth` |
| 13, 14, 15 | 2 | HPO, gbtree vs dart on one dataset | 10 | 3 | `ground/13_two_first_new_truth.pth`, `14_two_second_new_truth.pth`, `15_two_third_new_truth.pth` |
| 16 | 3 | RE21 four-bar truss, 3 parameter settings | 4 | 2 | `ground/16_real_one_truth.pth` |

Task names per id are in the `problems` dict in `stro/problems/real_problem.py`. The HPO problems (10–15) are surrogate benchmarks served by `yahpo_gym`; the data they need is bundled in `stro/problems/yahpo_data/`, nothing has to be downloaded.

### Runtime

Cost grows with the number of tasks and with `n_dim`, because inverse models train one GP per solution dimension. Rough CPU timings on a laptop:

| Run | Time |
|-----|------|
| problem 16, `parego`, 2 rounds | ~10 s |
| problem 16, `full_mtgp`, 2 rounds | ~25 s |
| problem 3 (50-dim), `quasi_mtgp`, 1 round | ~80 s |
| problem 0 (4 tasks), `quasi_mtgp`, 1 round | ~5 min |

## Evaluation (IGD+)

```bash
# Every method found under data/16/
python compute_igd_plus.py --problem_id 16

# One method, results stored in another directory
python compute_igd_plus.py --problem_id 16 --method parego --data_dir /path/to/results
```

For each method the script reads every `trial_*/result.pth` and prints IGD+ per task: the value itself for a single trial, mean and sample standard deviation for several trials.

- IGD+ here is the standard indicator for minimization (Ishibuchi et al., 2015): for each reference point `z`, the distance to the closest solution `a` is `||max(a - z, 0)||`, averaged over the reference front. Lower is better, and 0 means the solutions weakly dominate the whole front. It matches `pymoo.indicators.igd_plus.IGDPlus`.
- All evaluated objective vectors of a task are compared with that task's reference front (see the table above). Values are raw IGD+, with no log transform.
- From Python: `stro.utils.metrics.igd_plus(front, solutions)` and `stro.problems.get_reference_fronts(problem_id)`.

Other indicators (hypervolume, statistical tests) are not included.

## Task relation matrix

When the forward surrogate or the method exposes `get_task_relation_matrix()`:

- **ForwardMTGP:** K×K task correlation from the Hadamard GP IndexKernel.
- **ForwardTransferTGP:** K×K transfer similarity from the TransferKernel, row = target task.
- **ParEGOAMT:** K×K EM-stacking weights (synergy from task j to target i).

`MTO` copies row i into `states[i].task_relation`. In asynchronous mode `TransferAwareScheduler` reduces each row to `K_i = min(row i)` and picks the next task by softmax sampling (or argmax) over `K_i`. Methods without a task relation fall back to `AsyncScheduler`, which picks the task with the smallest budget.

## Extending

- **New method:** implement `propose_next_x(task_id, states, forward, inverse)` (`stro/methods/base.py`), then add a branch in `build_method_zoo` and the name to `METHOD_ZOO_NAMES` in `run_minimal.py`.
- **New surrogate:** implement `fit(states)`, `score(task_id, Xcand)` and `next_sample(...)` for a forward surrogate, or `fit(states)` and `predict(task_id, W)` for an inverse one (`stro/surrogates/base.py`). Methods read the scalarization weight through `forward.get_current_weight()`.
- **New problem:** a class with `n_dim`, `n_obj`, `name` and `evaluate(x)`; register it in `PROBLEM` and add a task group to `problems` in `stro/problems/real_problem.py`. For IGD+ it also needs a reference front: either `pareto_y()` returning `(front, weights)`, or a file `stro/problems/ground/{problem_id}_{current_name}_truth.pth`.

## Known limitations

- `stro/refine_new.py` is the original monolithic experiment script, kept for reference only. It imports modules that are not part of this repository (`models`, `multi_main`, `multimodel`, and a flat `utils`, `problems`, `real_problem`), so it fails at import. Use `run_minimal.py` instead.
- Results are not reproducible bit for bit (no seeding).
- Smoke-tested with the pinned requirements on CPU: all seven methods on problems 13 and 16, `parego` on problems 0, 3 and 10–16, `quasi_mtgp` on problems 0, 3 and 13–16, the asynchronous loop on problem 16. Other combinations use the same code paths but were not run.
- `__pycache__/`, `.idea/` and the sample results in `data/16/` are tracked by git. Running the code can modify them.

## Notes for AI coding assistants

- Work from the repository root; `run_minimal.py` imports `stro` and `mto` relative to it.
- Use the pinned environment in `requirements.txt`. The HPO problems are sensitive to the `ConfigSpace` and `numpy` versions.
- To try something without touching tracked files, pass `--data_dir <some temp dir>` and set `PYTHONDONTWRITEBYTECODE=1`.
- Keep budgets small while checking that something runs (`--max_iters 1` or `2`), and allow several minutes per run for 50-dimensional or 4-task problems with the multitask methods.
- Do not try to make `stro/refine_new.py` run by guessing its missing modules.
- When a GP model is used for prediction outside `fit`, switch it to eval mode first (`model.eval()`, `likelihood.eval()`); GPyTorch raises "You must train on the training inputs!" otherwise.
- After a change, run `python tests/test_igd_plus.py` and one short `run_minimal.py` run per method you touched.

## Troubleshooting

| Symptom | Cause and fix |
|---------|---------------|
| `ModuleNotFoundError: No module named 'stro'` or `'mto'` | Not in the repository root. `cd` there first |
| `ModuleNotFoundError: No module named 'models'` (or `multi_main`, `multimodel`) | You ran `stro/refine_new.py`. It is legacy and not runnable; use `run_minimal.py` |
| `NotImplementedError: Problem '...' requires yahpo_gym` | HPO problem requested without `yahpo_gym`. Run `pip install -r requirements.txt` |
| HPO problems (10–15) fail while loading | Usually a different `ConfigSpace` or `numpy` version. Install the pinned versions |
| `TypeError: cannot assign 'torch.FloatTensor' as parameter 'raw_noise'`, `RuntimeError: You must train on the training inputs!`, or `IndexError` in `stro/problems/hyper.py` | Fixed in this repository. Pull the latest `main` |
| `FileNotFoundError: No trial_*/result.pth found under ...` | No saved run for that problem/method. Run `run_minimal.py` first, or check `--data_dir` |
| pymoo "compiled modules" warning, `torch.sparse` deprecation warning | Harmless |

## Dependencies

Tested with Python 3.10. `requirements.txt` pins the tested versions:

- PyTorch, GPyTorch, linear-operator
- SciPy, NumPy 1.x
- pymoo (non-dominated sorting, needed by every method)
- yahpo-gym, ConfigSpace 0.6.x, onnxruntime, pandas (HPO problems 10–15)
- matplotlib (only for `tests/test_pareto_y_plot.py`)

## License

See repository.
