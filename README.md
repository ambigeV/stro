# STRO — Multi-Task Surrogate Optimization

A Python framework for **multi-task optimization (MTO)** using Gaussian-process surrogates. Supports ParEGO-style scalarization, Hadamard multitask GPs, transfer GPs, and transfer-aware async scheduling.

## Overview

- **Forward surrogates:** map design `x` (and optionally task id) → scalarized objective (e.g. Chebyshev).
- **Inverse surrogates:** map weight `w` and task id → solution distribution (mean, std) for generating candidates.
- **Methods:** propose next `x` per task (e.g. LCB minimization, inverse sampling, AMT mixture).
- **Loops:** synchronous (round-robin over tasks) or asynchronous (scheduler picks task each step).
- **Task relation matrix:** optional K×K matrix (e.g. task correlation, transfer similarity) used in async mode to choose which task to evaluate next.

## Structure

| Component | Description |
|-----------|-------------|
| `stro/surrogates/` | Forward (SingleTask, MTGP, TransferTGP) and inverse (SingleTask, MTGP, TransferTGP) GP surrogates |
| `stro/methods/` | Proposal logic: ParEGOPosthoc, ParEGOAMT, FullMTGP |
| `stro/schedulers/` | Sync, Async, TransferAware (uses task-relation matrix when available) |
| `stro/problems/` | Multi-objective problems (mDTLZ, RE21, etc.) and `get_problem_list(problem_id)` |
| `stro/state/` | `TaskState`: X, Y, budget, optional `task_relation` |
| `mto.py` | MTO backbone: fit surrogates, update task relations, run sync/async loop |
| `run_minimal.py` | Entry point: build problem + method from registry, run MTO, save under `data/{problem_id}/{method}/trial_{trial}/` |

## Method Zoo (`run_minimal.py`)

| Method | Forward | Inverse | Notes |
|--------|---------|---------|-------|
| `parego` | SingleTaskForwardGP | — | ParEGO posthoc, LCB next sample |
| `parego_amt` | SingleTaskForwardGP | — | ParEGO + AMT mixture, task relation from EM stacking |
| `inverse_parego` | SingleTaskForwardGP | SingleTaskInverseGP | Inverse sampling + full GP pool |
| `full_mtgp` | ForwardMTGP (Hadamard) | InverseMTGP | One MTGP over (x, task_id); task correlation from IndexKernel |
| `quasi_mtgp` | ForwardTransferTGP | InverseMTGP | Transfer GPs per target, Bayesian-committee combination |
| `zero_mtgp` | ForwardMTGP | SingleTaskInverseGP | MTGP forward, single-task inverse |
| `inv_mtgp` | SingleTaskForwardGP | InverseMTGP | Single-task forward, Hadamard inverse |

## Task Relation Matrix

When the forward or method exposes `get_task_relation_matrix()`:

- **ForwardMTGP:** K×K **task correlation** from Hadamard GP IndexKernel (Cholesky → correlation).
- **ForwardTransferTGP:** K×K **transfer similarity** from TransferKernel (target, source) per row.
- **ParEGO-AMT:** K×K **EM-stacking weights** (synergy from task j to target i).

MTO copies **row i** into `states[i].task_relation`. In **async** mode, `TransferAwareScheduler` uses **K_i = min(row i)** and picks the next task by **max** or **softmax** over K_i (prioritize tasks with higher transfer potential).

## Run

```bash
# Sync run (default), method parego, problem 16
python run_minimal.py --problem_id 16 --method parego --trial 0

# Async run with transfer-aware scheduler (when forward/method has task relation)
python run_minimal.py --problem_id 16 --method quasi_mtgp --async_run --trial 0
```

Results under `data/{problem_id}/{method_name}/trial_{trial}/`: `config.json`, `result.pth` (X, Y, budgets, history).

## Dependencies

Tested with Python 3.10. Install the pinned versions with:

```bash
pip install -r requirements.txt
```

- PyTorch, GPyTorch, linear-operator  
- SciPy (e.g. QMC for LHS), NumPy 1.x  
- pymoo (non-dominated sorting; needed by every method)  
- yahpo-gym, ConfigSpace 0.6.x, onnxruntime (HPO problems 10–15)  

## License

See repository.
