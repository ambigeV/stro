from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Sequence, Dict, Any
import torch

from stro.problems.base import Problem
from stro.state.task_state import TaskState
from stro.surrogates.base import ForwardSurrogateBase, InverseSurrogateBase
from stro.schedulers.base import SchedulerBase
from stro.methods.base import MTOMethodBase

@dataclass
class MTOConfig:
    synchronous: bool = True          # True => sync loop, False => async loop
    max_iters: int = 100              # sync: rounds; async: total steps
    per_task_budget: Optional[int] = None  # if set, stop each task at this budget

class MTO:
    """
    Multi-Task Optimizer backbone.

    Workflow (your spec):
    1) start with input data X,Y per task (torch)
    2) build forward & (optional) inverse surrogate
    3) abstract method proposes next x for a given task_id
    4) flag controls sync/async
    5) supports both loops
    6) proposer loads dataset + models + task_id, returns x_next

    Posthoc: for forward-only methods (e.g. ParEGO posthoc), the inverse model
    is not used for proposal. A posthoc loop can fit the inverse at selected
    iterations for evaluation-only (e.g. RMSE on ground-truth Pareto front).
    """

    def __init__(
        self,
        problems: Sequence[Problem],
        X_init: Sequence[torch.Tensor],
        Y_init: Sequence[torch.Tensor],
        forward: ForwardSurrogateBase,
        method: MTOMethodBase,
        inverse: Optional[InverseSurrogateBase] = None,
        scheduler: Optional[SchedulerBase] = None,
        config: Optional[MTOConfig] = None,
        device: Optional[torch.device] = None,
    ) -> None:
        assert len(problems) == len(X_init) == len(Y_init), "problems/X_init/Y_init must match task count."

        self.problems = list(problems)
        self.forward = forward
        self.inverse = inverse
        self.method = method
        self.scheduler = scheduler
        self.cfg = config or MTOConfig()
        self.device = device or torch.device("cpu")

        # Build per-task states
        self.states: List[TaskState] = []
        for tid, (X, Y) in enumerate(zip(X_init, Y_init)):
            X = X.to(self.device)
            Y = Y.to(self.device)
            st = TaskState(task_id=tid, X=X, Y=Y, max_budget=self.cfg.per_task_budget)
            self.states.append(st)

        # History of (round_or_step, task_id) for each evaluation after init
        self._history: List[tuple[int, int]] = []

        # If async and no scheduler provided, you should provide one.
        if not self.cfg.synchronous and self.scheduler is None:
            raise ValueError("Async mode requires a scheduler (e.g., AsyncMinBudgetScheduler).")

    def run(self) -> Dict[str, Any]:
        """
        Runs optimization. No logging.
        Returns a dict with final datasets (and optionally anything else you want).
        """
        if self.cfg.synchronous:
            self._run_sync()
        else:
            self._run_async()

        return {
            "X": [s.X for s in self.states],
            "Y": [s.Y for s in self.states],
            "budgets": [s.budget for s in self.states],
            "history": self._history.copy(),
        }

    def _fit_surrogates(self) -> None:
        """Fit forward and inverse (if provided) using current states."""
        self.forward.fit(self.states)
        if self.inverse is not None:
            self.inverse.fit(self.states)

    def _update_task_relations(self) -> None:
        """Populate states[i].task_relation from forward or method task-relation matrix (K×K or K)."""
        K = len(self.states)
        matrix = None
        forward_fn = getattr(self.forward, "get_task_relation_matrix", None)
        if callable(forward_fn):
            try:
                out = forward_fn()
                if out is not None and isinstance(out, torch.Tensor):
                    matrix = out.detach().to(self.device)
            except Exception:
                pass
        if matrix is None:
            method_fn = getattr(self.method, "get_task_relation_matrix", None)
            if callable(method_fn):
                try:
                    import inspect
                    sig = inspect.signature(method_fn)
                    if "forward" in sig.parameters:
                        out = method_fn(self.states, forward=self.forward)
                    else:
                        out = method_fn(self.states)
                    if out is not None and isinstance(out, torch.Tensor):
                        matrix = out.detach().to(self.device)
                except Exception:
                    pass
        for i in range(K):
            if matrix is None:
                self.states[i].task_relation = None
                continue
            if matrix.dim() == 1:
                self.states[i].task_relation = matrix.clone()
            else:
                self.states[i].task_relation = matrix[i].clone()

    def _evaluate_and_update(
        self, task_id: int, x_next: torch.Tensor, round_or_step: int
    ) -> None:
        """Query true problem and update state. Records (round_or_step, task_id) in history."""
        if x_next.ndim == 1:
            x_next = x_next.unsqueeze(0)
        x_next = x_next.to(self.device)

        y_next = self.problems[task_id].evaluate(x_next)
        y_next = y_next.to(self.device)

        self.states[task_id].add_observation(x_next, y_next)
        self._history.append((round_or_step, task_id))

    def _all_done(self) -> bool:
        return all(s.is_done() for s in self.states)

    def _run_sync(self) -> None:
        """
        Sync loop: each round, fit surrogates once, then advance every task once.
        """
        for round_idx in range(self.cfg.max_iters):
            if self._all_done():
                break

            self._fit_surrogates()
            self._update_task_relations()

            for task_id in range(len(self.states)):
                if self.states[task_id].is_done():
                    continue

                x_next = self.method.propose_next_x(
                    task_id=task_id,
                    states=self.states,
                    forward=self.forward,
                    inverse=self.inverse,
                )
                self._evaluate_and_update(task_id, x_next, round_or_step=round_idx)

    def _run_async(self) -> None:
        """
        Async loop: each step, fit surrogates (or refit on a schedule),
        pick one task via scheduler, and advance it by one evaluation.
        """
        for step_idx in range(self.cfg.max_iters):
            if self._all_done():
                break

            self._fit_surrogates()
            self._update_task_relations()

            task_id = self.scheduler.next_task(self.states)
            if self.states[task_id].is_done():
                continue

            x_next = self.method.propose_next_x(
                task_id=task_id,
                states=self.states,
                forward=self.forward,
                inverse=self.inverse,
            )
            self._evaluate_and_update(task_id, x_next, round_or_step=step_idx)