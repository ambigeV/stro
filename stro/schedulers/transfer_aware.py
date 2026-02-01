# stro/schedulers/transfer_aware.py
"""Transfer-aware async scheduler: pick task by worst inter-task correlation (K_i) — max or softmax sampling."""
from __future__ import annotations
from typing import Sequence
import torch

from stro.state.task_state import TaskState


def _sample_transfer_info(
    transfer_records: torch.Tensor,
    budget_records: torch.Tensor,
    budget_limit: int,
    threshold: float,
    if_adapt: bool,
) -> tuple[float, int]:
    """
    Softmax-style sampling over valid tasks using transfer_records.
    Valid tasks: budget_records < budget_limit.
    Returns (transfer_record, transfer_id).
    """
    task_num = len(transfer_records)
    task_ids = torch.arange(task_num, device=transfer_records.device, dtype=torch.long)
    task_valid_ids = task_ids[budget_records < budget_limit]
    if task_valid_ids.numel() == 0:
        raise StopIteration("No valid task under budget limit.")
    sigmoid_factor = 3.0
    adapt_bound = 3.0
    new_records = torch.where(
        transfer_records[task_valid_ids] < threshold,
        torch.zeros_like(transfer_records[task_valid_ids]),
        transfer_records[task_valid_ids] - threshold,
    )
    if if_adapt:
        new_records = transfer_records[task_valid_ids]
        min_records = torch.min(new_records).item()
        sigmoid_factor = 1.0 + (adapt_bound - 1.0) * (1.0 - min_records)
    new_prob = torch.exp(sigmoid_factor * new_records)
    new_prob = new_prob / (torch.sum(new_prob) + 1e-12)
    sampled_index = torch.multinomial(new_prob.unsqueeze(0), 1).item()
    transfer_id = task_valid_ids[sampled_index].item()
    transfer_record = transfer_records[transfer_id].item()
    return transfer_record, transfer_id


class TransferAwareScheduler:
    """
    Async scheduler that uses task_relation when available: K_i = min over row i.
    Strategy: 'max' = argmax K_i among valid tasks; 'softmax' = _sample_transfer_info.
    Falls back to min-budget when no task has task_relation. Does not apply for single-task forward.
    """

    def __init__(
        self,
        budget_limit: int,
        threshold: float = 0.0,
        if_adapt: bool = False,
        strategy: str = "softmax",
    ) -> None:
        self.budget_limit = budget_limit
        self.threshold = threshold
        self.if_adapt = if_adapt
        self.strategy = strategy

    def next_task(self, states: Sequence[TaskState]) -> int:
        candidates = [s for s in states if not s.is_done()]
        if not candidates:
            raise StopIteration("All tasks are done.")
        K = len(states)
        budget_records = torch.tensor(
            [s.budget for s in states], dtype=torch.long, device=states[0].X.device
        )
        valid_under_budget = [i for i in range(K) if not states[i].is_done() and states[i].budget < self.budget_limit]
        if not valid_under_budget:
            # All valid tasks at budget limit -> pick any not done (min budget)
            budgets = torch.tensor([s.budget for s in candidates], dtype=torch.long)
            pick = int(torch.argmin(budgets).item())
            return candidates[pick].task_id

        has_relation = any(getattr(s, "task_relation", None) is not None for s in states)
        if not has_relation:
            budgets = torch.tensor([s.budget for s in candidates], dtype=torch.long)
            pick = int(torch.argmin(budgets).item())
            return candidates[pick].task_id

        transfer_records = torch.zeros(K, device=states[0].X.device, dtype=torch.float32)
        for i in range(K):
            tr = getattr(states[i], "task_relation", None)
            if tr is not None and tr.numel() > 0:
                transfer_records[i] = torch.min(tr).item()
            else:
                transfer_records[i] = 0.0

        if self.strategy == "max":
            valid_tensor = torch.tensor(valid_under_budget, device=transfer_records.device)
            vals = transfer_records[valid_tensor]
            pick_idx = int(torch.argmax(vals).item())
            return int(valid_tensor[pick_idx].item())
        else:
            _, transfer_id = _sample_transfer_info(
                transfer_records,
                budget_records,
                self.budget_limit,
                self.threshold,
                self.if_adapt,
            )
            return transfer_id
