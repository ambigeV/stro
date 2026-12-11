# stro/problems/hyper.py
"""
Hyperparameter-tuning problem via yahpo_gym.
Data path is set to stro/problems/yahpo_data so benchmarks work regardless of cwd.
"""
from __future__ import annotations
import os
from typing import Tuple
import numpy as np
import torch
from yahpo_gym import local_config, BenchmarkSet
import ConfigSpace

from stro.problems.base import Problem

# Path to yahpo data (iaml_xgboost, iaml_ranger, etc.) next to this module
_YAHPO_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "yahpo_data")


class hyper(Problem):
    """Multi-objective hyperparameter optimization using yahpo_gym (e.g. iaml_xgboost, iaml_ranger)."""

    def __init__(
        self,
        task_num: int = 3,
        task_id: int = 0,
        instance: str = "iaml_xgboost",
        if_methods: bool = False,
        problem_two_inner_id: int = 0,
        if_fidelity: bool = False,
        fidelity: float | None = None,
        if_gbtree: bool = False,
    ):
        local_config.init_config()
        local_config.set_data_path(_YAHPO_DATA_DIR)
        b = BenchmarkSet(scenario=instance)
        b_list = []
        for i in range(task_num):
            b_temp = BenchmarkSet(scenario=instance)
            if if_methods:
                b_temp.set_instance(b_temp.instances[problem_two_inner_id])
            elif if_fidelity:
                b_temp.set_instance(b_temp.instances[2])
            else:
                b_temp.set_instance(b_temp.instances[i])
            b_list.append(b_temp)

        space_list = [bb.get_opt_space(drop_fidelity_params=False) for bb in b_list]
        info_list = list(b.config.hp_names)
        info_xs = b._get_config_space()

        if instance == "iaml_xgboost":
            if if_gbtree:
                info_list = [x for x in info_list[2:-2] if x != "rate_drop"]
            else:
                info_list = info_list[2:-1]
        elif instance == "iaml_ranger":
            info_list = info_list[4:-1]
        else:
            info_list = info_list[1:]

        hyper_info = {
            "info_xs": info_xs,
            "info_list": info_list,
            "b_list": b_list,
            "space_list": space_list,
        }

        if_negate = torch.tensor([False, False, False])
        if instance == "iaml_xgboost":
            tmp_str_list = ["first", "second", "third"]
            self.current_name = (
                f"two_{tmp_str_list[problem_two_inner_id]}_new" if if_methods else "hp"
            )
        elif instance == "iaml_ranger":
            self.current_name = "hp_ranger"
        else:
            self.current_name = "hp"

        self.obj_list = ["mmce", "rammodel", "ias"]
        self.n_obj = len(self.obj_list)
        self.n_dim = len(info_list) - 2 if if_methods else len(info_list)
        self.hyper_info = hyper_info
        self.task_id = task_id
        self.if_methods = if_methods
        self.if_fidelity = if_fidelity
        self.if_gbtree = if_gbtree
        self.fidelity = fidelity
        self.problem_two_inner_id = problem_two_inner_id

        if instance == "iaml_xgboost":
            self.lower_bounds = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
            self.upper_bounds = torch.tensor([[1, 1, 1], [5, 10, 15], [1, 1, 1]])
        elif instance == "iaml_ranger":
            self.lower_bounds = torch.tensor([[0, 0, 0], [0, 0, 0], [0, 0, 0]])
            self.upper_bounds = torch.tensor([[1, 1, 1], [35, 180, 180], [3.8, 1.6, 2.6]])
        else:
            self.lower_bounds = torch.zeros(1, self.n_obj)
            self.upper_bounds = torch.ones(1, self.n_obj)

        self.negate_coef = torch.where(if_negate, torch.tensor(-1.0), torch.tensor(1.0))
        self.negate_bias = torch.where(if_negate, torch.tensor(1.0), torch.tensor(0.0))
        self.name = "hyper1"  # default; overridden below when relevant
        if if_fidelity and if_gbtree:
            self.name = "fidelity_1"
        elif if_fidelity and not if_gbtree:
            self.name = "fidelity_1_dart"
        elif if_methods and problem_two_inner_id == 1:
            self.name = "method2_1"
        elif if_methods and problem_two_inner_id == 2:
            self.name = "method3_1"
        elif if_gbtree:
            self.name = "hyper1"
        else:
            self.name = "hyper1_dart"

    def _prepare_normalize(self, solution: torch.Tensor) -> torch.Tensor:
        obj_num = self.n_obj
        task_id = self.task_id
        if not isinstance(solution, torch.Tensor):
            solution = torch.from_numpy(np.asarray(solution)).float()
        if solution.dim() == 1:
            solution = solution.unsqueeze(0)
        if self.if_methods:
            tmp_id = self.problem_two_inner_id
            lb = self.lower_bounds[:, tmp_id]
            ub = self.upper_bounds[:, tmp_id]
        elif self.if_fidelity:
            tmp_id = 2
            lb = self.lower_bounds[:, tmp_id]
            ub = self.upper_bounds[:, tmp_id]
        else:
            lb = self.lower_bounds[:, task_id]
            ub = self.upper_bounds[:, task_id]
        solution[:, :obj_num] = (solution[:, :obj_num] - lb) / (ub - lb)
        solution[:, :obj_num] = self.negate_coef * solution[:, :obj_num] + self.negate_bias
        m = solution[:, :obj_num].max(dim=1).values
        solution[m > 1, :obj_num] = 1.1
        return solution

    def transform_value(self, param: np.ndarray, batch_size: int):
        """Transform [0,1]^d params to valid config values; return (trans_params, bool_params)."""
        new_param = np.asarray(param).copy()
        if new_param.ndim == 1:
            new_param = new_param[np.newaxis, :]
        info_list = self.hyper_info["info_list"]
        info_xs = self.hyper_info["info_xs"]
        bool_param = np.zeros(len(info_list), dtype=bool)
        for i, attr_item in enumerate(info_list):
            if self.if_methods and attr_item in ("rate_drop", "skip_drop"):
                continue
            hp = info_xs[attr_item]
            trans_float = isinstance(
                hp, ConfigSpace.hyperparameters.UniformFloatHyperparameter
            )
            trans_int = isinstance(
                hp, ConfigSpace.hyperparameters.UniformIntegerHyperparameter
            )
            trans_log = getattr(hp, "log", False)
            trans_lower = hp.lower
            trans_upper = hp.upper
            if trans_float:
                if trans_log:
                    new_item = np.exp(
                        np.log(trans_lower)
                        + (np.log(trans_upper) - np.log(trans_lower)) * new_param[:, i]
                    )
                else:
                    new_item = trans_lower + (trans_upper - trans_lower) * new_param[:, i]
                new_item = np.clip(new_item, trans_lower, trans_upper)
            if trans_int:
                bool_param[i] = True
                if trans_log:
                    new_item = np.round(
                        np.exp(
                            np.log(trans_lower)
                            + (np.log(trans_upper) - np.log(trans_lower))
                            * new_param[:, i]
                        )
                    )
                else:
                    new_item = np.round(
                        trans_lower + (trans_upper - trans_lower) * new_param[:, i]
                    )
                new_item = np.clip(new_item, trans_lower, trans_upper)
            new_param[:, i] = new_item
        if batch_size == 1:
            return new_param[0], bool_param
        return new_param, bool_param

    def evaluate(self, params: torch.Tensor | np.ndarray) -> torch.Tensor:
        """Evaluate config(s); params in [0,1]^d, returns normalized objectives (N, n_obj)."""
        if isinstance(params, torch.Tensor):
            params = params.cpu().numpy()
        else:
            params = np.asarray(params)
        if params.ndim == 1:
            batch_size = 1
        else:
            batch_size = params.shape[0]
        trans_params, bool_params = self.transform_value(params, batch_size)
        xs = self.hyper_info["space_list"][self.task_id].sample_configuration(
            size=batch_size
        )
        info_list = self.hyper_info["info_list"]
        info_xs = self.hyper_info["info_xs"]
        set_list = self.hyper_info["b_list"]

        def assign_one(xs_i, trans_row):
            if self.current_name == "hp":
                xs_i["booster"] = "gbtree" if self.if_gbtree else "dart"
            if self.current_name == "hp_ranger":
                xs_i["splitrule"] = "extratrees"
                xs_i["replace"] = "TRUE"
                xs_i["respect.unordered.factors"] = "order"
            if self.if_methods and self.task_id == 0:
                xs_i["booster"] = "gbtree"
            if self.if_methods and self.task_id == 1:
                xs_i["booster"] = "dart"
            xs_i["trainsize"] = self.fidelity if self.if_fidelity else 1.0
            for i, attr_item in enumerate(info_list):
                if self.if_methods and xs_i.get("booster") == "gbtree" and attr_item in (
                    "rate_drop",
                    "skip_drop",
                ):
                    continue
                if self.if_methods and xs_i.get("booster") == "dart" and attr_item in (
                    "rate_drop",
                    "skip_drop",
                ):
                    xs_i[attr_item] = 0.5
                    continue
                val = trans_row[i]
                if bool_params[i]:
                    xs_i[attr_item] = int(val)
                else:
                    fval = float(val)
                    xs_i[attr_item] = np.clip(
                        fval, info_xs[attr_item].lower, info_xs[attr_item].upper
                    )

        if batch_size == 1:
            assign_one(xs, trans_params)
            res = set_list[self.task_id].objective_function(xs)
            obj = torch.tensor(
                [[res[0][k] for k in self.obj_list]], dtype=torch.float64
            ).float()
        else:
            trans_2d = np.atleast_2d(trans_params)
            for cur_id in range(batch_size):
                assign_one(xs[cur_id], trans_2d[cur_id])
            res = set_list[self.task_id].objective_function(xs)
            obj = np.zeros((batch_size, len(self.obj_list)))
            for cur_batch in range(batch_size):
                for j, k in enumerate(self.obj_list):
                    obj[cur_batch, j] = res[cur_batch][k]
            obj = torch.from_numpy(obj).float()
        return self._prepare_normalize(obj)

    def pareto_y(
        self,
        ground_dir: str | None = None,
        problem_id: int | None = None,
        problem_name: str | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        No analytic front. If ground_dir, problem_id, problem_name are provided and
        file ground_dir/{problem_id}_{problem_name}_truth.pth exists, load and return
        (front[task_id], weight[task_id]) from it; else return empty placeholders.
        """
        if ground_dir is None or problem_id is None or problem_name is None:
            return torch.empty(0, self.n_obj), torch.empty(0, self.n_obj)
        import os
        path = os.path.join(ground_dir, f"{problem_id}_{problem_name}_truth.pth")

        print(path)

        if not os.path.isfile(path):
            return torch.empty(0, self.n_obj), torch.empty(0, self.n_obj)
        data = torch.load(path, weights_only=False)
        w = data["weight"][self.task_id]
        weight_item = w.float() if isinstance(w, torch.Tensor) else torch.tensor(w).float()
        f = data["front"][self.task_id]
        if isinstance(f, np.ndarray):
            front_item = torch.from_numpy(f[:, : self.n_obj]).float()
        else:
            front_item = f[:, : self.n_obj].float()
        return front_item, weight_item
