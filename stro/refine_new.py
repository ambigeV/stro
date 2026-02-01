import torch
import gpytorch
import numpy as np
from scipy.stats import qmc
from real_problem import get_problem
from problems import insert_pareto

from models import VanillaGP
from models import train, next_sample, device, model_lcb, \
    evaluation, multi_model_lcb, transfer_model_lcb

from multi_main import multi_hadamard, single_hadamard_parallel, \
    pair_transfer_parallel, multi_transfer_parallel

from multimodel import multi_evaluation

from utils import igd, rmse, _merge_list, _sample_transfer_info, igd_plus
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
import time
import random

from ProbabilisticModel import ProbabilisticModel, MixtureModel


problems = {0: ['mdtlz1_4_1', 'mdtlz1_4_2', 'mdtlz1_4_3', 'mdtlz1_4_4'],
            1: ['mdtlz2_4_1', 'mdtlz2_4_2', 'mdtlz2_4_3', 'mdtlz2_4_4'],
            2: ['mdtlz3_4_1', 'mdtlz3_4_2', 'mdtlz3_4_3', 'mdtlz3_4_4'],
            3: ['p1t1', 'p1t2'],
            4: ['p2t1', 'p2t2'],
            5: ['p3t1', 'p3t2'],
            6: ['p4t1', 'p4t2'],
            7: ['p5t1', 'p5t2'],
            8: ['p6t1', 'p6t2'],
            9: ['p7t1', 'p7t2'],
            10: ['hyper1', 'hyper2', 'hyper3'],
            11: ['hyper1_dart', 'hyper2_dart', 'hyper3_dart'],
            12: ['hyper_r1', 'hyper_r2', 'hyper_r3'],
            13: ['method1_1', 'method1_2'],
            14: ['method2_1', 'method2_2'],
            15: ['method3_1', 'method3_2'],
            16: ['re21_t1', 're21_t2', 're21_t3']}

# tot_method_list = ["invMTGP_cheby", "invMTGP_transfer", "parego_posthoc", "invMTGP_forward"]
# tot_method_list = ["invMTGP_transfer", "parego_posthoc", "invMTGP_forward"]
# tot_method_list = ["invMTGP_transfer_async_quasi_adapt"]
# tot_method_list = ["invMTGP_transfer",
#                    "invMTGP_transfer_async",
#                    "invMTGP_transfer_async_quasi_adapt",
#                    "invMTGP_transfer_async_noise"]
# tot_method_list = ["parego_posthoc",
#                    "invMTGP_transfer",
#                    "invMTGP_transfer_async_quasi_adapt"]
# tot_method_list = ["parego_amt_async_quasi_adapt",
#                    "parego_amt_async_quasi",
#                    "parego_amt_async",
#                    "parego_amt",
#                    "parego_posthoc"]
# tot_method_list = ["parego_amt",
#                    "parego_posthoc"]
# tot_method_list = ["invMTGP_transfer_2", "invMTGP_transfer_3"]
tot_method_list = ["parego_posthoc"]

def _pareto_weights(pareto_sol, pareto_obj, if_align=False):
    pareto_min = torch.min(pareto_obj, dim=0).values.unsqueeze(0)
    if if_align:
        pareto_delta = pareto_obj + 1e-10
    else:
        pareto_delta = pareto_obj + 1e-10 - pareto_min
    pareto_sum = torch.sum(pareto_delta, dim=1).unsqueeze(1)
    pareto_weights = pareto_delta / pareto_sum
    return pareto_weights, pareto_sol


def _compute_rmse(model_list, likelihood_list, mode, weight, front, task_id, dim_size, problem_list):
    """
    :param model_list: The list of GP model used in the final step
    :param likelihood_list: The list of likelihood used in the final step
    :param mode: The mode in ["STGP", "TGP", "MTGP"], maybe add mixed version later?
    :param weight: Mapping inputs from weight to pareto set
    :param front: Mapping pareto set from pareto set to pareto front
    :param problem_list: the predefined problem_list
    :param task_id: task id to index model_list in distinct mode
    :param dim_size: dimension size to collect all the solutions
    :return: RMSE result: it should be a single scalar value
    """
    # problem_list = []
    # if if_real:
    #     for tmp_p in range(len(ins_list)):
    #         problem_list.append(get_problem(ins_list[tmp_p]))

    if mode == "STGP":
        test_x = weight
        test_front = front

        # Predict pareto set from input test_x
        cur_prediction = torch.Tensor([])
        cur_uncertainty = torch.Tensor([])

        for dim in range(dim_size):
            model_ind = task_id * dim_size + dim
            # Set the if_grad to False cuz the
            # evaluation do not optimize anything
            cur_mean, cur_std = evaluation(model=model_list[model_ind],
                                           likelihood=likelihood_list[model_ind],
                                           test_x=test_x,
                                           if_grad=False)
            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

        candidates = cur_prediction
        ans = torch.clamp(candidates, 0, 1)
        result = problem_list[task_id].evaluate(ans.clone())

        # check result shape for debug
        print(result.shape)
        rmse_value, _ = rmse(test_front, result)

    elif mode == "TGP":
        test_x = (weight, torch.full((weight.shape[0], 1), dtype=torch.long, fill_value=0))
        test_front = front

        # Predict pareto set from input test_x
        cur_prediction = torch.Tensor([])
        cur_uncertainty = torch.Tensor([])

        for dim in range(dim_size):
            model_ind = dim
            # Set the if_grad to False cuz the
            # evaluation do not optimize anything
            cur_mean, cur_std = evaluation(model=model_list[model_ind],
                                           likelihood=likelihood_list[model_ind],
                                           test_x=test_x,
                                           if_grad=False)
            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

        candidates = cur_prediction
        ans = torch.clamp(candidates, 0, 1)
        result = problem_list[task_id].evaluate(ans.clone())

        # check result shape for debug
        print(result.shape)

        rmse_value, _ = rmse(test_front, result)

    elif mode == "MTGP":
        test_x = weight
        # print(test_x)
        test_front = front
        test_ind = torch.full((test_x.shape[0], 1), dtype=torch.long, fill_value=task_id)
        hadamard_cur_prediction = torch.Tensor([])
        hadamard_cur_uncertainty = torch.Tensor([])
        # print("model list with length {}.".format(len(model_list)))
        for dim in range(dim_size):
            # print(dim)
            multi_cur_mean, multi_cur_std = multi_evaluation(model=model_list[dim],
                                                             likelihood=likelihood_list[dim],
                                                             test_x=test_x,
                                                             test_id=test_ind)

            hadamard_cur_prediction = torch.cat((hadamard_cur_prediction, multi_cur_mean.unsqueeze(1)), dim=1)
            hadamard_cur_uncertainty = torch.cat((hadamard_cur_uncertainty, multi_cur_std.unsqueeze(1)), dim=1)

        ans = torch.clamp(hadamard_cur_prediction, 0, 1)
        result = problem_list[task_id].evaluate(ans.clone())
        print(result.shape)
        rmse_value, _ = rmse(test_front, result)

    else:
        assert 1 == 2

    return rmse_value


def configure_method(method_name=None):
    params = dict()

    params["if_multi"] = False
    params["if_single"] = False
    params["if_forward_transfer"] = False
    params["if_forward_multi"] = False
    params["if_align"] = False
    params["if_noise"] = False
    params["if_inverse"] = False
    params["if_posthoc"] = False
    params["if_pair"] = False
    params["if_fixed"] = False
    params["if_single"] = False
    params["if_async"] = False
    params["if_quasi"] = False
    params["if_judge"] = False
    params["if_adapt"] = False
    params["if_max"] = False
    params["if_avg"] = False
    params["if_amt"] = False
    params["method_name"] = method_name

    if method_name == "invMTGP_cheby":
        params["if_multi"] = True

    elif method_name == "invMTGP_transfer" or \
            method_name == "invMTGP_transfer_2":
        params["if_multi"] = True
        params["if_forward_transfer"] = True

    elif method_name == "invMTGP_transfer_3":
        params["if_multi"] = True
        params["if_forward_multi"] = True

    elif method_name == "invMTGP_transfer_async":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True

    elif method_name == "invMTGP_transfer_async_noise":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_noise"] = True

    elif method_name == "invMTGP_transfer_async_noise_quasi":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_noise"] = True
        params["if_quasi"] = True

    elif method_name == "invMTGP_transfer_async_noise_quasi_adapt":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_noise"] = True
        params["if_quasi"] = True
        params["if_adapt"] = True

    elif method_name == "invMTGP_transfer_async_judge":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_judge"] = True

    elif method_name == "invMTGP_transfer_async_quasi":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_quasi"] = True

    elif method_name == "invMTGP_transfer_async_quasi_adapt":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_quasi"] = True
        params["if_adapt"] = True

    elif method_name == "invMTGP_transfer_async_quasi_adapt_max":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_quasi"] = True
        params["if_adapt"] = True
        params["if_max"] = True

    elif method_name == "invMTGP_transfer_async_quasi_adapt_avg":
        params["if_multi"] = True
        params["if_forward_transfer"] = True
        params["if_async"] = True
        params["if_quasi"] = True
        params["if_adapt"] = True
        params["if_avg"] = True

    elif method_name == "invMTGP_forward":
        params["if_multi"] = True
        params["if_forward_multi"] = True

    elif method_name == "parego_posthoc":
        params["if_posthoc"] = True

    elif method_name == "parego_amt":
        params["if_posthoc"] = True
        params["if_amt"] = True

    elif method_name == "parego_amt_async":
        params["if_posthoc"] = True
        params["if_amt"] = True
        params["if_async"] = True

    elif method_name == "parego_amt_async_quasi":
        params["if_posthoc"] = True
        params["if_amt"] = True
        params["if_async"] = True
        params["if_quasi"] = True

    elif method_name == "parego_amt_async_quasi_adapt":
        params["if_posthoc"] = True
        params["if_amt"] = True
        params["if_async"] = True
        params["if_quasi"] = True
        params["if_adapt"] = True

    else:
        assert 1 == 2

    return params


def configure_problem(problem_id=-1):
    params = dict()

    params["problem_id"] = problem_id
    params["sample_size"] = 20
    # params["sample_size"] = 50
    params["iter_size"] = 100
    # params["iter_size"] = 200
    params["train_iter"] = 200
    params["test_iter"] = 30
    params["if_hyper"] = False
    params["if_dtlz"] = False
    params["if_bench"] = False

    if problem_id in range(0, 3):
        params["if_dtlz"] = True
    elif problem_id in range(3, 10):
        params["if_bench"] = True
    elif problem_id in range(10, 17):
        params["if_hyper"] = True
    else:
        assert problem_id in range(0, 17)

    return params


def run_method(problem_params=None, method_params=None, problem_list=None):
    # problem parameters
    problem_id = problem_params["problem_id"]
    problem_name = problem_list[0].current_name
    if_hyper = problem_params["if_hyper"]
    if_bench = problem_params["if_bench"]
    if_dtlz = problem_params["if_dtlz"]
    sample_size = problem_params["sample_size"]
    iter_size = problem_params["iter_size"]
    train_iter = problem_params["train_iter"]
    test_iter = problem_params["test_iter"]

    # method parameters
    if_multi = method_params["if_multi"]
    if_single = method_params["if_single"]
    if_posthoc = method_params["if_posthoc"]
    if_forward_transfer = method_params["if_forward_transfer"]
    if_forward_multi = method_params["if_forward_multi"]
    if_align = method_params["if_align"]
    if_noise = method_params["if_noise"]
    if_inverse = method_params["if_inverse"]
    if_posthoc = method_params["if_posthoc"]
    if_pair = method_params["if_pair"]
    if_fixed = method_params["if_fixed"]
    if_single = method_params["if_single"]
    if_async = method_params["if_async"]
    if_quasi = method_params["if_quasi"]
    if_judge = method_params["if_judge"]
    if_adapt = method_params["if_adapt"]
    if_max = method_params["if_max"]
    if_avg = method_params["if_avg"]
    if_amt = method_params["if_amt"]

    rmse_list = list(np.arange(iter_size / 4, iter_size + 1, iter_size / 4) - 1)
    task_num = len(problem_list)
    problem_size = len(problem_list)
    obj_num = problem_list[0].n_obj
    sol_size = problem_list[0].n_dim
    if if_bench:
        sol_size = 10

    # prepare the list or tensors
    hv_records = torch.zeros(problem_size, iter_size)
    # not applicable for now unless we consider hypervolume info
    pareto_tensors = [torch.zeros(1, obj_num + sol_size + 1) for i in range(problem_size)]
    # store all the non-dominated solutions
    pareto_records = [torch.zeros(iter_size, 1) for i in range(problem_size)]
    # store the number of non-dominated solutions each iteration
    bayesian_tensors = [torch.zeros(iter_size, obj_num + sol_size + 1) for i in range(problem_size)]
    # store the solution generated in each generation
    igd_records = [torch.zeros(iter_size, 1) for i in range(problem_size)]
    # igd results
    pareto_tensors_inner = [[] for i in range(problem_size)]
    # store all the pareto sets in each iteration

    # The list for recording results
    rmse_records = []
    front_list = []
    weight_list = []
    inv_model_list = []
    inv_likelihood_list = []
    inv_transfer_model_dict = dict()
    inv_transfer_likelihood_dict = dict()
    rmse_records_async = [[] for task_id in range(problem_size)]

    # model_list serves as probability model list updated per iteration
    amt_model_list = []
    distribution_solution_list = []

    # prepare the hyper_result for hyperparameter optimization
    hyper_result = None
    if if_hyper:
        tmp_path = "./ground/{}_{}_truth.pth".format(problem_id, problem_name)
        hyper_result = torch.load(tmp_path)

    # prepare the ground truth
    for task_id in range(problem_size):
        if if_dtlz:
            weight_item, front_item = problem_list[task_id].ref_and_obj()
            front_list.append(front_item)
            weight_list.append(weight_item)
        if if_bench:
            front_item, weight_item = problem_list[task_id].pareto_y()
            front_list.append(front_item)
            weight_list.append(weight_item)
        if if_hyper:
            weight_item = hyper_result["weight"][task_id].float()
            front_item = torch.from_numpy(hyper_result["front"][task_id][:, :obj_num]).float()
            front_list.append(front_item)
            weight_list.append(weight_item)

    # Initialization
    sampler = qmc.LatinHypercube(sol_size)
    weight_vectors = [torch.tensor(np.random.dirichlet(np.ones(obj_num), size=iter_size * problem_size - sample_size),
                                   dtype=torch.float32) for i in range(problem_size)]
    cheby_weight = 0.05
    my_threshold = 0.2
    # my_threshold = 0.05
    budget_records = torch.ones(problem_size) * sample_size
    budget_index = torch.arange(3)
    for task_id in range(problem_size):
        samples = torch.tensor(sampler.random(sample_size), dtype=torch.float32)

        for cur_iter in range(sample_size):

            params = samples[cur_iter, :].unsqueeze(0)
            result = problem_list[task_id].evaluate(params.clone())
            result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                     torch.tensor(cur_iter).view(1, -1)), dim=1)
            bayesian_tensors[task_id][cur_iter] = result_item

            if cur_iter == 0:
                pareto_tensors[task_id] = result_item
            else:
                # if pareto?
                pareto_tensors[task_id], if_change = \
                    insert_pareto(pareto_tensors[task_id], result_item, obj_num)

        # record pareto_set size after initialization
        pareto_records[task_id][:sample_size, :] = pareto_tensors[task_id].shape[0]

        # post-processing for adaptive model transfer
        if if_amt:
            distribution_tensors = pareto_tensors[task_id]

            if distribution_tensors.shape[0] >= sample_size // 4:
                pass
            else:
                front_id = 1
                nds = NonDominatedSorting()
                idx_nds = nds.do(bayesian_tensors[task_id][:sample_size, :obj_num].numpy())
                while distribution_tensors.shape[0] < sample_size // 4:
                    new_front_tensors = bayesian_tensors[task_id][idx_nds[front_id], :]
                    distribution_tensors = torch.cat([distribution_tensors, new_front_tensors])
                    front_id += 1

            prob_model = ProbabilisticModel('mvarnorm')
            distribution_solution_list.append(distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy())
            prob_model.buildModel(solutions=distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy())
            amt_model_list.append(prob_model)

    # Subsequent evaluations
    if if_async:
        for cur_iter in range(sample_size, problem_size * (iter_size - sample_size) + sample_size):
            print(budget_records)
            # multi-task list
            w_list = []
            x_list = []
            forward_gp_list = []
            forward_likelihood_list = []
            # The following two list serve as forward model that can enable
            # information transfer that can be triggered in some stages
            multi_forward_gp_list = []
            multi_forward_likelihood_list = []
            multi_x_list = []
            multi_y_list = []
            pair_models = dict()
            pair_likelihoods = dict()
            final_task_id = None

            print("Running in epoch {}.".format(cur_iter))

            # prepare the training data and the forward models
            for task_id in range(problem_size):
                temp_cur_iter = int(budget_records[task_id].item())
                weight_vector = weight_vectors[0][cur_iter-sample_size]
                train_x = bayesian_tensors[task_id][:temp_cur_iter, obj_num:(obj_num + sol_size)].to(device)
                temp_y = bayesian_tensors[task_id][:temp_cur_iter, :obj_num]
                train_y = torch.max(temp_y * weight_vector, dim=1).values + \
                          cheby_weight * torch.sum(temp_y * weight_vector, dim=1)

                max_factor = 1
                min_factor = 1
                if if_align:
                    max_factor = 1.1
                    min_factor = 0.0

                temp_max_y = torch.max(temp_y, dim=0).values.unsqueeze(0) * max_factor
                temp_min_y = torch.min(temp_y, dim=0).values.unsqueeze(0) * min_factor

                # if if_multi or (if_posthoc and cur_iter in rmse_list):
                if if_multi or if_posthoc:
                    if pareto_tensors[task_id][:, :obj_num].shape[0] > 1:
                        # Normalization 1:
                        # Use the whole population to normalize pareto tensors
                        norm_pareto_y = (pareto_tensors[task_id][:, :obj_num] - temp_min_y) / \
                                        (temp_max_y + 1e-10 - temp_min_y)

                        # Normalization 2:
                        # Scale each dimension in pareto tensors to obtain weights
                        # pareto_w and pareto_x serve as inverse learning
                        # TODO:
                        # Should I just save the normalized predictions here?
                        pareto_w, pareto_x = _pareto_weights(pareto_tensors[task_id][:, obj_num:(obj_num + sol_size)],
                                                             norm_pareto_y, if_align)
                        w_list.append(pareto_w)
                        x_list.append(pareto_x)
                    else:
                        nds = NonDominatedSorting()
                        idx_nds = nds.do(bayesian_tensors[task_id][:temp_cur_iter, :obj_num].numpy())
                        new_front_tensors = bayesian_tensors[task_id][idx_nds[1], :]
                        print("new front tensors is class: {}".format(new_front_tensors.__class__))
                        print("shape: {}".format(new_front_tensors.shape))
                        new_front = torch.cat([pareto_tensors[task_id][:, :], new_front_tensors])

                        norm_pareto_y = (new_front[:, :obj_num] - temp_min_y) / \
                                        (temp_max_y + 1e-10 - temp_min_y)

                        pareto_w, pareto_x = _pareto_weights(new_front[:, obj_num:(obj_num + sol_size)],
                                                             norm_pareto_y, if_align)
                        w_list.append(pareto_w)
                        x_list.append(pareto_x)

                # Normalization 3:
                # Normalize for better forward model construction
                norm_y = (train_y - torch.mean(train_y))/torch.std(train_y)
                norm_y = norm_y.to(device)
                train_y = train_y.to(device)
                # fetch likelihood and model
                likelihood = gpytorch.likelihoods.GaussianLikelihood()
                likelihood = likelihood.to(device)
                y_best = torch.min(train_y, dim=0).values.unsqueeze(0)

                if if_forward_multi:
                    multi_x_list.append(train_x)
                    multi_y_list.append(norm_y)
                    if task_id == problem_size - 1:
                        multi_model_list, multi_likelihood_list, _ = multi_hadamard(multi_x_list,
                                                                                    multi_y_list,
                                                                                    if_fixed=if_fixed,
                                                                                    if_noise=if_noise)
                        multi_forward_gp_list = multi_model_list
                        multi_forward_likelihood_list = multi_likelihood_list
                elif if_forward_transfer:
                    multi_x_list.append(train_x)
                    multi_y_list.append(norm_y)
                    if task_id == problem_size - 1:
                        model_list, likelihood_list = single_hadamard_parallel(multi_x_list,
                                                                               multi_y_list,
                                                                               if_pair=True)

                        for inner_task_id in range(problem_size):
                            inner_model_list, inner_likelihood_list = multi_transfer_parallel(model_list,
                                                                                              inner_task_id,
                                                                                              problem_size)
                            pair_models[inner_task_id] = inner_model_list
                            pair_likelihoods[inner_task_id] = inner_likelihood_list
                else:
                    pass
                # model = VanillaGP(train_x, train_y, likelihood).to(device)
                model = VanillaGP(train_x, norm_y, likelihood).to(device)
                # Check train function to indicate whether the model is sufficiently trained?
                # forward train GP for one scalar direction
                train(model, likelihood, train_x, norm_y, train_iter, if_debug=False)
                forward_gp_list.append(model)
                forward_likelihood_list.append(likelihood)

            # ParEGO evaluation
            for task_id in range(problem_size):
                if not if_forward_multi and not if_forward_transfer:
                    model = forward_gp_list[task_id]
                    likelihood = forward_likelihood_list[task_id]

            # Specify the candidate list
            parego_candidate_list = [[] for task_id in range(problem_size)]
            parego_lcb_list = [[] for task_id in range(problem_size)]
            parego_transfer_coef, parego_transfer_id = -1, -1
            parego_transfer_records = torch.zeros(problem_size)

            # Async + ParEGO + AMT
            if if_multi:
                pass

            # Herein, we sample the next solution by some criteria and do evaluation for ParEGO
            else:
                # First specify the task ID
                for task_id in range(problem_size):
                    if budget_records[task_id] >= iter_size:
                        continue
                    model = forward_gp_list[task_id]
                    likelihood = forward_likelihood_list[task_id]
                    ans = next_sample([model], [likelihood], sol_size,
                                      torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                                      if_debug=False)
                    params = ans.unsqueeze(0)

                    if if_amt:
                        mixModel = MixtureModel(amt_model_list, task_id=task_id + 1)
                        mixModel.createTable(distribution_solution_list[task_id], True, 'mvarnorm')
                        mixModel.EMstacking()
                        mixModel.mutate()
                        offspring = torch.from_numpy(mixModel.sample(500)).float()
                        candidates = torch.concat([params, offspring])
                        candidates = torch.clamp(candidates, 0, 1)
                        candidates_lcb = model_lcb(model, likelihood, candidates)

                        alphas = torch.from_numpy(mixModel.alpha).float()
                        print(f"alpha is {alphas}")
                        alphas[task_id] += 100
                        parego_transfer = torch.min(alphas).item()

                        # Find the largest pareto_transfer in an absolute way or quasi way
                        if if_quasi:
                            parego_transfer_records[task_id] = parego_transfer

                        if parego_transfer > parego_transfer_coef:
                            parego_transfer_coef = parego_transfer
                            parego_transfer_id = task_id

                        # candidate_min = torch.argmin(candidates_lcb).item()
                        # ans = candidates[candidate_min]
                        # params = ans.unsqueeze(0)

                        parego_lcb_list[task_id].append(candidates_lcb)
                        parego_candidate_list[task_id].append(candidates)
                if if_amt:
                    if if_quasi:
                        # instead of doing the transfer with the highest transfer coefficient
                        # we do it in a probabilistic way
                        parego_transfer_coef, parego_transfer_id = _sample_transfer_info(parego_transfer_records,
                                                                                         budget_records,
                                                                                         iter_size,
                                                                                         my_threshold,
                                                                                         if_adapt)

                # Second obtain the task ID
                task_id = parego_transfer_id
                candidates_lcb = parego_lcb_list[task_id][0]
                candidates = parego_candidate_list[task_id][0]

                assert isinstance(candidates_lcb, torch.Tensor)
                candidate_min = torch.argmin(candidates_lcb).item()
                ans = candidates[candidate_min]
                # ans = next_sample([model], [likelihood], sol_size,
                #                   torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                #                   if_debug=False)
                params = ans.unsqueeze(0)
                result = problem_list[task_id].evaluate(params.clone())
                temp_cur_iter = int(budget_records[task_id].item())
                result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                         torch.tensor(cur_iter).view(1, -1)), dim=1)
                bayesian_tensors[task_id][temp_cur_iter] = result_item

                if_change = True
                if cur_iter == 0:
                    pareto_tensors[task_id] = result_item
                else:
                    # if pareto?
                    pareto_tensors[task_id], if_change = \
                        insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                # record pareto_set size after evaluation
                pareto_records[task_id][temp_cur_iter, :] = pareto_tensors[task_id].shape[0]
                pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(temp_cur_iter + 1)])
                final_task_id = task_id

                # post-processing for asynchronous parego-amt
                if if_amt:
                    distribution_tensors = pareto_tensors[task_id]

                    if distribution_tensors.shape[0] >= sample_size // 4:
                        pass
                    else:
                        front_id = 1
                        nds = NonDominatedSorting()
                        idx_nds = nds.do(bayesian_tensors[task_id][:(temp_cur_iter + 1), :obj_num].numpy())
                        while distribution_tensors.shape[0] < sample_size // 4:
                            new_front_tensors = bayesian_tensors[task_id][idx_nds[front_id], :]
                            distribution_tensors = torch.cat([distribution_tensors, new_front_tensors])
                            front_id += 1

                    prob_model = ProbabilisticModel('mvarnorm')
                    distribution_solution_list[task_id] = \
                        distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy()
                    prob_model.buildModel(solutions=distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy())
                    amt_model_list[task_id] = prob_model
                    # print("Task_id: {} with Solutions: {}".format(task_id, distribution_tensors))

                if temp_cur_iter in rmse_list:
                    model_list, likelihood_list, task_mask = multi_hadamard(w_list, x_list,
                                                                            if_fixed=if_fixed, if_noise=if_noise)
                    inv_model_list = model_list
                    inv_likelihood_list = likelihood_list

            # invMTGP without forward model or with forward multitask/transfer model
            if if_multi and not if_single:
                # For multi-task invMTGP, we obtain the model/likelihood list
                # and the task mask to conduct the inference
                model_list, likelihood_list, task_mask = multi_hadamard(w_list, x_list,
                                                                        if_fixed=if_fixed, if_noise=if_noise)
                total_tasks = torch.arange(problem_size, dtype=torch.long)
                effective_size = int(torch.sum(task_mask).item())
                # This cur_weight param should be the same for every problem
                cur_weight = weight_vectors[0][cur_iter-sample_size]
                cur_weight = 1/(cur_weight + 1e-6)
                cur_weight = cur_weight/torch.sum(cur_weight)
                inver_sample_size = 500

                assert effective_size == problem_size
                inv_model_list = model_list
                inv_likelihood_list = likelihood_list

                if effective_size > 1:
                    # prepare the test input
                    test_x = cur_weight[None, :].repeat(effective_size, 1)
                    test_ind = torch.arange(effective_size, dtype=torch.long)
                    test_i = total_tasks[task_mask > 0]
                    hadamard_cur_prediction = torch.Tensor([])
                    hadamard_cur_uncertainty = torch.Tensor([])
                    # print("model list with length {}.".format(len(model_list)))
                    for dim in range(sol_size):
                        multi_cur_mean, multi_cur_std = multi_evaluation(model=model_list[dim],
                                                                         likelihood=likelihood_list[dim],
                                                                         test_x=test_x,
                                                                         test_id=test_ind)

                        hadamard_cur_prediction = torch.cat((hadamard_cur_prediction,
                                                             multi_cur_mean.unsqueeze(1)),
                                                            dim=1)
                        hadamard_cur_uncertainty = torch.cat((hadamard_cur_uncertainty,
                                                              multi_cur_std.unsqueeze(1)),
                                                             dim=1)

                    # Specify the candidate list
                    candidate_list = [[] for task_id in range(problem_size)]
                    lcb_list = [[] for task_id in range(problem_size)]
                    transfer_coef, transfer_id = -1, -1
                    transfer_records = torch.zeros(problem_size)

                    # specify the task_id
                    for hada_id, task_id in enumerate(test_i):
                        # Save time by removing evaluation for those excceding the budgets
                        if budget_records[task_id] >= iter_size:
                            continue

                        candidates = hadamard_cur_prediction[hada_id, :] + \
                                     torch.randn(inver_sample_size, sol_size) * hadamard_cur_uncertainty[hada_id, :]
                        candidates = torch.clamp(candidates, 0, 1).float()

                        if not if_forward_multi and not if_forward_transfer:
                            candidates_lcb = model_lcb(forward_gp_list[task_id],
                                                       forward_likelihood_list[task_id],
                                                       candidates)
                        elif if_forward_multi:
                            # Do Something!!!
                            # Derive the candidate solution via lcb of forward multitask GP
                            # using the k-task's information
                            candidate_indices = torch.full((candidates.shape[0], 1),
                                                           dtype=torch.long,
                                                           fill_value=task_id)
                            candidates_lcb = multi_model_lcb(multi_forward_gp_list[0],
                                                             multi_forward_likelihood_list[0],
                                                             candidates,
                                                             candidate_indices)
                        else:
                            assert if_forward_transfer
                            # Do Something!!!
                            # Derive the candidate solution via lcb of forward transfer GP
                            # using the k-task's information
                            candidate_indices = torch.full((candidates.shape[0], 1),
                                                           dtype=torch.long,
                                                           fill_value=0)
                            # Input: the model_list from task_id-th task
                            # Internal-Input: the mean and the std from input
                            # Output: the candidate lcb results
                            candidates_lcb, transfer = \
                                transfer_model_lcb(pair_models[task_id.item()],
                                                   pair_likelihoods[task_id.item()],
                                                   (candidates, candidate_indices),
                                                   (forward_gp_list[task_id.item()],
                                                    forward_likelihood_list[task_id.item()]),
                                                   if_max, if_avg)
                            # print("candidates_lcb shape: {}".format(candidates_lcb.shape))
                            lcb_list[task_id].append(candidates_lcb)
                            candidate_list[task_id].append(candidates)
                            print("transfer_id {} with coefficient {}".format(task_id, transfer))
                            if if_quasi:
                                transfer_records[task_id] = transfer

                            if transfer > transfer_coef:
                                transfer_coef = transfer
                                transfer_id = task_id
                    if if_quasi:
                        # instead of doing the transfer with the highest transfer coefficient
                        # we do it in a probabilistic way
                        transfer_coef, transfer_id = _sample_transfer_info(transfer_records,
                                                                           budget_records,
                                                                           iter_size,
                                                                           my_threshold,
                                                                           if_adapt)

                    # use your task_id to generate new point
                    task_id = transfer_id
                    # print("lcb_list shape is {}".format(len(lcb_list)))
                    # print("lcb_list is task_id: {} in shape of {}".format(task_id + 1, len(lcb_list[task_id])))
                    candidates_lcb = lcb_list[task_id][0]
                    candidates = candidate_list[task_id][0]

                    assert isinstance(candidates_lcb, torch.Tensor)
                    candidate_min = torch.argmin(candidates_lcb).item()
                    ans = candidates[candidate_min]

                    if if_judge and transfer_coef < my_threshold:
                        # simply do the single-task evolution
                        model = forward_gp_list[task_id]
                        likelihood = forward_likelihood_list[task_id]
                        ans = next_sample([model], [likelihood], sol_size,
                                          torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                                          if_debug=False)

                    params = ans.unsqueeze(0)
                    result = problem_list[task_id].evaluate(params.clone())
                    temp_cur_iter = int(budget_records[task_id].item())
                    result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                             torch.tensor(temp_cur_iter).view(1, -1)), dim=1)
                    bayesian_tensors[task_id][temp_cur_iter] = result_item

                    if cur_iter == 0:
                        pareto_tensors[task_id] = result_item
                    else:
                        # if pareto?
                        pareto_tensors[task_id], if_change = \
                            insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                    print("if change?: {}".format(int(if_change)))

                    # record pareto_set size after initialization
                    pareto_records[task_id][temp_cur_iter, :] = pareto_tensors[task_id].shape[0]
                    pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(temp_cur_iter + 1)])
                    final_task_id = task_id

                # Serve as error handling for those with only 1 non-dominated solution
                for task_id in range(problem_size):
                    if task_mask[task_id] > 0:
                        pass

                    else:
                        # Serve as error handling for those with only 1 non-dominated solution
                        temp_model = forward_gp_list[task_id]
                        temp_likelihood = forward_likelihood_list[task_id]
                        ans = next_sample([temp_model], [temp_likelihood], sol_size,
                                          torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                                          if_debug=False)
                        params = ans.unsqueeze(0)
                        result = problem_list[task_id].evaluate(params.clone())
                        result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                                 torch.tensor(cur_iter).view(1, -1)), dim=1)
                        bayesian_tensors[task_id][cur_iter] = result_item

                        if_change = True
                        if cur_iter == 0:
                            pareto_tensors[task_id] = result_item
                        else:
                            # if pareto?
                            pareto_tensors[task_id], if_change = \
                                insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                        # record pareto_set size after initialization
                        pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                        pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

            task_pair_flag = torch.zeros(problem_size)
            if if_multi and if_single:
                # print("Before train we have got the variable like {}\n and {}\n".format(model_list, likelihood_list))
                time_s_train = time.time()
                # model_list, likelihood_list = single_hadamard(w_list, x_list)
                # each list consists of N items (N = task_num x dim_num)
                # in the list we query the item by model_list[task_id * dim_num + dim_id]
                model_list, likelihood_list = single_hadamard_parallel(w_list, x_list, if_pair)
                # print("After independent GP models.")
                # if the param if_pair is True we should randomly generate a task pair
                # train and fetch the transferGP models into pair_models/pair_likelihoods dict()
                if if_pair:
                    task_pair = random.sample(range(0, problem_size), 2)
                    task_pair_flag[task_pair[0]] = 1
                    task_pair_flag[task_pair[1]] = 1
                    # We retrain the transferGP herein for possible transfer learning within proper task pairs
                    # using the original model_list and likelihood list we construct the transferGP model
                    for pair_id in range(len(task_pair)):
                        # Devise a method to include model_list, likelihood_list, source_id, target_id
                        # to return a list of models
                        target_id = task_pair[pair_id]
                        source_id = task_pair[(pair_id + 1) % 2]
                        # print("source {} to target {}.".format(source_id, target_id))
                        tmp_model_list, tmp_likelihood_list = pair_transfer_parallel(model_list=model_list,
                                                                                     source_id=source_id,
                                                                                     target_id=target_id,
                                                                                     problem_size=problem_size,
                                                                                     sol_size=sol_size)
                        pair_models[target_id] = tmp_model_list
                        pair_likelihoods[target_id] = tmp_likelihood_list

                time_t_train = time.time()
                print("Training time: {}.".format(time_t_train - time_s_train))
                # for task_id in range(problem_range):
                #     print("Task {} with sample size {}.".format(task_id + 1, w_list[task_id].shape[0]))

                cur_weight = weight_vectors[0][cur_iter - sample_size]
                cur_weight = 1 / (cur_weight + 1e-6)
                cur_weight = cur_weight / torch.sum(cur_weight)
                inver_sample_size = 10000

                if cur_iter in rmse_list:
                    inv_model_list = model_list
                    inv_likelihood_list = likelihood_list
                    if if_pair:
                        inv_transfer_model_dict = pair_models
                        inv_transfer_likelihood_dict = pair_likelihoods

                test_x = cur_weight[None, :]

                for task_id in range(problem_size):

                    cur_prediction = torch.Tensor([])
                    cur_uncertainty = torch.Tensor([])

                    # time_eval_s = time.time()
                    for dim in range(sol_size):
                        model_ind = task_id * sol_size + dim
                        if if_pair and task_pair_flag[task_id] == 1:
                            # The evaluation herein is to use the model_list stored
                            # in the pair_models and pair_likelihoods
                            cur_mean, cur_std = evaluation(model=pair_models[task_id][dim],
                                                           likelihood=pair_likelihoods[task_id][dim],
                                                           test_x=(test_x,
                                                                   torch.full((1, 1), dtype=torch.long, fill_value=0)),
                                                           if_grad=False)
                            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
                            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

                        else:
                            # Set up the if_grad to False
                            # cuz the evaluation cannot optimize anything
                            cur_mean, cur_std = evaluation(model=model_list[model_ind],
                                                           likelihood=likelihood_list[model_ind],
                                                           test_x=test_x,
                                                           if_grad=False)
                            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
                            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

                    candidates = cur_prediction + torch.randn(inver_sample_size, sol_size) * cur_uncertainty
                    candidates = torch.clamp(candidates, 0, 1).float()
                    candidates_lcb = model_lcb(forward_gp_list[task_id], forward_likelihood_list[task_id], candidates)
                    candidate_min = torch.argmin(candidates_lcb).item()
                    ans = candidates[candidate_min]
                    # time_eval_t = time.time()
                    # print("Evaluation time: {}.".format(time_eval_t - time_eval_s))

                    params = ans.unsqueeze(0)
                    result = problem_list[task_id].evaluate(params.clone())
                    result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                             torch.tensor(cur_iter).view(1, -1)), dim=1)
                    bayesian_tensors[task_id][cur_iter] = result_item

                    if cur_iter == 0:
                        pareto_tensors[task_id] = result_item
                    else:
                        # if pareto?
                        pareto_tensors[task_id], if_change = \
                            insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                    # record pareto_set size after initialization
                    pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                    pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

            temp_cur_iter = int(budget_records[final_task_id].item())
            task_id = final_task_id
            # Compute IGD
            # igd_records[task_id][cur_iter] = igd(front_list[task_id], pareto_tensors[task_id][:, :obj_num])
            igd_records[task_id][temp_cur_iter] = igd_plus(front_list[task_id],
                                                           bayesian_tensors[task_id][:(temp_cur_iter + 1), :obj_num])
            # Compute RMSE
            if temp_cur_iter in rmse_list and (if_multi or if_posthoc):
                # Do not compute for parEGO methods and only
                # compute RMSE metric for the final iteration
                if if_single and not if_pair:
                    # For Independent GP mode
                    rmse_records_async[task_id].append(_compute_rmse(model_list=inv_model_list,
                                                                     likelihood_list=inv_likelihood_list,
                                                                     mode="STGP", weight=weight_list[task_id],
                                                                     front=front_list[task_id],
                                                                     task_id=task_id,
                                                                     dim_size=sol_size,
                                                                     problem_list=problem_list))
                elif if_single and if_pair:
                    # For Independent GP mode
                    if task_pair_flag[task_id] == 1:
                        rmse_records_async[task_id].\
                            append(_compute_rmse(model_list=inv_transfer_model_dict[task_id],
                                                 likelihood_list=inv_transfer_likelihood_dict[task_id],
                                                 mode="TGP", weight=weight_list[task_id],
                                                 front=front_list[task_id],
                                                 task_id=task_id,
                                                 dim_size=sol_size,
                                                 problem_list=problem_list))
                    else:
                        rmse_records_async[task_id].\
                            append(_compute_rmse(model_list=inv_model_list,
                                                 likelihood_list=inv_likelihood_list,
                                                 mode="STGP", weight=weight_list[task_id],
                                                 front=front_list[task_id],
                                                 task_id=task_id,
                                                 dim_size=sol_size,
                                                 problem_list=problem_list))
                else:
                    # For multi-task GP mode
                    rmse_records_async[task_id].\
                        append(_compute_rmse(model_list=inv_model_list,
                                             likelihood_list=inv_likelihood_list,
                                             mode="MTGP", weight=weight_list[task_id],
                                             front=front_list[task_id],
                                             task_id=task_id,
                                             dim_size=sol_size,
                                             problem_list=problem_list))
            budget_records[final_task_id] += 1
            if cur_iter == problem_size * iter_size - 1:
                rmse_records = _merge_list(rmse_records_async)
    else:
        # In each iteration we select a target problem to sample and evaluate the true function
        # Meanwhile, we ascertain that the budget cannot excced the real budget iter-size
        for cur_iter in range(sample_size, iter_size):
            # multi-task list
            w_list = []
            x_list = []
            forward_gp_list = []
            forward_likelihood_list = []
            # The following two list serve as forward model that can enable
            # information transfer that can be triggered in some stages
            multi_forward_gp_list = []
            multi_forward_likelihood_list = []
            multi_x_list = []
            multi_y_list = []
            pair_models = dict()
            pair_likelihoods = dict()

            print("Running in epoch {}.".format(cur_iter))

            # prepare the training data and the forward models
            for task_id in range(problem_size):

                weight_vector = weight_vectors[0][cur_iter - sample_size]
                train_x = bayesian_tensors[task_id][:cur_iter, obj_num:(obj_num + sol_size)].to(device)
                temp_y = bayesian_tensors[task_id][:cur_iter, :obj_num]
                train_y = torch.max(temp_y * weight_vector, dim=1).values + \
                          cheby_weight * torch.sum(temp_y * weight_vector, dim=1)
                print("train_y in shape of {}".format(train_y.shape))

                max_factor = 1
                min_factor = 1
                if if_align:
                    max_factor = 1.1
                    min_factor = 0.0

                temp_max_y = torch.max(temp_y, dim=0).values.unsqueeze(0) * max_factor
                temp_min_y = torch.min(temp_y, dim=0).values.unsqueeze(0) * min_factor

                if if_multi or (if_posthoc and cur_iter in rmse_list):
                    if pareto_tensors[task_id][:, :obj_num].shape[0] > 1:
                        # Normalization 1:
                        # Use the whole population to normalize pareto tensors
                        norm_pareto_y = (pareto_tensors[task_id][:, :obj_num] - temp_min_y) / \
                                        (temp_max_y + 1e-10 - temp_min_y)

                        # Normalization 2:
                        # Scale each dimension in pareto tensors to obtain weights
                        # pareto_w and pareto_x serve as inverse learning
                        # TODO:
                        # Should I just save the normalized predictions here?
                        pareto_w, pareto_x = _pareto_weights(pareto_tensors[task_id][:, obj_num:(obj_num + sol_size)],
                                                             norm_pareto_y, if_align)
                        w_list.append(pareto_w)
                        x_list.append(pareto_x)
                    else:
                        nds = NonDominatedSorting()
                        idx_nds = nds.do(bayesian_tensors[task_id][:cur_iter, :obj_num].numpy())
                        new_front_tensors = bayesian_tensors[task_id][idx_nds[1], :]
                        print("new front tensors is class: {}".format(new_front_tensors.__class__))
                        print("shape: {}".format(new_front_tensors.shape))
                        new_front = torch.cat([pareto_tensors[task_id][:, :], new_front_tensors])

                        norm_pareto_y = (new_front[:, :obj_num] - temp_min_y) / \
                                        (temp_max_y + 1e-10 - temp_min_y)

                        pareto_w, pareto_x = _pareto_weights(new_front[:, obj_num:(obj_num + sol_size)],
                                                             norm_pareto_y, if_align)
                        w_list.append(pareto_w)
                        x_list.append(pareto_x)

                # Normalization 3:
                # Normalize for better forward model construction
                norm_y = (train_y - torch.mean(train_y)) / torch.std(train_y)
                norm_y = norm_y.to(device)
                train_y = train_y.to(device)
                # fetch likelihood and model
                likelihood = gpytorch.likelihoods.GaussianLikelihood()
                likelihood = likelihood.to(device)
                y_best = torch.min(train_y, dim=0).values.unsqueeze(0)

                if if_forward_multi:
                    multi_x_list.append(train_x)
                    multi_y_list.append(norm_y)
                    if task_id == problem_size - 1:
                        multi_model_list, multi_likelihood_list, _ = multi_hadamard(multi_x_list,
                                                                                    multi_y_list,
                                                                                    if_fixed=if_fixed,
                                                                                    if_noise=if_noise)
                        multi_forward_gp_list = multi_model_list
                        multi_forward_likelihood_list = multi_likelihood_list
                elif if_forward_transfer:
                    multi_x_list.append(train_x)
                    multi_y_list.append(norm_y)
                    if task_id == problem_size - 1:
                        model_list, likelihood_list = single_hadamard_parallel(multi_x_list,
                                                                               multi_y_list,
                                                                               if_pair=True)

                        for inner_task_id in range(problem_size):
                            inner_model_list, inner_likelihood_list = multi_transfer_parallel(model_list,
                                                                                              inner_task_id,
                                                                                              problem_size)
                            pair_models[inner_task_id] = inner_model_list
                            pair_likelihoods[inner_task_id] = inner_likelihood_list
                else:
                    pass
                # model = VanillaGP(train_x, train_y, likelihood).to(device)
                model = VanillaGP(train_x, norm_y, likelihood).to(device)
                # Check train function to indicate whether the model is sufficiently trained?
                # forward train GP for one scalar direction
                train(model, likelihood, train_x, norm_y, train_iter, if_debug=False)
                forward_gp_list.append(model)
                forward_likelihood_list.append(likelihood)

            # ParEGO evaluation
            for task_id in range(problem_size):
                if not if_forward_multi and not if_forward_transfer:
                    model = forward_gp_list[task_id]
                    likelihood = forward_likelihood_list[task_id]

                if if_multi:
                    pass

                # Herein, we sample the next solution by some criteria and do evaluation for ParEGO
                else:
                    ans = next_sample([model], [likelihood], sol_size,
                                      torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                                      if_debug=False)
                    params = ans.unsqueeze(0)

                    if if_amt:
                        mixModel = MixtureModel(amt_model_list, task_id=task_id + 1)
                        mixModel.createTable(distribution_solution_list[task_id], True, 'mvarnorm')
                        mixModel.EMstacking()
                        mixModel.mutate()
                        offspring = torch.from_numpy(mixModel.sample(500)).float()
                        candidates = torch.concat([params, offspring])
                        candidates = torch.clamp(candidates, 0, 1)
                        # print("Coefficients: {}.".format(torch.from_numpy(mixModel.alpha).float()))

                        candidates_lcb = model_lcb(model, likelihood, candidates)
                        candidate_min = torch.argmin(candidates_lcb).item()
                        ans = candidates[candidate_min]
                        params = ans.unsqueeze(0)

                    result = problem_list[task_id].evaluate(params.clone())
                    result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                             torch.tensor(cur_iter).view(1, -1)), dim=1)
                    bayesian_tensors[task_id][cur_iter] = result_item

                    if_change = True
                    if cur_iter == 0:
                        pareto_tensors[task_id] = result_item
                    else:
                        # if pareto?
                        pareto_tensors[task_id], if_change = \
                            insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                    # record pareto_set size after evaluation
                    pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                    pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

                    # post-processing for adaptive model transfer
                    if if_amt:
                        distribution_tensors = pareto_tensors[task_id]

                        if distribution_tensors.shape[0] >= sample_size // 4:
                            pass
                        else:
                            front_id = 1
                            nds = NonDominatedSorting()
                            idx_nds = nds.do(bayesian_tensors[task_id][:(cur_iter + 1), :obj_num].numpy())
                            while distribution_tensors.shape[0] < sample_size // 4:
                                new_front_tensors = bayesian_tensors[task_id][idx_nds[front_id], :]
                                distribution_tensors = torch.cat([distribution_tensors, new_front_tensors])
                                front_id += 1

                        prob_model = ProbabilisticModel('mvarnorm')
                        distribution_solution_list[task_id] = \
                            distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy()
                        prob_model.buildModel(solutions=distribution_tensors[:, obj_num:(obj_num + sol_size)].numpy())
                        amt_model_list[task_id] = prob_model
                        # print("Task_id: {} with Solutions: {}".format(task_id, distribution_tensors))

                    if cur_iter in rmse_list:
                        model_list, likelihood_list, task_mask = multi_hadamard(w_list, x_list,
                                                                                if_fixed=if_fixed, if_noise=if_noise)
                        inv_model_list = model_list
                        inv_likelihood_list = likelihood_list

            # invMTGP without forward model or with forward multitask/transfer model
            if if_multi and not if_single:
                # For multi-task invMTGP, we obtain the model/likelihood list
                # and the task mask to conduct the inference
                model_list, likelihood_list, task_mask = multi_hadamard(w_list, x_list,
                                                                        if_fixed=if_fixed, if_noise=if_noise)
                total_tasks = torch.arange(problem_size, dtype=torch.long)
                effective_size = int(torch.sum(task_mask).item())
                # This cur_weight param should be the same for every problem
                cur_weight = weight_vectors[0][cur_iter - sample_size]
                cur_weight = 1 / (cur_weight + 1e-6)
                cur_weight = cur_weight / torch.sum(cur_weight)
                inver_sample_size = 500

                if cur_iter in rmse_list:
                    assert effective_size == problem_size
                    inv_model_list = model_list
                    inv_likelihood_list = likelihood_list

                if effective_size > 1:
                    # prepare the test input
                    test_x = cur_weight[None, :].repeat(effective_size, 1)
                    test_ind = torch.arange(effective_size, dtype=torch.long)
                    test_i = total_tasks[task_mask > 0]
                    hadamard_cur_prediction = torch.Tensor([])
                    hadamard_cur_uncertainty = torch.Tensor([])
                    # print("model list with length {}.".format(len(model_list)))
                    for dim in range(sol_size):
                        multi_cur_mean, multi_cur_std = multi_evaluation(model=model_list[dim],
                                                                         likelihood=likelihood_list[dim],
                                                                         test_x=test_x,
                                                                         test_id=test_ind)

                        hadamard_cur_prediction = torch.cat((hadamard_cur_prediction, multi_cur_mean.unsqueeze(1)),
                                                            dim=1)
                        hadamard_cur_uncertainty = torch.cat((hadamard_cur_uncertainty, multi_cur_std.unsqueeze(1)),
                                                             dim=1)

                    for hada_id, task_id in enumerate(test_i):
                        candidates = hadamard_cur_prediction[hada_id, :] + \
                                     torch.randn(inver_sample_size, sol_size) * hadamard_cur_uncertainty[hada_id, :]
                        candidates = torch.clamp(candidates, 0, 1).float()

                        if not if_forward_multi and not if_forward_transfer:
                            candidates_lcb = model_lcb(forward_gp_list[task_id],
                                                       forward_likelihood_list[task_id],
                                                       candidates)
                        elif if_forward_multi:
                            # Do Something!!!
                            # Derive the candidate solution via lcb of forward multitask GP
                            # using the k-task's information
                            candidate_indices = torch.full((candidates.shape[0], 1),
                                                           dtype=torch.long,
                                                           fill_value=task_id)
                            candidates_lcb = multi_model_lcb(multi_forward_gp_list[0],
                                                             multi_forward_likelihood_list[0],
                                                             candidates,
                                                             candidate_indices)
                        else:
                            assert if_forward_transfer
                            # Do Something!!!
                            # Derive the candidate solution via lcb of forward transfer GP
                            # using the k-task's information
                            candidate_indices = torch.full((candidates.shape[0], 1),
                                                           dtype=torch.long,
                                                           fill_value=0)
                            # Input: the model_list from task_id-th task
                            # Internal-Input: the mean and the std from input
                            # Output: the candidate lcb results
                            candidates_lcb, transfer = \
                                transfer_model_lcb(pair_models[task_id.item()],
                                                   pair_likelihoods[task_id.item()],
                                                   (candidates, candidate_indices),
                                                   (forward_gp_list[task_id.item()],
                                                    forward_likelihood_list[task_id.item()]),
                                                   if_max, if_avg)

                        # print("After model_lcb")
                        candidate_min = torch.argmin(candidates_lcb).item()
                        ans = candidates[candidate_min]

                        params = ans.unsqueeze(0)
                        result = problem_list[task_id].evaluate(params.clone())
                        result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                                 torch.tensor(cur_iter).view(1, -1)), dim=1)
                        bayesian_tensors[task_id][cur_iter] = result_item

                        if cur_iter == 0:
                            pareto_tensors[task_id] = result_item
                        else:
                            # if pareto?
                            pareto_tensors[task_id], if_change = \
                                insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                        print("if change?: {}".format(int(if_change)))

                        # record pareto_set size after initialization
                        pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                        pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

                # Serve as error handling for those with only 1 non-dominated solution
                for task_id in range(problem_size):
                    if task_mask[task_id] > 0:
                        pass

                    else:
                        # Serve as error handling for those with only 1 non-dominated solution
                        temp_model = forward_gp_list[task_id]
                        temp_likelihood = forward_likelihood_list[task_id]
                        ans = next_sample([temp_model], [temp_likelihood], sol_size,
                                          torch.tensor([1], dtype=torch.float32).to(device), opt_iter=test_iter,
                                          if_debug=False)
                        params = ans.unsqueeze(0)
                        result = problem_list[task_id].evaluate(params.clone())
                        result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                                 torch.tensor(cur_iter).view(1, -1)), dim=1)
                        bayesian_tensors[task_id][cur_iter] = result_item

                        if_change = True
                        if cur_iter == 0:
                            pareto_tensors[task_id] = result_item
                        else:
                            # if pareto?
                            pareto_tensors[task_id], if_change = \
                                insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                        # record pareto_set size after initialization
                        pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                        pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

            task_pair_flag = torch.zeros(problem_size)
            if if_multi and if_single:
                # print("Before train we have got the variable like {}\n and {}\n".format(model_list, likelihood_list))
                time_s_train = time.time()
                # model_list, likelihood_list = single_hadamard(w_list, x_list)
                # each list consists of N items (N = task_num x dim_num)
                # in the list we query the item by model_list[task_id * dim_num + dim_id]
                model_list, likelihood_list = single_hadamard_parallel(w_list, x_list, if_pair)
                # print("After independent GP models.")
                # if the param if_pair is True we should randomly generate a task pair
                # train and fetch the transferGP models into pair_models/pair_likelihoods dict()
                if if_pair:
                    task_pair = random.sample(range(0, problem_size), 2)
                    task_pair_flag[task_pair[0]] = 1
                    task_pair_flag[task_pair[1]] = 1
                    # We retrain the transferGP herein for possible transfer learning within proper task pairs
                    # using the original model_list and likelihood list we construct the transferGP model
                    for pair_id in range(len(task_pair)):
                        # Devise a method to include model_list, likelihood_list, source_id, target_id
                        # to return a list of models
                        target_id = task_pair[pair_id]
                        source_id = task_pair[(pair_id + 1) % 2]
                        # print("source {} to target {}.".format(source_id, target_id))
                        tmp_model_list, tmp_likelihood_list = pair_transfer_parallel(model_list=model_list,
                                                                                     source_id=source_id,
                                                                                     target_id=target_id,
                                                                                     problem_size=problem_size,
                                                                                     sol_size=sol_size)
                        pair_models[target_id] = tmp_model_list
                        pair_likelihoods[target_id] = tmp_likelihood_list

                time_t_train = time.time()
                print("Training time: {}.".format(time_t_train - time_s_train))
                # for task_id in range(problem_range):
                #     print("Task {} with sample size {}.".format(task_id + 1, w_list[task_id].shape[0]))

                cur_weight = weight_vectors[0][cur_iter - sample_size]
                cur_weight = 1 / (cur_weight + 1e-6)
                cur_weight = cur_weight / torch.sum(cur_weight)
                inver_sample_size = 10000

                if cur_iter in rmse_list:
                    inv_model_list = model_list
                    inv_likelihood_list = likelihood_list
                    if if_pair:
                        inv_transfer_model_dict = pair_models
                        inv_transfer_likelihood_dict = pair_likelihoods

                test_x = cur_weight[None, :]

                for task_id in range(problem_size):

                    cur_prediction = torch.Tensor([])
                    cur_uncertainty = torch.Tensor([])

                    # time_eval_s = time.time()
                    for dim in range(sol_size):
                        model_ind = task_id * sol_size + dim
                        if if_pair and task_pair_flag[task_id] == 1:
                            # The evaluation herein is to use the model_list stored
                            # in the pair_models and pair_likelihoods
                            cur_mean, cur_std = evaluation(model=pair_models[task_id][dim],
                                                           likelihood=pair_likelihoods[task_id][dim],
                                                           test_x=(test_x,
                                                                   torch.full((1, 1), dtype=torch.long, fill_value=0)),
                                                           if_grad=False)
                            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
                            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

                        else:
                            # Set up the if_grad to False
                            # cuz the evaluation cannot optimize anything
                            cur_mean, cur_std = evaluation(model=model_list[model_ind],
                                                           likelihood=likelihood_list[model_ind],
                                                           test_x=test_x,
                                                           if_grad=False)
                            cur_prediction = torch.cat((cur_prediction, cur_mean.unsqueeze(1)), dim=1)
                            cur_uncertainty = torch.cat((cur_uncertainty, cur_std.unsqueeze(1)), dim=1)

                    candidates = cur_prediction + torch.randn(inver_sample_size, sol_size) * cur_uncertainty
                    candidates = torch.clamp(candidates, 0, 1).float()
                    candidates_lcb = model_lcb(forward_gp_list[task_id], forward_likelihood_list[task_id], candidates)
                    candidate_min = torch.argmin(candidates_lcb).item()
                    ans = candidates[candidate_min]
                    # time_eval_t = time.time()
                    # print("Evaluation time: {}.".format(time_eval_t - time_eval_s))

                    params = ans.unsqueeze(0)
                    result = problem_list[task_id].evaluate(params.clone())
                    result_item = torch.cat((result.view(1, -1), params.view(1, -1),
                                             torch.tensor(cur_iter).view(1, -1)), dim=1)
                    bayesian_tensors[task_id][cur_iter] = result_item

                    if cur_iter == 0:
                        pareto_tensors[task_id] = result_item
                    else:
                        # if pareto?
                        pareto_tensors[task_id], if_change = \
                            insert_pareto(pareto_tensors[task_id], result_item, obj_num)

                    # record pareto_set size after initialization
                    pareto_records[task_id][cur_iter, :] = pareto_tensors[task_id].shape[0]
                    pareto_tensors_inner[task_id].append(bayesian_tensors[task_id][:(cur_iter + 1)])

            # Compute IGD
            for task_id in range(problem_size):
                # igd_records[task_id][cur_iter] = igd(front_list[task_id], pareto_tensors[task_id][:, :obj_num])
                igd_records[task_id][cur_iter] = igd_plus(front_list[task_id],
                                                          bayesian_tensors[task_id][:(cur_iter + 1), :obj_num])
            # Compute RMSE
            if cur_iter in rmse_list and (if_multi or if_posthoc):
                # Do not compute for parEGO methods and only
                # compute RMSE metric for the final iteration
                for task_id in range(problem_size):
                    if if_single and not if_pair:
                        # For Independent GP mode
                        rmse_records.append(_compute_rmse(model_list=inv_model_list,
                                                          likelihood_list=inv_likelihood_list,
                                                          mode="STGP", weight=weight_list[task_id],
                                                          front=front_list[task_id],
                                                          task_id=task_id,
                                                          dim_size=sol_size,
                                                          problem_list=problem_list))
                    elif if_single and if_pair:
                        # For Independent GP mode
                        if task_pair_flag[task_id] == 1:
                            rmse_records.append(_compute_rmse(model_list=inv_transfer_model_dict[task_id],
                                                              likelihood_list=inv_transfer_likelihood_dict[task_id],
                                                              mode="TGP", weight=weight_list[task_id],
                                                              front=front_list[task_id],
                                                              task_id=task_id,
                                                              dim_size=sol_size,
                                                              problem_list=problem_list))
                        else:
                            rmse_records.append(_compute_rmse(model_list=inv_model_list,
                                                              likelihood_list=inv_likelihood_list,
                                                              mode="STGP", weight=weight_list[task_id],
                                                              front=front_list[task_id],
                                                              task_id=task_id,
                                                              dim_size=sol_size,
                                                              problem_list=problem_list))
                    else:
                        # For multi-task GP mode
                        rmse_records.append(_compute_rmse(model_list=inv_model_list,
                                                          likelihood_list=inv_likelihood_list,
                                                          mode="MTGP", weight=weight_list[task_id],
                                                          front=front_list[task_id],
                                                          task_id=task_id,
                                                          dim_size=sol_size,
                                                          problem_list=problem_list))

    return pareto_tensors, hv_records, obj_num, pareto_records, igd_records, rmse_records, pareto_tensors_inner


def run_main(problem_id, main_method_name, n_trials=0):
    # prepare problem_list
    problem_name_list = problems[problem_id]
    problem_list = []
    for problem_name in problem_name_list:
        problem_list.append(get_problem(problem_name))
        print(problem_list[-1].current_name)

    prob_params = configure_problem(problem_id)
    meth_params = configure_method(main_method_name)
    print("meth_params goes to {}.".format(meth_params))
    print("prob_params goes to {}.".format(prob_params))

    my_dict = dict()
    pareto_records_list = []
    pareto_tensor_inner_list = []
    igd_records_list = []
    rmse_records_list = []

    for trial_id in range(n_trials):

        pareto_tensors, hv_records, obj_num, pareto_records, igd_records, rmse_records, pareto_tensors_inner = \
            run_method(problem_list=problem_list,
                       problem_params=prob_params,
                       method_params=meth_params)

        pareto_tensor_inner_list.append(pareto_tensors_inner)
        pareto_records_list.append(pareto_records)
        igd_records_list.append(igd_records)
        rmse_records_list.append(rmse_records)

    my_dict['record'] = pareto_tensor_inner_list
    my_dict['pareto'] = pareto_records_list
    my_dict['igd'] = igd_records_list
    my_dict['rmse'] = rmse_records_list
    my_dict['dim'] = problem_list[0].n_dim
    my_dict['obj'] = problem_list[0].n_obj

    torch.save(my_dict, "./result_ppsn/{}_{}_{}_revise_10.pth".format(problem_id, problem_list[0].current_name, method_name))


if __name__ == "__main__":
    for key_id in problems:
        if key_id not in [11]:
            continue
        #
        # if key_id == 6:
        #     continue

        # if key_id > 9:
        #     continue

        # if key_id >= 13:
        #     break
        # if key_id != 8:
        #     continue
        for method_name in tot_method_list:
            run_main(key_id, method_name, n_trials=10)
