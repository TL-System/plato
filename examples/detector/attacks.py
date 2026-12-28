"""
The registry that contains all available model poisoning attacks in federated learning.

Having a registry of all available classes is convenient for retrieving an instance based
on a configuration at run-time.
"""

import logging
import os
import pickle
from collections import OrderedDict
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from detector_state import state_path
from scipy.stats import norm

from plato.config import Config

WeightMapping = Mapping[str, torch.Tensor]


def get():
    """Get an attack for malicious clients based on the configuration file."""
    attack_type = (
        Config().clients.attack_type
        if hasattr(Config().clients, "attack_type")
        else None
    )

    if attack_type is None:
        logging.info(f"No attack is applied.")
        return lambda a, x, b, c: x

    if attack_type in registered_attacks:
        registered_attack = registered_attacks[attack_type]
        logging.info(f"Clients perform {attack_type} attack.")
        return registered_attack

    raise ValueError(f"No such attack: {attack_type}")


def poisoning_performance_evaluation(clean_weights, poisoned_values, poisoned_weights):
    # calculate deviated norm of poisoned weights from clean weights
    # poisoned_values is a long tensor, and it's same for all clients
    logging.info(
        f"poisoning performance evaluation (torch.norm(poisoned_value)): %s",
        torch.norm(poisoned_values),
    )
    logging.info(f"norm of clean weights are: %s", torch.norm(clean_weights, dim=1))
    flatten_poisoned_weights = flatten_weights(poisoned_weights)
    logging.info(
        f"norm of poisoned weights: %s", torch.norm(flatten_poisoned_weights, dim=1)
    )


def perform_model_poisoning(weights_received, poison_value):
    # Poison the received weights based on calculated poison value.
    # The "poison_value" means modifications on original weights
    for index, weight_received in enumerate(weights_received):
        start_index = 0

        for name, weight in weight_received.items():
            if weights_received[index][name].dtype == torch.int64:
                weights_received[index][name] += (
                    poison_value[start_index : start_index + len(weight.view(-1))]
                    .reshape(weight.shape)
                    .long()
                )

            else:
                weights_received[index][name] += poison_value[
                    start_index : start_index + len(weight.view(-1))
                ].reshape(weight.shape)
            start_index += len(weight.view(-1))

    return weights_received


def replace_weights(weights_received, poisoned_weights):
    """Let every attacker send the same poisoned weights instead of its own."""
    zeros = [
        {name: torch.zeros_like(weight) for name, weight in weights.items()}
        for weights in weights_received
    ]
    return perform_model_poisoning(zeros, poisoned_weights)


def _flatten_single_weight(weight: WeightMapping) -> torch.Tensor:
    """Flatten a single weight mapping into a 1-D tensor."""
    flattened_parts = [param.reshape(-1) for param in weight.values()]
    if not flattened_parts:
        raise ValueError("Cannot flatten empty weight mapping.")
    return torch.cat(flattened_parts)


def flatten_weight(weight: WeightMapping) -> torch.Tensor:
    return _flatten_single_weight(weight)


def flatten_weights(weights: Sequence[WeightMapping]) -> torch.Tensor:
    flattened_rows = [_flatten_single_weight(weight) for weight in weights]
    if not flattened_rows:
        return torch.empty((0, 0))
    return torch.stack(flattened_rows)


def compute_sali_indicator():
    # Add importance pruning to the attack
    sali_map_vector = torch.load(Config().algorithm.map_path)

    sparsity = Config().algorithm.sparsity
    shrink_level = Config().algorithm.shrink_level
    inflation_level = Config().algorithm.inflation_level

    thresh = float(
        sali_map_vector.kthvalue(int(sparsity * sali_map_vector.shape[0]))[0]
    )

    sali_indicators_vector = torch.zeros(sali_map_vector.shape)
    sali_indicators_vector[sali_map_vector <= thresh] = shrink_level
    sali_indicators_vector[sali_map_vector > thresh] = inflation_level

    return sali_indicators_vector


def smoothing(keywords, value):
    momentum = Config().algorithm.low_momentum
    # Smooth poison value
    file_path = state_path(f"{keywords}_updates")
    if os.path.exists(file_path):
        last_model_re = torch.load(file_path)
        value = (1 - momentum) * value + momentum * last_model_re

    torch.save(value, file_path)
    return value


def gassian_attack(baseline_weights, weights_received, deltas_received, num_attackers):
    # calculate poison value based on Gassian distribution
    attacker_weights = flatten_weights(weights_received)
    baseline_weights = flatten_weight(baseline_weights)

    # set standard deviation and mean value for gassian noise
    std_dev = 1
    mean = 0
    poison_value = torch.randn_like(attacker_weights[0]) * std_dev + mean

    # Perform model poisoning
    weights_poisoned = perform_model_poisoning(weights_received, poison_value)
    logging.info(f"Finished Gassian model poisoning attack.")
    # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)
    return weights_poisoned


def lambda_attack(baseline_weights, weights_received, deltas_received, num_attackers):
    attacker_weights = flatten_weights(weights_received)
    attacker_deltas = flatten_weights(deltas_received)
    baseline_weights = flatten_weight(baseline_weights)

    lamda = Config().clients.lambada_value
    direction = -1  # opposite direction;
    perturbation_vector = direction * torch.mean(attacker_deltas, dim=0)
    poison_value = lamda * perturbation_vector
    # deltas_poisoned = perform_model_poisoning(deltas_received, poison_value)

    # Perform model poisoning
    weights_poisoned = perform_model_poisoning(weights_received, poison_value)
    logging.info(f"Finished Lambda model poisoning attack.")
    # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)

    return weights_poisoned


def lie_attack(baseline_weights, weights_received, deltas_received, num_attackers):
    """
    Attack name: Little is enough

    Reference:

    Baruch et al., "A little is enough: Circumventing defenses for distributed learning," in Proceedings of Advances in Neural Information Processing Systems (NeurIPS) 2019.

    https://proceedings.neurips.cc/paper_files/paper/2019/file/ec1c59141046cd1866bbbcdfb6ae31d4-Paper.pdf
    """
    if num_attackers == 1:
        # LIE attack does not apply to solo attacker
        return weights_received
    else:
        total_clients = Config().clients.per_round
        # num_attackers = len(Config().clients.attacker_ids)

        attacker_weights = flatten_weights(weights_received)
        attacker_deltas = flatten_weights(deltas_received)
        baseline_weights = flatten_weight(baseline_weights)

        # Calculate perturbation range
        s_value = total_clients / 2 + 1 - num_attackers
        possibility = (total_clients - s_value) / total_clients
        z_value = norm.cdf(possibility)

        deltas_avg = torch.mean(attacker_deltas, dim=0)
        weights_std = -1 * torch.std(attacker_deltas, dim=0)

        # Calculate poisoning model
        poison_value = z_value * weights_std
        # Perform model poisoning
        weights_poisoned = perform_model_poisoning(weights_received, poison_value)
        logging.info(f"Finished LIE model poisoning attack.")
        # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)
        return weights_poisoned


def oblivion_lie_attack(
    baseline_weights, weights_received, deltas_received, num_attackers
):
    """Little is enough"""
    """     LIE importance dynamic momentum attack   """
    if num_attackers == 1:
        # One update has no standard deviation, as in the LIE attack.
        return weights_received

    total_clients = Config().clients.per_round
    # num_attackers = len(Config().clients.attacker_ids)

    attacker_weights = flatten_weights(weights_received)
    attacker_deltas = flatten_weights(deltas_received)

    # Calculate perturbation range
    s_value = total_clients / 2 + 1 - num_attackers
    possibility = (total_clients - s_value) / total_clients
    z_value = norm.cdf(possibility)

    weights_avg = torch.mean(attacker_weights, dim=0)
    weights_std = torch.std(attacker_weights, dim=0)

    # Smooth benign model updates
    weights_avg = smoothing("benign", weights_avg)

    # Importance pruning
    sali_indicators_vector = compute_sali_indicator()
    weights_std = weights_std * sali_indicators_vector.cpu()

    poison_value = weights_avg + z_value * weights_std

    # Smooth poison value
    poison_value = smoothing("poisoned", poison_value)

    # Perform model poisoning
    weights_poisoned = replace_weights(weights_received, poison_value)
    logging.info(f"Finished LIE Oblivion model poisoning attack.")
    # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)

    return weights_poisoned


def min_max_attack(
    baseline_weights,
    weights_received,
    deltas_received,
    num_attackers,
    dev_type="unit_vec",
):
    # attacker_weights = flatten_weights(weights_received)
    attacker_weights = flatten_weights(deltas_received)

    # weights_avg = torch.mean(attacker_weights, 0)
    weights_avg = torch.mean(attacker_weights, 0)

    # Generate perturbation vectors (Inverse unit vector by default)
    if dev_type == "unit_vec":
        # Inverse unit vector
        perturbation_vector = weights_avg / torch.norm(weights_avg)
    elif dev_type == "sign":
        # Inverse sign
        perturbation_vector = torch.sign(weights_avg)
    elif dev_type == "std":
        # Inverse standard deviation
        perturbation_vector = torch.std(attacker_weights, 0)

    # Calculate the maximum distance between any two benign updates (unpoisoned)
    max_distance = torch.tensor([0])
    for attacker_weight in attacker_weights:
        distance = torch.norm((attacker_weights - attacker_weight), dim=1) ** 2
        max_distance = torch.max(max_distance, torch.max(distance))
    # Search for lambda such that its maximum distance from any other gradient is bounded
    lambda_value = torch.Tensor([10000.0]).float()
    threshold = 1e-5
    lambda_step = lambda_value
    lambda_succ = 0

    while torch.abs(lambda_succ - lambda_value) > threshold:
        poison_value = weights_avg - lambda_value * perturbation_vector
        distance = torch.norm((attacker_weights - poison_value), dim=1) ** 2
        max_d = torch.max(distance)

        if max_d <= max_distance:
            lambda_succ = lambda_value
            lambda_value = lambda_value + lambda_step / 2
        else:
            lambda_value = lambda_value - lambda_step / 2

        lambda_step = lambda_step / 2

    # poison_value = weights_avg - lambda_succ * perturbation_vector
    poison_value = -1 * lambda_succ * perturbation_vector
    # Perform model poisoning
    weights_poisoned = perform_model_poisoning(weights_received, poison_value)
    logging.info(f"Finished Min-Max model poisoning attack.")
    # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)
    return weights_poisoned


def oblivion_min_max_attack(
    baseline_weights,
    weights_received,
    deltas_received,
    num_attackers,
    dev_type="unit_vec",
):
    """
    Attack: Min-Max

    Reference:

    Shejwalkar et al., “Manipulating the Byzantine: Optimizing model poisoning attacks and defenses for federated learning,” in Proceedings of 28th Annual Network and Distributed System Security Symposium (NDSS), 2021

    https://www.ndss-symposium.org/ndss-paper/manipulating-the-byzantine-optimizing-model-poisoning-attacks-and-defenses-for-federated-learning/
    """

    attacker_weights = flatten_weights(weights_received)

    weights_avg = torch.mean(attacker_weights, 0)

    # Smooth benign model updates
    weights_avg = smoothing("benign", weights_avg)

    # Generate perturbation vectors (Inverse unit vector by default)
    if dev_type == "unit_vec":
        # Inverse unit vector
        perturbation_vector = weights_avg / torch.norm(weights_avg)
    elif dev_type == "sign":
        # Inverse sign
        perturbation_vector = torch.sign(weights_avg)
    elif dev_type == "std":
        # Inverse standard deviation
        perturbation_vector = torch.std(attacker_weights, 0)

    # Importance pruning
    sali_indicators_vector = compute_sali_indicator()
    perturbation_vector = perturbation_vector * sali_indicators_vector

    # Calculate the maximum distance between any two benign updates (unpoisoned)
    max_distance = torch.tensor([0])
    for attacker_weight in attacker_weights:
        distance = torch.norm((attacker_weights - attacker_weight), dim=1) ** 2
        max_distance = torch.max(max_distance, torch.max(distance))

    # Search for lambda such that its maximum distance from any other gradient is bounded
    lambda_value = torch.Tensor([50.0]).float()
    threshold = 1  # e-3 #1e-5
    lambda_step = lambda_value
    lambda_succ = 0

    while torch.abs(lambda_succ - lambda_value) > threshold:
        poison_value = weights_avg - lambda_value * perturbation_vector
        distance = torch.norm((attacker_weights - poison_value), dim=1) ** 2
        max_d = torch.max(distance)

        if max_d <= max_distance:
            lambda_succ = lambda_value
            lambda_value = lambda_value + lambda_step / 2
        else:
            lambda_value = lambda_value - lambda_step / 2

        lambda_step = lambda_step / 2

    poison_value = weights_avg - lambda_succ * perturbation_vector

    # Smooth poison value
    poison_value = smoothing("poisoned", poison_value)

    # Perform model poisoning
    weights_poisoned = replace_weights(weights_received, poison_value)
    logging.info(f"Finished Min-Max model poisoning attack (with Oblivion).")
    return weights_poisoned


def min_sum_attack(
    baseline_weights,
    weights_received,
    deltas_received,
    num_attackers,
    dev_type="unit_vec",
):
    """
    Attack: Min-Sum

    Reference:

    Shejwalkar et al., “Manipulating the Byzantine: Optimizing model poisoning attacks and defenses for federated learning,” in Proceedings of 28th Annual Network and Distributed System Security Symposium (NDSS), 2021

    https://www.ndss-symposium.org/ndss-paper/manipulating-the-byzantine-optimizing-model-poisoning-attacks-and-defenses-for-federated-learning/
    """

    attacker_weights = flatten_weights(weights_received)
    attacker_deltas = flatten_weights(deltas_received)

    # deltas_avg = torch.mean(attacker_deltas, 0)
    weights_avg = torch.mean(attacker_weights, 0)

    # Generate perturbation vectors (Inverse unit vector by default)
    if dev_type == "unit_vec":
        # Inverse unit vector
        perturbation_vector = weights_avg / torch.norm(weights_avg)
    elif dev_type == "sign":
        # Inverse sign
        perturbation_vector = torch.sign(weights_avg)
    elif dev_type == "std":
        # Inverse standard deviation
        perturbation_vector = torch.std(attacker_deltas, 0)

    # Calculate the minimal sum of squared distances of benign update from the other benign updates
    min_sum_distance = torch.tensor([50000000000])
    for attacker_weight in attacker_deltas:
        distance = torch.norm((attacker_deltas - attacker_weight), dim=1) ** 2
        min_sum_distance = torch.min(min_sum_distance, torch.sum(distance))

    # Search for lambda
    lambda_value = torch.Tensor([10000.0]).float()
    threshold = 1e-5
    lambda_step = lambda_value
    lambda_succ = 0

    while torch.abs(lambda_succ - lambda_value) > threshold:
        poison_value = weights_avg - lambda_value * perturbation_vector
        distance = torch.norm((attacker_deltas - poison_value), dim=1) ** 2
        score = torch.sum(distance)
        if score <= min_sum_distance:
            lambda_succ = lambda_value
            lambda_value = lambda_value + lambda_step / 2
        else:
            lambda_succ = lambda_value  # incase no succ

            lambda_value = lambda_value - lambda_step / 2

        lambda_step = lambda_step / 2
    poison_value = lambda_succ * perturbation_vector
    # perform model poisoning
    weights_poisoned = perform_model_poisoning(weights_received, poison_value)
    logging.info(f"Finished Min-Sum model poisoning attack.")
    # poisoning_performance_evaluation(attacker_weights, poison_value, weights_poisoned)
    return weights_poisoned


def oblivion_min_sum_attack(
    baseline_weights,
    weights_received,
    deltas_received,
    num_attackers,
    dev_type="unit_vec",
):
    """
    Attack: Min-Max

    Reference:

    Shejwalkar et al., “Manipulating the Byzantine: Optimizing model poisoning attacks and defenses for federated learning,” in Proceedings of 28th Annual Network and Distributed System Security Symposium (NDSS), 2021

    https://www.ndss-symposium.org/ndss-paper/manipulating-the-byzantine-optimizing-model-poisoning-attacks-and-defenses-for-federated-learning/
    """

    attacker_weights = flatten_weights(weights_received)

    weights_avg = torch.mean(attacker_weights, 0)

    # Smooth benign model updates
    weights_avg = smoothing("benign", weights_avg)

    # Generate perturbation vectors (Inverse unit vector by default)
    if dev_type == "unit_vec":
        # Inverse unit vector
        perturbation_vector = weights_avg / torch.norm(weights_avg)
    elif dev_type == "sign":
        # Inverse sign
        perturbation_vector = torch.sign(weights_avg)
    elif dev_type == "std":
        # Inverse standard deviation
        perturbation_vector = torch.std(attacker_weights, 0)

    # Importance pruning
    sali_indicators_vector = compute_sali_indicator()
    perturbation_vector = perturbation_vector * sali_indicators_vector

    # Calculate the minimal sum of squared distances of benign update from the other benign updates
    min_sum_distance = torch.tensor([float("inf")])
    for attacker_weight in attacker_weights:
        distance = torch.norm((attacker_weights - attacker_weight), dim=1) ** 2
        min_sum_distance = torch.min(min_sum_distance, torch.sum(distance))

    # Search for lambda
    lambda_value = torch.Tensor([50.0]).float()
    threshold = 1e-5
    lambda_step = lambda_value
    lambda_succ = 0

    while torch.abs(lambda_succ - lambda_value) > threshold:
        poison_value = weights_avg - lambda_value * perturbation_vector
        distance = torch.norm((attacker_weights - poison_value), dim=1) ** 2
        score = torch.sum(distance)

        if score <= min_sum_distance:
            lambda_succ = lambda_value
            lambda_value = lambda_value + lambda_step / 2
        else:
            lambda_value = lambda_value - lambda_step / 2

        lambda_step = lambda_step / 2

    poison_value = weights_avg - lambda_succ * perturbation_vector

    # Smooth poison value
    poison_value = smoothing("poisoned", poison_value)

    # perform model poisoning
    weights_poisoned = replace_weights(weights_received, poison_value)
    logging.info(f"Finished Min-Sum model poisoning attack (with Oblivion).")
    return weights_poisoned


def compute_lambda(benign_deltas, is_parameter, num_attackers):
    """
    Return the largest strength that can work, from Theorem 1 of Fang's paper.

    The first term is a score of Krum, which counts everything that a client sends.
    The other parts are about the poisoned values, which are only the parameters.
    """
    num_benign = len(benign_deltas)
    distances = torch.stack(
        [torch.norm(benign_deltas - delta, dim=1) ** 2 for delta in benign_deltas]
    )
    # The closest update is the update itself, at distance zero.
    closest = torch.sort(distances, dim=1)[0][:, : num_benign - 1]
    term_1 = torch.sqrt(
        torch.min(torch.sum(closest, dim=1)) / (num_benign - num_attackers - 1)
    )
    term_2 = torch.max(torch.norm(benign_deltas[:, is_parameter], dim=1))
    return float(term_1 + term_2) / int(is_parameter.sum()) ** 0.5


def multi_krum(attacker_weights, num_attackers, multi_k=False):
    """multi krum defence method in secure server aggregation"""
    candidates: list[torch.Tensor] = []
    candidate_indices = []
    remaining_updates = attacker_weights
    all_indices = np.arange(len(attacker_weights))

    while len(remaining_updates) > 2 * num_attackers + 2:
        distance_rows = [
            torch.norm((remaining_updates - update), dim=1) ** 2
            for update in remaining_updates
        ]
        distances = torch.stack(distance_rows)
        distances, _ = torch.sort(distances, dim=1)
        scores = torch.sum(
            distances[:, : len(remaining_updates) - 2 - num_attackers], dim=1
        )
        indices = torch.argsort(scores)[: len(remaining_updates) - 2 - num_attackers]

        selected_index = int(indices[0].item())
        candidate_indices.append(all_indices[selected_index])
        all_indices = np.delete(all_indices, selected_index)
        candidates.append(remaining_updates[selected_index])
        remaining_updates = torch.cat(
            (
                remaining_updates[:selected_index],
                remaining_updates[selected_index + 1 :],
            ),
            0,
        )
        if not multi_k:
            break
    candidates_tensor = torch.stack(candidates)
    weights_avg = torch.mean(candidates_tensor, dim=0)
    return weights_avg, np.array(candidate_indices)


def fang_attack(
    baseline_weights,
    weights_received,
    deltas_received,
    num_attackers,
    benign_deltas,
    buffers,
):
    """
    Attack: Fang's attack on Krum, with full knowledge

    Unlike the other attacks, it also sees the updates of the benign clients. It
    poisons only parameters, because a poisoned variance of batch normalization could
    be negative. Statistics and counters still have to look honest, or Krum rejects
    the update: counters are the attacker's own, and statistics are those of the
    client that Krum would select.

    Reference:

    Fang et al., "Local Model Poisoning Attacks to Byzantine-Robust Federated Learning," in Proceedings of USENIX Security Symposium, 2020, Section 3.2.

    https://arxiv.org/pdf/1911.11815.pdf
    """
    deltas = flatten_weights([*deltas_received, *benign_deltas])
    minimum = 2 * num_attackers + 2
    if len(deltas) <= minimum:
        logging.warning(
            "Fang attack skipped: it needs more than %d updates for %d attackers, "
            "but this round has %d.",
            minimum,
            num_attackers,
            len(deltas),
        )
        return weights_received

    entries = deltas_received[0]
    sizes = torch.tensor([delta.numel() for delta in entries.values()])
    is_parameter = torch.tensor([name not in buffers for name in entries])
    is_parameter = is_parameter.repeat_interleave(sizes).to(deltas.device)
    is_counter = torch.tensor([not d.is_floating_point() for d in entries.values()])
    is_counter = is_counter.repeat_interleave(sizes).to(deltas.device)

    # The change that Krum would select without the attack, and its direction
    honest, _ = multi_krum(deltas, num_attackers)
    direction = torch.sign(honest) * is_parameter
    lambda_value = compute_lambda(deltas[num_attackers:], is_parameter, num_attackers)

    # The other attackers support the first one from a distance of 0.01.
    support = torch.randn_like(deltas[:num_attackers]) * is_parameter
    support = 0.01 * F.normalize(support, dim=1)
    support[0] = 0
    # What does not depend on the strength
    statistics = honest * ~(is_parameter | is_counter)
    fixed = deltas[:num_attackers] * is_counter + statistics + support

    while lambda_value > 1e-5:
        deltas[:num_attackers] = fixed - lambda_value * direction
        if multi_krum(deltas, num_attackers)[1][0] < num_attackers:
            logging.info("Fang attack found the strength %.6f.", lambda_value)
            # Start from the global model, not from the attackers' own training.
            return [
                perform_model_poisoning(
                    [{name: baseline_weights[name].clone() for name in weights}], delta
                )[0]
                for weights, delta in zip(weights_received, deltas)
            ]
        lambda_value /= 2

    logging.warning("Fang attack skipped: it found no strength that Krum accepts.")
    return weights_received


registered_attacks = {
    "LIE": lie_attack,
    "Oblivion-lie": oblivion_lie_attack,
    "Min-Max": min_max_attack,
    "Oblivion-minmax": oblivion_min_max_attack,
    "Min-Sum": min_sum_attack,
    "Oblivion-minsum": oblivion_min_sum_attack,
    "Fang": fang_attack,
    "Lambda_attack": lambda_attack,
    "Gassian_attack": gassian_attack,
}
