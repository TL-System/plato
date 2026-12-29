import logging
import os
import pickle
from typing import cast

import numpy as np
import torch
import torch.nn.functional as F
from aggregations import flatten_weight, flatten_weights
from detector_state import state_path
from sklearn.cluster import KMeans

from plato.config import Config

WINDOW_SIZE = 10


def get():
    detector_type = (
        Config().server.detector_type
        if hasattr(Config().server, "detector_type")
        else None
    )

    if detector_type is None:
        logging.info("No defence is applied.")
        return None

    if detector_type in registered_detectors:
        registered_defence = registered_detectors[detector_type]
        logging.info("Server applies %s.", detector_type)
        return registered_defence

    raise ValueError(f"No such defence: {detector_type}")


def lbfgs(steps: list[torch.Tensor]) -> torch.Tensor:
    """Project the current global step using FLDetector's Algorithm 1."""
    # Plato adds the aggregate update to the global model. Consecutive
    # model steps therefore also give us the changes in aggregate updates.
    history = torch.stack(steps)
    v = history[-1]
    s = history[:-1]
    y = history.diff(dim=0)
    # A constant model or update supplies no curvature information.
    usable = (s * y).sum(dim=1) != 0
    if not usable.any():
        return torch.zeros_like(v)
    s, y = s[usable], y[usable]
    products = s @ y.T
    sigma = products[-1, -1] / (s[-1] @ s[-1])

    # Compact BFGS form. Only the small history matrix needs a solve.
    lower = products.tril(-1)
    diagonal = products.diagonal().diag()
    matrix = torch.cat(
        (
            torch.cat((sigma * (s @ s.T), lower), dim=1),
            torch.cat((lower.T, -diagonal), dim=1),
        )
    )
    basis = torch.cat((sigma * s, y))
    coefficients = torch.linalg.lstsq(matrix, basis @ v).solution
    return sigma * v - basis.T @ coefficients


def gap_statistics(score: np.ndarray) -> bool:
    """Check whether one cluster suffices using FLDetector's Algorithm 2."""
    if len(score) <= 2 or np.ptp(score) == 0:
        return False

    # Only the comparison between one and two clusters affects detection.
    score = (score - score.min()) / np.ptp(score)
    nrefs = 20
    rng = np.random.default_rng(getattr(Config().server, "random_seed", 1))
    references = rng.uniform(size=(nrefs, len(score)))
    gaps = []
    for k in (1, 2):
        dispersions = [
            KMeans(n_clusters=k, random_state=0, n_init=10)
            .fit(sample.reshape(-1, 1))
            .inertia_
            for sample in (score, *references)
        ]
        if dispersions[0] == 0:
            return k == 2
        logs = np.log(dispersions)
        gaps.append(logs[1:].mean() - logs[0])
    error = np.sqrt(1 + 1 / nrefs) * logs[1:].std()
    return bool(gaps[0] < gaps[1] - error)


def detection(score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the positions in the high and low scoring clusters."""
    estimator = KMeans(n_clusters=2, random_state=0, n_init=10)
    labels = estimator.fit_predict(score.reshape(-1, 1))
    high = np.argmax(estimator.cluster_centers_)
    return np.flatnonzero(labels == high), np.flatnonzero(labels != high)


def detection_cos(score):
    estimator = KMeans(n_clusters=3)
    estimator.fit(score.reshape(-1, 1))
    labels = estimator.labels_
    if labels is None:
        raise RuntimeError("KMeans labels are unavailable.")
    label_array = cast(np.ndarray, labels)
    # Print the members in each cluster
    for cluster in np.unique(label_array):
        cluster_members = score[label_array == cluster]
        logging.info(f"Cluster {cluster + 1} members: %s", cluster_members)
    if (np.mean(score[label_array == 0]) > np.mean(score[label_array == 1])) and (
        np.mean(score[label_array == 0]) > np.mean(score[label_array == 2])
    ):
        # cluster with larger value is attacker
        clean_ids = np.concatenate(
            (np.where(label_array == 1)[0], np.where(label_array == 2)[0])
        )
        malicious_ids = np.where(label_array == 0)[0]
    elif (np.mean(score[label_array == 1]) > np.mean(score[label_array == 0])) and (
        np.mean(score[label_array == 1]) > np.mean(score[label_array == 2])
    ):
        clean_ids = np.concatenate(
            (np.where(label_array == 0)[0], np.where(label_array == 2)[0])
        )
        malicious_ids = np.where(label_array == 1)[0]
    else:
        clean_ids = np.concatenate(
            (np.where(label_array == 1)[0], np.where(label_array == 0)[0])
        )
        malicious_ids = np.where(label_array == 2)[0]

    return malicious_ids, clean_ids


def pre_data_for_visualization(deltas_attacked, received_staleness):
    # saved received local deltas for round x
    # logging.info(f"starting preparing data for visualization")
    flattened_deltas_attacked = flatten_weights(deltas_attacked)
    # list to torch tensor
    received_staleness = torch.tensor(received_staleness)

    model_path = Config().params["model_path"]
    try:
        if not os.path.exists(model_path):
            os.makedirs(model_path)
    except FileExistsError:
        pass

    try:
        items = os.listdir(model_path)
        file_count = sum(
            1 for item in items if os.path.isfile(os.path.join(model_path, item))
        )
    except OSError:
        file_count = 0

    round_name = str(file_count + 1)
    file_path = os.path.join(model_path, f"{round_name}.pkl")

    # logging.info(f"saving reveived deltas...")
    with open(file_path, "wb") as file:
        pickle.dump(flattened_deltas_attacked, file)
        pickle.dump(received_staleness, file)

    logging.info(
        "[Server #%d] Model saved to %s at round %s.",
        os.getpid(),
        file_path,
        round_name,
    )


def async_filter(
    baseline_weights,
    weights_attacked,
    deltas_attacked,
    received_ids,
    received_staleness,
    current_round=None,
):
    # first group clients based on their staleness
    staleness_bound = Config().server.staleness_bound
    flattened_weights_attacked = flatten_weights(weights_attacked)

    if len(flattened_weights_attacked) == 0:
        return [], list(weights_attacked)

    # only for visualization
    # pre_data_for_visualization(deltas_attacked, received_staleness)

    file_path = state_path("async_filter")
    if os.path.exists(file_path):
        logging.info(f"loading parameters from file.")
        with open(file_path, "rb") as file:
            global_weights_record = pickle.load(file)
            global_num_record = pickle.load(file)
    else:
        global_weights_record = []
        global_num_record = []

    reference_weight = flattened_weights_attacked[0]
    weight_groups = {i: [] for i in range(max(received_staleness) + 1)}
    id_groups = {i: [] for i in weight_groups}
    for i, (staleness, weights) in enumerate(
        zip(received_staleness, flattened_weights_attacked)
    ):
        weight_groups[staleness].append(weights)
        id_groups[staleness].append(i)

    # calcuate cos_similarity within a group and identify statistical outliers
    all_mali_ids = []
    avg_current = torch.zeros_like(reference_weight)
    num_current = 0
    for staleness, weights in weight_groups.items():
        if len(weights) >= 3:
            weights = torch.stack(weights)
            # find out avg at the same round
            if staleness == 0:
                avg = torch.mean(weights, dim=0) + 1e-10
                avg_current = avg
                num_current = len(weight_groups[0])
            else:
                avg = (
                    global_weights_record[-1 * staleness]
                    * global_num_record[-1 * staleness]
                    + torch.mean(weights, dim=0) * len(weight_groups[staleness])
                ) / (global_num_record[-1 * staleness] + len(weight_groups[staleness]))
                # update record
                global_weights_record[-1 * staleness] = avg
                global_num_record[-1 * staleness] += len(weight_groups[staleness])

            similarity = F.cosine_similarity(weights, avg).numpy()
            logging.info(f"Group %d cosine similarity: %s", staleness, similarity)
            # whether or not to normalization is a question

            distance = torch.norm((avg - weights), dim=1).numpy()

            distance = distance / np.sum(distance)  # normalization

            logging.info("applying 3 clustering for comparison")
            malicious_ids2, clean_ids = detection_cos(distance)

            malicious_ids = malicious_ids2

            malicious_ids = [id_groups[staleness][id] for id in malicious_ids.tolist()]
            logging.info(f"malicious in this group: %s", malicious_ids)
            all_mali_ids.extend(malicious_ids)

    # save into local file
    global_weights_record.append(avg_current)
    global_num_record.append(num_current)
    with open(file_path, "wb") as file:
        pickle.dump(global_weights_record, file)
        pickle.dump(global_num_record, file)

    # remove suspecious weights
    clean_weights = []
    for i, weight in enumerate(weights_attacked):
        if i not in all_mali_ids:
            clean_weights.append(weight)

    return all_mali_ids, clean_weights


def fl_detector(
    baseline_weights,
    weights_attacked,
    deltas_attacked,
    received_ids,
    received_staleness,
    current_round=None,
):
    """Score each client's prediction error over the last ten rounds."""
    file_path = state_path("fl_detector")
    previous = None
    if os.path.exists(file_path):
        with open(file_path, "rb") as file:
            saved_round, before, after = pickle.load(file)
        # The server can stop after filtering but before saving the round.
        repeated = current_round is not None and current_round == saved_round
        previous = before if repeated else after

    # Predictions and errors stay in client ID order across rounds. Only the
    # positions returned to the server use this round's arrival order.
    order = np.argsort(received_ids)
    clients = [received_ids[i] for i in order]
    weights = flatten_weight(baseline_weights)
    updates = flatten_weights(deltas_attacked)[order]
    steps, errors = [], []
    malicious_ids = []
    if previous is not None and clients == previous[0]:
        _, last_weights, last_updates, steps, errors = previous
        steps = steps + [weights - last_weights]
        if len(steps) >= 2:
            prediction = last_updates + lbfgs(steps)
            distances = torch.linalg.vector_norm(updates - prediction, dim=1)
            normalized = F.normalize(distances, p=1, dim=0).numpy()
            errors = (errors + [normalized])[-WINDOW_SIZE:]
    if len(errors) == WINDOW_SIZE:
        scores = np.mean(errors, axis=0)
        if gap_statistics(scores):
            suspicious, _ = detection(scores)
            malicious_ids = order[suspicious].tolist()

    history = (clients, weights, updates, steps[-WINDOW_SIZE:], errors)
    with open(file_path, "wb") as file:
        pickle.dump((current_round, previous, history), file)

    logging.info("malicious_ids: %s", malicious_ids)
    rejected = set(malicious_ids)
    return malicious_ids, [
        weight for i, weight in enumerate(weights_attacked) if i not in rejected
    ]


registered_detectors = {
    "FLDetector": fl_detector,
    "AsyncFilter": async_filter,
}
