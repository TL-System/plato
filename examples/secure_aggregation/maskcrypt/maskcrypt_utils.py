"""
Utility functions for MaskCrypt.
"""

import pickle

import numpy as np

from plato.algorithms.private_state import private_state_path
from plato.utils import homo_enc


def update_est(client_id, data):
    """Update the exposed model weights that can be estimated by adversaries."""
    unencrypted_weights, _, indices = homo_enc.extract_encrypted_model(data)
    vector_size = len(unencrypted_weights) + len(indices)
    weights_vector = np.zeros(vector_size)

    unencrypted_indices = np.delete(range(vector_size), indices)
    weights_vector[unencrypted_indices] = unencrypted_weights

    est_filename = private_state_path("maskcrypt", client_id, "est")
    old_est = get_est(est_filename)
    new_est = weights_vector

    if old_est is not None:
        weights_vector[indices] = old_est[indices]

    with open(est_filename, "wb") as est_file:
        pickle.dump(new_est, est_file)


def get_est(filename):
    """Load the estimated model, return None if not exists."""
    try:
        with open(filename, "rb") as est_file:
            return pickle.load(est_file)
    except FileNotFoundError:
        return None
