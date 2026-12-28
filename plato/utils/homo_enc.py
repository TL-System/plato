"""
Utility functions for homomorphic encryption with TenSEAL.
"""

from __future__ import annotations

import os
import pickle
import zlib
from collections import OrderedDict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import tenseal as ts
import torch

_CONTEXT_DIR = Path(".ckks_context")


def create_ckks_contexts() -> None:
    """Provision one matching pair on a trusted host, without overwriting keys."""
    _CONTEXT_DIR.mkdir(mode=0o700)
    context = ts.context(
        ts.SCHEME_TYPE.CKKS,
        poly_modulus_degree=8192,
        coeff_mod_bit_sizes=[60, 40, 40, 60],
    )
    context.global_scale = 2**40
    for name, private in (("client", True), ("public", False)):
        path = _CONTEXT_DIR / name
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as output:
            output.write(context.serialize(save_secret_key=private))


def get_ckks_context(*, private: bool = False) -> ts.Context:
    """Load an existing context. Only client decryption needs the secret key."""
    path = _CONTEXT_DIR / ("client" if private else "public")
    try:
        data = path.read_bytes()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing CKKS context {path}. Provision the matching files from "
            "a single trusted setup (python -m plato.utils.homo_enc)."
        ) from exc
    context = ts.context_from(data)
    if context.has_secret_key() != private:
        raise ValueError(f"Incorrect CKKS key type for {path}.")
    return context


def encrypt_weights(
    plain_weights,
    serialize=True,
    context=None,
    indices=None,
):
    """Flatten the model weights and encrypt the selected ones."""
    assert context is not None

    # Step 1: flatten all weight tensors to a vector
    weights_vector = np.array([])
    for weight in plain_weights.values():
        weights_vector = np.append(weights_vector, weight)

    # Step 2: set up the indices for encrypted weights
    if indices is None:
        encrypt_indices = np.arange(len(weights_vector)).tolist()
    else:
        encrypt_indices = sorted(indices)
    _validate_indices(encrypt_indices, len(weights_vector))

    # Step 3: separate weights into encrypted and unencrypted ones
    unencrypted_weights = np.delete(weights_vector, encrypt_indices)
    weights_to_enc = weights_vector[encrypt_indices]

    if len(weights_to_enc) == 0:
        encrypted_weights = None
    else:
        encrypted_weights = _encrypt(weights_to_enc, context, serialize)

    # Finish by wrapping up the information
    output = wrap_encrypted_model(
        unencrypted_weights, encrypted_weights, encrypt_indices
    )

    return output


def _encrypt(data_vector, context, serialize=True):
    if serialize:
        return ts.ckks_vector(context, data_vector).serialize()
    else:
        return ts.ckks_vector(context, data_vector)


def deserialize_weights(
    serialized_weights: Mapping[str, Any], context: ts.Context
) -> OrderedDict:
    """Deserialize the encrypted weights (not decrypted yet)."""
    deserialized_weights = OrderedDict()
    for name, weight in serialized_weights.items():
        if name == "encrypted_weights" and weight is not None:
            deser_weights_vector = ts.lazy_ckks_vector_from(weight)
            deser_weights_vector.link_context(context)
            deserialized_weights[name] = deser_weights_vector
        else:
            deserialized_weights[name] = weight

    return deserialized_weights


def decrypt_weights(
    data: Mapping[str, Any],
    weight_shapes: Mapping[str, Any] | None = None,
    para_nums: Mapping[str, int] | None = None,
) -> OrderedDict:
    """Decrypt the vector and restore model weights according to the shapes."""
    if weight_shapes is None or para_nums is None:
        raise ValueError("weight_shapes and para_nums must be provided for decryption.")

    vector_length = []
    for para_num in para_nums.values():
        vector_length.append(para_num)

    # Step 1: decrypt the encrypted weights
    plaintext_weights_vector = None
    unencrypted_weights, encrypted_weights, indices = extract_encrypted_model(data)
    expected_length = sum(para_nums.values())
    validate_encrypted_model(data, expected_length)

    if len(indices) != 0:
        decrypted_vector = np.array(encrypted_weights.decrypt())

        vector_size = len(unencrypted_weights) + len(indices)
        plaintext_weights_vector = np.zeros(vector_size)
        plaintext_weights_vector[indices] = decrypted_vector

        unencrypted_indices = np.delete(range(vector_size), indices)
        plaintext_weights_vector[unencrypted_indices] = unencrypted_weights
    else:
        plaintext_weights_vector = unencrypted_weights

    # Step 2: rebuild the original weight vector
    decrypted_weights = OrderedDict()
    plaintext_weights_vector = np.split(
        plaintext_weights_vector, np.cumsum(vector_length)
    )[:-1]
    weight_index = 0

    for name, shape in weight_shapes.items():
        decrypted_weights[name] = plaintext_weights_vector[weight_index].reshape(shape)
        try:
            decrypted_weights[name] = torch.from_numpy(decrypted_weights[name])
        except Exception:
            # PyTorch does not exist, just return numpy array and handle it somewhere else.
            decrypted_weights[name] = decrypted_weights[name]
        weight_index = weight_index + 1

    return decrypted_weights


def _validate_indices(indices, vector_size: int) -> None:
    if any(
        not isinstance(idx, (int, np.integer)) or not 0 <= idx < vector_size
        for idx in indices
    ) or len(indices) != len(set(indices)):
        raise ValueError(
            "HE mask indices must be unique integers within the model size."
        )


def validate_encrypted_model(data: Mapping[str, Any], vector_size: int) -> None:
    """Validate the hybrid model layout before arithmetic or reconstruction."""
    unencrypted, encrypted, indices = extract_encrypted_model(data)
    _validate_indices(indices, vector_size)
    plain = np.asarray(unencrypted)
    if plain.ndim != 1 or len(plain) + len(indices) != vector_size:
        raise ValueError("HE plaintext/mask length does not match the model size.")
    if not np.isfinite(plain).all():
        raise ValueError("HE plaintext must be finite.")
    if bool(indices) != (encrypted is not None):
        raise ValueError("HE encrypted vector and mask must be present together.")
    if encrypted is not None and not isinstance(encrypted, bytes):
        if encrypted.size() != len(indices):
            raise ValueError("HE encrypted vector length does not match the mask.")


def wrap_encrypted_model(unencrypted_weights, encrypted_weights, indices):
    """Wrap up the encrypted model in a dict as the message between server and client."""
    message = {
        "unencrypted_weights": unencrypted_weights,
        "encrypted_weights": encrypted_weights,
        "indices": indices,
    }

    return message


def extract_encrypted_model(data):
    """Extract infromation from the message of encrytped model"""
    unencrypted_weights = data["unencrypted_weights"]
    encrypted_weights = data["encrypted_weights"]
    indices = data["indices"]

    return unencrypted_weights, encrypted_weights, indices


def indices_to_bitmap(indices):
    """Turn a list of indices into a bitmap."""
    if indices == []:
        # In case of empty list
        return indices
    bit_array = np.zeros(np.max(indices) + 1, dtype=np.int8)
    bit_array[indices] = 1
    bitmap = np.packbits(bit_array)

    # Compress the bitmap before sending it out
    compressed_bitmap = zlib.compress(pickle.dumps(bitmap))

    return compressed_bitmap


def bitmap_to_indices(bitmap):
    """Translate a bitmap back to a list of indices."""
    if bitmap == []:
        # In case of empty list
        return bitmap

    decompressed_bitmap = pickle.loads(zlib.decompress(bitmap))
    bit_array = np.unpackbits(decompressed_bitmap)
    indices = np.where(bit_array == 1)[0].tolist()

    return indices


if __name__ == "__main__":
    try:
        create_ckks_contexts()
    except FileExistsError:
        raise SystemExit(
            f"Remove the existing {_CONTEXT_DIR} directory before generating "
            "a new key pair."
        ) from None
