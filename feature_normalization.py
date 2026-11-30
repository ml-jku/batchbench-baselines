"""Feature-space normalization shared by training and submissions."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import harmonypy
import numpy as np
import pandas as pd


def _metadata_key(
    row: Mapping[str, Any] | tuple[Any, Any, Any],
    index: int,
    columns: tuple[str, ...],
) -> tuple[Any, ...]:
    if isinstance(row, Mapping):
        try:
            return tuple(row[column] for column in columns)
        except KeyError as error:
            raise KeyError(
                f"Metadata row {index} has no {error.args[0]!r} field."
            ) from error
    if isinstance(row, tuple) and len(row) == 3:
        positions = {"Metadata_Source": 0, "Metadata_Batch": 1,
                     "Metadata_Plate": 2}
        return tuple(row[positions[column]] for column in columns)
    raise TypeError(
        "Each metadata row must be a mapping or a "
        "(source_id, batch_id, plate_id) tuple."
    )


def metadata_batch_values(
    metadata: Sequence[Mapping[str, Any] | tuple[Any, Any, Any]],
) -> list[Any]:
    """Return experimental batch values without the source component."""
    columns = ("Metadata_Batch",)
    return [
        _metadata_key(row, index, columns)[0]
        for index, row in enumerate(metadata)
    ]


def metadata_plate_group_ids(
    metadata: Sequence[Mapping[str, Any] | tuple[Any, Any, Any]],
) -> np.ndarray:
    """Encode composite (source, batch, plate) keys in appearance order."""
    value_to_id: dict[tuple[Any, Any, Any], int] = {}
    group_ids = np.empty(len(metadata), dtype=np.int64)
    columns = ("Metadata_Source", "Metadata_Batch", "Metadata_Plate")

    for index, row in enumerate(metadata):
        key = _metadata_key(row, index, columns)
        try:
            group_ids[index] = value_to_id.setdefault(key, len(value_to_id))
        except TypeError as error:
            raise TypeError("Metadata plate keys must be hashable.") from error

    return group_ids


def mad_normalize_by_group(
    features: np.ndarray,
    group_ids: np.ndarray,
    *,
    epsilon: float = 1e-6,
    output: np.ndarray | None = None,
) -> np.ndarray:
    """Featurewise median/MAD normalization independently within each group."""
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D; got shape {features.shape}.")
    group_ids = np.asarray(group_ids)
    if group_ids.ndim != 1 or len(group_ids) != len(features):
        raise ValueError("group_ids must contain one value per feature row.")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive.")
    if output is None:
        output = np.empty(features.shape, dtype=np.float32)
    if output.shape != features.shape:
        raise ValueError("output and features must have equal shapes.")
    if not np.issubdtype(output.dtype, np.floating):
        raise TypeError("output must have a floating-point dtype.")

    for group_id in np.unique(group_ids):
        indices = np.flatnonzero(group_ids == group_id)
        values = np.asarray(features[indices], dtype=np.float32)
        median = np.median(values, axis=0)
        scale = np.median(np.abs(values - median), axis=0)
        scale[scale <= epsilon] = 1.0
        output[indices] = (values - median) / scale

    return output



def harmony_correct_experimental_batch(
    features: np.ndarray,
    metadata: Sequence[Mapping[str, Any] | tuple[Any, Any, Any]],
    *,
    random_state: int = 42,
    output: np.ndarray | None = None,
) -> np.ndarray:
    """Correct experimental-batch effects with HarmonyPy 0.0.9."""
    if features.ndim != 2 or len(features) != len(metadata):
        raise ValueError("features must be 2-D with one row per metadata row.")
    if output is None:
        output = np.empty(features.shape, dtype=np.float32)
    if output.shape != features.shape:
        raise ValueError("output and features must have equal shapes.")
    values = np.asarray(features)
    if not np.isfinite(values).all():
        raise ValueError("Harmony input contains non-finite values.")
    # HarmonyPy 0.0.9 divides each sample by its maximum during cluster
    # initialization. Whole-plate MAD can produce exactly zero vectors for
    # singleton/constant plates, so leave those uninformative rows unchanged.
    nonzero = np.max(np.abs(values), axis=1) > 0
    output[~nonzero] = values[~nonzero]
    if not nonzero.any():
        return output
    batch_values = np.asarray(metadata_batch_values(metadata), dtype=object)

    harmony_metadata = pd.DataFrame(
        {"experimental_batch": batch_values[nonzero]}
    )
    if harmony_metadata["experimental_batch"].nunique() < 2:
        output[nonzero] = values[nonzero]
        return output
    result = harmonypy.run_harmony(
        values[nonzero],
        harmony_metadata,
        "experimental_batch",
        random_state=random_state,
        verbose=False,
    )
    corrected = np.asarray(result.Z_corr)
    expected_shape = values[nonzero].shape
    if corrected.shape == expected_shape[::-1]:
        corrected = corrected.T
    if corrected.shape != expected_shape:
        raise RuntimeError(
            f"Harmony returned shape {corrected.shape}; expected "
            f"{expected_shape} or {expected_shape[::-1]}."
        )
    output[nonzero] = corrected
    return output
