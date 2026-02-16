"""
Timeline unifiee multi-paires et alignement H1/M15.
"""

import numpy as np


def _align_h1_to_m15(h1_times: np.ndarray, m15_times: np.ndarray,
                     h1_values: np.ndarray) -> np.ndarray:
    """Aligne les valeurs H1 sur les barres M15 (forward fill)."""
    result = np.full(len(m15_times), np.nan)
    h1_idx = 0
    for i, t in enumerate(m15_times):
        while h1_idx < len(h1_times) - 1 and h1_times[h1_idx + 1] <= t:
            h1_idx += 1
        if h1_times[h1_idx] <= t:
            result[i] = h1_values[h1_idx]
    return result


def _build_unified_timeline(all_data: dict) -> np.ndarray:
    """Construit un array de timestamps uniques tries (union de toutes les paires)."""
    all_times: set[int] = set()
    for sym_data in all_data.values():
        all_times.update(sym_data["m15"]["time"].tolist())
    return np.array(sorted(all_times))


def _build_time_index(m15_data: np.ndarray, unified_times: np.ndarray) -> np.ndarray:
    """Pour chaque timestamp unifie, retourne l'index local ou -1."""
    time_to_idx = {}
    for i in range(len(m15_data["time"])):
        time_to_idx[m15_data["time"][i]] = i
    return np.array([time_to_idx.get(t, -1) for t in unified_times])
