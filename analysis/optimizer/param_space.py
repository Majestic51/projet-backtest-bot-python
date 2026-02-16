"""
Espace de parametres pour l'optimisation genetique.

Chaque parametre a un range [min, max, step] et un type (int/float).
Les parametres FIXES sont derives de BACKTEST_PARAMS (source unique de verite).
"""

import itertools
import random

import numpy as np

from ..config import BACKTEST_PARAMS

# ---------------------------------------------------------------------------
# Parametres a optimiser avec leurs ranges
# Format: "nom_param": (min, max, step, type)
# ---------------------------------------------------------------------------
PARAM_SPACE = {
    # -- Grille --
    "max_grid_levels": (3, 7, 1, int),
    "lot_multiplier": (1.1, 1.6, 0.1, float),
    "base_lot": (0.01, 0.03, 0.01, float),

    # -- Spacing --
    "k_spacing_mult": (0.8, 1.5, 0.1, float),
    "min_spacing_pips": (10, 25, 5, int),

    # -- Virtual TP --
    "tp_base_mult": (0.3, 1.0, 0.1, float),
    "tp_level_bonus": (0.02, 0.10, 0.02, float),
    "min_tp_pips": (5, 20, 5, int),

    # -- RSI --
    "rsi_oversold": (20, 35, 5, int),
    "rsi_overbought": (65, 80, 5, int),

    # -- Session --
    "session_start_hour": (6, 9, 1, int),
    "session_end_hour": (17, 21, 1, int),

    # -- Risk --
    "max_drawdown_pct": (15, 30, 5, float),
    "daily_max_loss_pct": (5, 15, 5, float),
    "volatility_lock_ratio": (2.0, 3.5, 0.5, float),
}

# ---------------------------------------------------------------------------
# Parametres FIXES — derives de BACKTEST_PARAMS (ne pas optimiser)
# Source unique de verite : analysis.config.BACKTEST_PARAMS
# ---------------------------------------------------------------------------
_FIXED_PARAM_NAMES = {
    "commission_per_lot",
    "use_dynamic_spread",
    "use_swap",
    "assumed_leverage",
    "initial_balance",
    "slippage_mean_points",
    "slippage_max_points",
    "slippage_news_max_points",
    "random_seed",
    "spread_points",
    "atr_period",
    "trv_period",
    "trv_trim_pct",
    "rsi_period",
    "ema_fast",
    "ema_slow",
    "tp_level_bonus_cap",
    "max_exposure_pct",
    "max_global_exposure_pct",
    "kill_cooldown_bars",
    "swap_triple_day",
}

FIXED_PARAMS = {k: v for k, v in BACKTEST_PARAMS.items() if k in _FIXED_PARAM_NAMES}


# ---------------------------------------------------------------------------
# Generation de parametres
# ---------------------------------------------------------------------------

def _snap_value(value: float, pmin: float, pmax: float,
                step: float, ptype: type) -> int | float:
    """Arrondit une valeur au step le plus proche dans [pmin, pmax]."""
    n_steps = round((value - pmin) / step)
    snapped = pmin + n_steps * step
    snapped = max(pmin, min(pmax, snapped))
    if ptype == int:
        return int(round(snapped))
    return round(float(snapped), 4)


def random_individual(param_space: dict | None = None) -> dict:
    """Genere un individu aleatoire pour l'algorithme genetique."""
    if param_space is None:
        param_space = PARAM_SPACE
    params: dict = {}
    for name, (pmin, pmax, step, ptype) in param_space.items():
        n_steps = int(round((pmax - pmin) / step))
        value = pmin + random.randint(0, n_steps) * step
        params[name] = _snap_value(value, pmin, pmax, step, ptype)
    params.update(FIXED_PARAMS)
    return params


def generate_param_grid(param_space: dict | None = None) -> list[dict]:
    """Genere toutes les combinaisons possibles (recherche exhaustive).

    Returns:
        Liste de dicts, chaque dict est un jeu de parametres complet.
    """
    if param_space is None:
        param_space = PARAM_SPACE

    param_names = list(param_space.keys())
    param_ranges: list[list] = []

    for name in param_names:
        pmin, pmax, step, ptype = param_space[name]
        if ptype == int:
            values = list(range(int(pmin), int(pmax) + 1, int(step)))
        else:
            values = list(np.arange(pmin, pmax + step / 2, step))
            values = [round(v, 4) for v in values]
        param_ranges.append(values)

    all_combos = []
    for combo in itertools.product(*param_ranges):
        params = dict(zip(param_names, combo))
        params.update(FIXED_PARAMS)
        all_combos.append(params)

    return all_combos


def param_grid_size(param_space: dict | None = None) -> int:
    """Retourne le nombre total de combinaisons sans les generer."""
    if param_space is None:
        param_space = PARAM_SPACE
    total = 1
    for _name, (pmin, pmax, step, ptype) in param_space.items():
        if ptype == int:
            n = len(range(int(pmin), int(pmax) + 1, int(step)))
        else:
            n = len(np.arange(pmin, pmax + step / 2, step))
        total *= n
    return total
