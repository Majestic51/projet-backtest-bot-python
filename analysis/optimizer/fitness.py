"""
Fonctions de fitness pour l'optimiseur genetique.

La fitness composite est recommandee : elle maximise le rendement
ajuste au risque tout en penalisant le drawdown et le sous-trading.
"""

from __future__ import annotations

import numpy as np

from ..metrics import (
    equity_curve_from_pnl,
    expectancy,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    total_return_pct,
    win_rate,
)

# Importation TYPE_CHECKING pour eviter les imports circulaires
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..backtester import BacktestResult


def fitness_composite(result: BacktestResult, config: dict | None = None) -> float:
    """Fitness composite qui maximise le rendement ajuste au risque.

    Score = Sortino * dd_penalty * activity * robustness * return_factor

    Un score negatif = strategie non viable.
    """
    if config is None:
        config = {}

    if result.cycles.empty or len(result.cycles) < 5:
        return -1000.0

    pnl = result.cycles["net_profit"].values
    equity = result.equity_curve
    initial_balance = result.parameters.get("initial_balance", 1000.0)

    # Metriques de base
    sort_r = sortino_ratio(pnl)
    if np.isinf(sort_r):
        sort_r = 5.0
    pf = profit_factor(pnl)
    if np.isinf(pf):
        pf = 10.0
    wr = win_rate(pnl)
    dd_abs, dd_pct = max_drawdown(equity)
    net_ret = total_return_pct(pnl, initial_balance)
    n_cycles = len(pnl)
    expect = expectancy(pnl)

    # Score Sortino (composante principale, cap a 5)
    sortino_score = min(max(sort_r, -5.0), 5.0)

    # Penalite drawdown
    dd_threshold = config.get("dd_threshold", 25.0)
    dd_penalty_factor = config.get("dd_penalty_factor", 0.02)
    dd_penalty = max(0.0, 1.0 - max(0.0, dd_pct - dd_threshold) * dd_penalty_factor)

    # Bonus d'activite (au moins 30 cycles)
    min_cycles = config.get("min_cycles", 30)
    if n_cycles < min_cycles:
        activity = n_cycles / min_cycles
    else:
        activity = 1.0 + 0.1 * min((n_cycles - min_cycles) / min_cycles, 1.0)

    # Bonus robustesse
    robustness = 1.0
    if pf < 1.0:
        robustness *= 0.5
    elif pf > 2.0:
        robustness *= 1.1
    if wr < 60:
        robustness *= 0.8
    if expect < 0:
        robustness *= 0.3

    # Penalite concentration : si trop peu de paires tradent
    if not result.cycles.empty and "symbol" in result.cycles.columns:
        n_symbols = result.cycles["symbol"].nunique()
        if n_symbols < 2:
            robustness *= 0.6
        elif n_symbols < 3:
            robustness *= 0.85

    # Net return factor
    if net_ret > 0:
        return_factor = 1.0 + net_ret / 100.0
    else:
        return_factor = max(0.1, 1.0 + net_ret / 50.0)

    score = sortino_score * dd_penalty * activity * robustness * return_factor
    return round(score, 4)


def fitness_profit_factor(result: BacktestResult, config: dict | None = None) -> float:
    """Fitness simple basee sur le Profit Factor (comme MT5 mode PF)."""
    if result.cycles.empty:
        return 0.0
    pnl = result.cycles["net_profit"].values
    pf = profit_factor(pnl)
    return min(pf, 10.0) if not np.isinf(pf) else 10.0


def fitness_max_profit(result: BacktestResult, config: dict | None = None) -> float:
    """Fitness simple basee sur le profit net (comme MT5 mode Balance)."""
    if result.cycles.empty:
        return -10000.0
    return float(result.cycles["net_profit"].sum())


def fitness_sharpe(result: BacktestResult, config: dict | None = None) -> float:
    """Fitness basee sur le Sharpe ratio."""
    if result.cycles.empty:
        return -10.0
    pnl = result.cycles["net_profit"].values
    return sharpe_ratio(pnl)


# Registry des fonctions de fitness
FITNESS_FUNCTIONS = {
    "composite": fitness_composite,
    "profit_factor": fitness_profit_factor,
    "max_profit": fitness_max_profit,
    "sharpe": fitness_sharpe,
}
