"""
Simulation Monte Carlo — Validation statistique de la stratégie.

Mélange aléatoirement l'ordre des trades N fois pour estimer
la distribution des résultats possibles et la probabilité de ruine.
"""

import logging
from dataclasses import dataclass

import numpy as np

from . import metrics
from .config import MC_DEFAULTS

logger = logging.getLogger(__name__)


@dataclass
class MCResult:
    """Résultats de la simulation Monte Carlo."""

    n_simulations: int
    n_trades: int
    initial_balance: float

    # Percentiles equity finale
    p5_equity: float
    p25_equity: float
    p50_equity: float
    p75_equity: float
    p95_equity: float

    # Percentiles max drawdown (%)
    p5_max_dd: float    # pire cas
    p50_max_dd: float   # cas typique
    p95_max_dd: float   # meilleur cas

    # Probabilités
    probability_of_profit: float
    probability_of_ruin: float

    # Données brutes pour les graphiques
    all_final_equities: np.ndarray
    all_max_drawdowns: np.ndarray
    equity_percentile_curves: dict  # {5: array, 25: array, ...}
    original_equity_curve: np.ndarray


def run_monte_carlo(
    pnl: np.ndarray,
    n_simulations: int | None = None,
    initial_balance: float | None = None,
    ruin_threshold_pct: float | None = None,
    seed: int = 42,
) -> MCResult:
    """Lance la simulation Monte Carlo.

    Implémentation vectorisée : construit une matrice (n_sims × n_trades),
    mélange chaque ligne indépendamment, puis cumsum sur axis=1.
    10 000 simulations de 500 trades ≈ 0.5 seconde.

    Args:
        pnl: Tableau des P/L par cycle (ordre chronologique).
        n_simulations: Nombre de simulations (défaut: 10 000).
        initial_balance: Balance initiale (défaut: 1000 €).
        ruin_threshold_pct: Seuil de ruine en % de la balance (défaut: 50%).
        seed: Graine aléatoire pour la reproductibilité.

    Returns:
        MCResult avec tous les percentiles, probabilités et données brutes.
    """
    if n_simulations is None:
        n_simulations = MC_DEFAULTS["n_simulations"]
    if initial_balance is None:
        initial_balance = MC_DEFAULTS["initial_balance"]
    if ruin_threshold_pct is None:
        ruin_threshold_pct = MC_DEFAULTS["ruin_threshold_pct"]

    n_trades = len(pnl)
    ruin_level = initial_balance * (1.0 - ruin_threshold_pct / 100.0)

    logger.info(
        "Monte Carlo : %d simulations × %d trades...",
        n_simulations,
        n_trades,
    )

    rng = np.random.default_rng(seed)

    # Courbe d'equity originale (séquence réelle)
    original_equity = metrics.equity_curve_from_pnl(pnl, initial_balance)

    # Matrice : chaque ligne = copie du pnl
    matrix = np.tile(pnl, (n_simulations, 1))  # (n_sims, n_trades)

    # Mélanger chaque ligne indépendamment (vectorisé)
    shuffle_indices = np.argsort(rng.random(matrix.shape), axis=1)
    matrix = np.take_along_axis(matrix, shuffle_indices, axis=1)

    # Courbes d'equity pour toutes les simulations
    equity_matrix = initial_balance + np.cumsum(matrix, axis=1)

    # Equity finale de chaque simulation
    final_equities = equity_matrix[:, -1]

    # Max drawdown pour chaque simulation
    peaks = np.maximum.accumulate(equity_matrix, axis=1)
    drawdowns_pct = np.where(
        peaks > 0,
        (peaks - equity_matrix) / peaks * 100.0,
        0.0,
    )
    max_drawdowns = drawdowns_pct.max(axis=1)

    # Probabilités
    prob_profit = (final_equities > initial_balance).sum() / n_simulations * 100.0
    hit_ruin = (equity_matrix.min(axis=1) <= ruin_level).sum()
    prob_ruin = hit_ruin / n_simulations * 100.0

    # Courbes de percentiles (pour le fan chart)
    percentiles = {
        5: np.percentile(equity_matrix, 5, axis=0),
        25: np.percentile(equity_matrix, 25, axis=0),
        50: np.percentile(equity_matrix, 50, axis=0),
        75: np.percentile(equity_matrix, 75, axis=0),
        95: np.percentile(equity_matrix, 95, axis=0),
    }

    result = MCResult(
        n_simulations=n_simulations,
        n_trades=n_trades,
        initial_balance=initial_balance,
        p5_equity=float(np.percentile(final_equities, 5)),
        p25_equity=float(np.percentile(final_equities, 25)),
        p50_equity=float(np.percentile(final_equities, 50)),
        p75_equity=float(np.percentile(final_equities, 75)),
        p95_equity=float(np.percentile(final_equities, 95)),
        p5_max_dd=float(np.percentile(max_drawdowns, 95)),   # pire = P95 du DD
        p50_max_dd=float(np.percentile(max_drawdowns, 50)),
        p95_max_dd=float(np.percentile(max_drawdowns, 5)),   # meilleur = P5 du DD
        probability_of_profit=float(prob_profit),
        probability_of_ruin=float(prob_ruin),
        all_final_equities=final_equities,
        all_max_drawdowns=max_drawdowns,
        equity_percentile_curves=percentiles,
        original_equity_curve=original_equity,
    )

    logger.info("Monte Carlo terminé — P(profit)=%.1f%%", prob_profit)
    return result


def print_mc_report(result: MCResult) -> None:
    """Affiche le rapport Monte Carlo dans la console."""
    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  MONTE CARLO SIMULATION ({result.n_simulations:,} runs)")
    print(sep)

    print(f"\n  Trades analysés : {result.n_trades}")
    print(f"  Balance initiale : €{result.initial_balance:,.2f}")

    print("\n  Equity finale (percentiles) :")
    print(f"     5e  (pire cas)  : €{result.p5_equity:>10,.2f}")
    print(f"    25e              : €{result.p25_equity:>10,.2f}")
    print(f"    50e  (médiane)   : €{result.p50_equity:>10,.2f}")
    print(f"    75e              : €{result.p75_equity:>10,.2f}")
    print(f"    95e  (meilleur)  : €{result.p95_equity:>10,.2f}")

    print("\n  Max Drawdown (percentiles) :")
    print(f"    Pire cas   : {result.p5_max_dd:>6.1f}%")
    print(f"    Typique    : {result.p50_max_dd:>6.1f}%")
    print(f"    Meilleur   : {result.p95_max_dd:>6.1f}%")

    print(f"\n  Probabilité de profit : {result.probability_of_profit:.1f}%")
    print(f"  Probabilité de ruine  : {result.probability_of_ruin:.1f}%")

    # Évaluation
    if result.probability_of_profit >= 95:
        assessment = "STATISTIQUEMENT ROBUST"
    elif result.probability_of_profit >= 80:
        assessment = "ACCEPTABLE"
    else:
        assessment = "FRAGILE — Risque élevé"
    print(f"\n  Évaluation : {assessment}")
    print(sep)
