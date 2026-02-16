"""
Walk-Forward Analysis (WFA).

Decoupe la periode en fenetres IS/OOS glissantes, optimise sur IS,
teste sur OOS, et concatene les resultats OOS pour evaluer la robustesse.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from ..backtester import BacktestResult, run_backtest
from ..config import BACKTEST_PARAMS, WFA_DEFAULTS
from ..data_provider import CachedDataProvider, DataProvider, ParquetDataProvider
from ..metrics import (
    equity_curve_from_pnl,
    max_drawdown,
    profit_factor,
    sharpe_ratio,
    sortino_ratio,
    total_return_pct,
    win_rate,
)
from .fitness import FITNESS_FUNCTIONS, fitness_composite
from .genetic import run_genetic_optimization

logger = logging.getLogger(__name__)


@dataclass
class WFAWindow:
    """Resultat d'une fenetre IS/OOS."""
    window_id: int
    is_start: datetime
    is_end: datetime
    oos_start: datetime
    oos_end: datetime
    best_params: dict
    is_fitness: float
    oos_fitness: float
    oos_result: BacktestResult | None = None
    oos_metrics: dict = field(default_factory=dict)


@dataclass
class WFAResult:
    """Resultat complet de la Walk-Forward Analysis."""
    windows: list[WFAWindow]
    oos_equity_curve: np.ndarray | None = None
    oos_cycles: pd.DataFrame | None = None
    summary: dict = field(default_factory=dict)


def run_wfa(
    symbols: list[str],
    date_from: datetime,
    date_to: datetime,
    data_provider: DataProvider | None = None,
    *,
    is_months: int = 6,
    oos_months: int = 3,
    step_months: int | None = None,
    ga_population: int = 30,
    ga_generations: int = 20,
    fitness_name: str = "composite",
    fitness_config: dict | None = None,
    n_workers: int = 1,
    data_dir: str = "./data",
) -> WFAResult:
    """Lance la Walk-Forward Analysis.

    Args:
        symbols: Paires a analyser.
        date_from: Debut de la periode totale.
        date_to: Fin de la periode totale.
        data_provider: DataProvider (si None, auto-detect Parquet).
        is_months: Duree de la fenetre In-Sample (mois).
        oos_months: Duree de la fenetre Out-of-Sample (mois).
        step_months: Pas d'avancement (defaut = oos_months).
        ga_population: Taille de la population GA par fenetre.
        ga_generations: Generations GA par fenetre.
        fitness_name: Fonction de fitness.
        fitness_config: Config fitness.
        n_workers: Workers paralleles pour le GA.
        data_dir: Chemin donnees Parquet.

    Returns:
        WFAResult avec les metriques OOS concatenees.
    """
    if step_months is None:
        step_months = oos_months

    if data_provider is None:
        data_provider = CachedDataProvider(ParquetDataProvider(data_dir))

    # Construire les fenetres
    windows: list[WFAWindow] = []
    window_id = 0
    is_start = date_from

    while True:
        is_end = is_start + relativedelta(months=is_months)
        oos_start = is_end
        oos_end = oos_start + relativedelta(months=oos_months)

        if oos_end > date_to:
            break

        logger.info(
            "WFA fenetre %d: IS=[%s -> %s], OOS=[%s -> %s]",
            window_id,
            is_start.strftime("%Y-%m-%d"), is_end.strftime("%Y-%m-%d"),
            oos_start.strftime("%Y-%m-%d"), oos_end.strftime("%Y-%m-%d"),
        )

        # Optimiser sur IS
        ga_result = run_genetic_optimization(
            symbols=symbols,
            date_from=is_start,
            date_to=is_end,
            data_provider=data_provider,
            population_size=ga_population,
            generations=ga_generations,
            fitness_name=fitness_name,
            fitness_config=fitness_config,
            n_workers=n_workers,
            data_dir=data_dir,
        )

        # Tester sur OOS avec les meilleurs params IS
        oos_result = run_backtest(
            symbols=symbols,
            date_from=oos_start,
            date_to=oos_end,
            params=ga_result.best_params,
            data_provider=data_provider,
        )

        # Calculer fitness OOS
        fitness_fn = FITNESS_FUNCTIONS.get(fitness_name, fitness_composite)
        oos_fitness = fitness_fn(oos_result, fitness_config)

        # Metriques OOS
        oos_metrics = {}
        if not oos_result.cycles.empty:
            pnl = oos_result.cycles["net_profit"].values
            oos_metrics = {
                "n_cycles": len(pnl),
                "net_profit": float(pnl.sum()),
                "profit_factor": profit_factor(pnl),
                "win_rate": win_rate(pnl),
                "sharpe": sharpe_ratio(pnl),
                "sortino": sortino_ratio(pnl),
                "max_dd_pct": max_drawdown(oos_result.equity_curve)[1],
                "return_pct": total_return_pct(pnl),
            }

        window = WFAWindow(
            window_id=window_id,
            is_start=is_start,
            is_end=is_end,
            oos_start=oos_start,
            oos_end=oos_end,
            best_params=ga_result.best_params,
            is_fitness=ga_result.best_fitness,
            oos_fitness=oos_fitness,
            oos_result=oos_result,
            oos_metrics=oos_metrics,
        )
        windows.append(window)

        logger.info(
            "  IS fitness=%.2f, OOS fitness=%.2f, OOS PF=%.2f, OOS DD=%.1f%%",
            ga_result.best_fitness, oos_fitness,
            oos_metrics.get("profit_factor", 0),
            oos_metrics.get("max_dd_pct", 0),
        )

        window_id += 1
        is_start += relativedelta(months=step_months)

    # Concatener les resultats OOS
    all_oos_cycles = []
    for w in windows:
        if w.oos_result and not w.oos_result.cycles.empty:
            cycles = w.oos_result.cycles.copy()
            cycles["wfa_window"] = w.window_id
            all_oos_cycles.append(cycles)

    oos_cycles = pd.concat(all_oos_cycles, ignore_index=True) if all_oos_cycles else pd.DataFrame()

    # Equity curve OOS concatenee
    oos_equity = None
    if not oos_cycles.empty:
        pnl_oos = oos_cycles["net_profit"].values
        initial = BACKTEST_PARAMS.get("initial_balance", 1000.0)
        oos_equity = equity_curve_from_pnl(pnl_oos, initial)

    # Resume
    summary = _compute_wfa_summary(windows)

    logger.info(
        "WFA terminee: %d fenetres, OOS fitness moyen=%.2f, ratio IS/OOS=%.2f",
        len(windows),
        summary.get("avg_oos_fitness", 0),
        summary.get("efficiency_ratio", 0),
    )

    return WFAResult(
        windows=windows,
        oos_equity_curve=oos_equity,
        oos_cycles=oos_cycles,
        summary=summary,
    )


def _compute_wfa_summary(windows: list[WFAWindow]) -> dict:
    """Calcule les metriques resumees de la WFA."""
    if not windows:
        return {}

    is_fitnesses = [w.is_fitness for w in windows]
    oos_fitnesses = [w.oos_fitness for w in windows]

    avg_is = np.mean(is_fitnesses)
    avg_oos = np.mean(oos_fitnesses)

    # Ratio d'efficacite : OOS/IS -- idealement > 0.5
    efficiency = avg_oos / avg_is if avg_is > 0 else 0.0

    # Combien de fenetres OOS sont profitables ?
    profitable_windows = sum(
        1 for w in windows
        if w.oos_metrics.get("net_profit", 0) > 0
    )

    return {
        "n_windows": len(windows),
        "avg_is_fitness": float(avg_is),
        "avg_oos_fitness": float(avg_oos),
        "efficiency_ratio": float(efficiency),
        "profitable_oos_windows": profitable_windows,
        "profitable_oos_pct": profitable_windows / len(windows) * 100,
        "worst_oos_fitness": float(min(oos_fitnesses)),
        "best_oos_fitness": float(max(oos_fitnesses)),
        "worst_oos_dd_pct": max(
            (w.oos_metrics.get("max_dd_pct", 0) for w in windows), default=0
        ),
    }
