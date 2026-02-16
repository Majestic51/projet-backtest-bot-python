"""
Walk-Forward Optimization (WFO) avec algorithme genetique.

Decoupe l'historique en fenetres glissantes IS (in-sample) + OOS (out-of-sample).
Optimise sur IS, valide sur OOS. Le ratio IS/OOS typique est 2:1.

Usage :
    from analysis.optimizer.walk_forward import run_walk_forward_optimization
    result = run_walk_forward_optimization(
        symbols=["EURGBP", "NZDCAD"],
        date_from=datetime(2022, 1, 1),
        date_to=datetime(2025, 1, 1),
    )
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from dateutil.relativedelta import relativedelta

from ..backtester import BacktestResult, run_backtest
from ..data_provider import CachedDataProvider, DataProvider, ParquetDataProvider
from ..metrics import max_drawdown, total_return_pct
from .fitness import FITNESS_FUNCTIONS, fitness_composite
from .genetic import run_genetic_optimization

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class WFOWindow:
    """Une fenetre IS + OOS avec ses resultats."""

    window_id: int
    is_start: datetime
    is_end: datetime
    oos_start: datetime
    oos_end: datetime
    is_best_fitness: float = 0.0
    is_best_params: dict = field(default_factory=dict)
    oos_fitness: float = 0.0
    oos_return_pct: float = 0.0
    oos_max_dd_pct: float = 0.0
    oos_n_cycles: int = 0
    oos_backtest: BacktestResult | None = None


@dataclass
class WFOResult:
    """Resultat complet du Walk-Forward Optimization."""

    windows: list[WFOWindow]
    oos_equity_curve: np.ndarray
    oos_total_return_pct: float
    oos_max_dd_pct: float
    oos_sharpe: float
    oos_avg_fitness: float
    robustness_ratio: float  # avg(OOS fitness) / avg(IS fitness)
    elapsed_seconds: float
    best_params_per_window: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Generation des fenetres
# ---------------------------------------------------------------------------

def generate_wfo_windows(
    date_from: datetime,
    date_to: datetime,
    is_months: int = 6,
    oos_months: int = 3,
    step_months: int = 3,
) -> list[tuple[datetime, datetime, datetime, datetime]]:
    """Genere les fenetres glissantes IS/OOS.

    Args:
        date_from: Date de debut globale.
        date_to: Date de fin globale.
        is_months: Duree de la fenetre in-sample (mois).
        oos_months: Duree de la fenetre out-of-sample (mois).
        step_months: Pas de decalage entre les fenetres (mois).

    Returns:
        Liste de tuples (is_start, is_end, oos_start, oos_end).
    """
    windows = []
    current = date_from

    while True:
        is_start = current
        is_end = is_start + relativedelta(months=is_months)
        oos_start = is_end
        oos_end = oos_start + relativedelta(months=oos_months)

        if oos_end > date_to:
            break

        windows.append((is_start, is_end, oos_start, oos_end))
        current += relativedelta(months=step_months)

    return windows


# ---------------------------------------------------------------------------
# Walk-Forward Optimization
# ---------------------------------------------------------------------------

def run_walk_forward_optimization(
    symbols: list[str],
    date_from: datetime,
    date_to: datetime,
    data_provider: DataProvider | None = None,
    *,
    is_months: int = 6,
    oos_months: int = 3,
    step_months: int = 3,
    population_size: int = 50,
    generations: int = 30,
    elite_count: int = 3,
    tournament_k: int = 3,
    mutation_rate: float = 0.15,
    fitness_name: str = "composite",
    fitness_config: dict | None = None,
    param_space: dict | None = None,
    n_workers: int = 1,
    callback=None,
    data_dir: str = "./data",
) -> WFOResult:
    """Lance le Walk-Forward Optimization complet.

    Pour chaque fenetre :
    1. Optimise les parametres sur la periode IS
    2. Valide les meilleurs parametres sur la periode OOS
    3. Concatene les resultats OOS pour evaluer la robustesse

    Args:
        symbols: Paires a optimiser.
        date_from: Debut global.
        date_to: Fin globale.
        data_provider: DataProvider (si None, auto-detect Parquet).
        is_months: Duree IS en mois.
        oos_months: Duree OOS en mois.
        step_months: Pas de glissement en mois.
        population_size: Taille population GA.
        generations: Nombre de generations GA.
        fitness_name: Fonction de fitness.
        param_space: Espace de parametres.
        n_workers: Workers paralleles pour le GA.
        callback: Callback(window_id, phase, info).
        data_dir: Chemin vers les fichiers Parquet.

    Returns:
        WFOResult avec metriques OOS combinees.
    """
    t0 = time.time()

    # Creer un CachedDataProvider si aucun n'est fourni
    if data_provider is None:
        data_provider = CachedDataProvider(ParquetDataProvider(data_dir))

    if isinstance(data_provider, CachedDataProvider):
        data_provider.preload(symbols)

    # Generer les fenetres
    raw_windows = generate_wfo_windows(
        date_from, date_to, is_months, oos_months, step_months,
    )

    if not raw_windows:
        logger.error(
            "Pas assez de donnees pour le WFO (besoin de %d+%d mois min)",
            is_months, oos_months,
        )
        return WFOResult(
            windows=[], oos_equity_curve=np.array([]),
            oos_total_return_pct=0.0, oos_max_dd_pct=0.0,
            oos_sharpe=0.0, oos_avg_fitness=0.0,
            robustness_ratio=0.0, elapsed_seconds=0.0,
        )

    logger.info(
        "WFO: %d fenetres, IS=%dm OOS=%dm step=%dm",
        len(raw_windows), is_months, oos_months, step_months,
    )

    windows: list[WFOWindow] = []
    all_oos_pnl: list[float] = []
    all_is_fitness: list[float] = []
    all_oos_fitness: list[float] = []

    for i, (is_start, is_end, oos_start, oos_end) in enumerate(raw_windows):
        wfo_win = WFOWindow(
            window_id=i,
            is_start=is_start, is_end=is_end,
            oos_start=oos_start, oos_end=oos_end,
        )

        logger.info(
            "-- Fenetre %d/%d: IS [%s -> %s], OOS [%s -> %s] --",
            i + 1, len(raw_windows),
            is_start.strftime("%Y-%m-%d"), is_end.strftime("%Y-%m-%d"),
            oos_start.strftime("%Y-%m-%d"), oos_end.strftime("%Y-%m-%d"),
        )

        if callback:
            callback(i, "is_start", {
                "is_start": is_start, "is_end": is_end,
                "oos_start": oos_start, "oos_end": oos_end,
            })

        # -- Phase 1 : Optimisation IS --
        ga_result = run_genetic_optimization(
            symbols=symbols,
            date_from=is_start,
            date_to=is_end,
            data_provider=data_provider,
            population_size=population_size,
            generations=generations,
            elite_count=elite_count,
            tournament_k=tournament_k,
            mutation_rate=mutation_rate,
            fitness_name=fitness_name,
            fitness_config=fitness_config,
            param_space=param_space,
            n_workers=n_workers,
            data_dir=data_dir,
        )

        wfo_win.is_best_fitness = ga_result.best_fitness
        wfo_win.is_best_params = ga_result.best_params
        all_is_fitness.append(ga_result.best_fitness)

        logger.info(
            "  IS fitness: %.4f (%d evaluations)",
            ga_result.best_fitness, ga_result.total_evaluations,
        )

        # -- Phase 2 : Validation OOS --
        oos_result = run_backtest(
            symbols=symbols,
            date_from=oos_start,
            date_to=oos_end,
            params=ga_result.best_params,
            data_provider=data_provider,
        )

        fitness_fn = FITNESS_FUNCTIONS.get(fitness_name, fitness_composite)
        oos_fitness = fitness_fn(oos_result, fitness_config)

        wfo_win.oos_fitness = oos_fitness
        wfo_win.oos_backtest = oos_result
        all_oos_fitness.append(oos_fitness)

        if not oos_result.cycles.empty:
            oos_pnl = oos_result.cycles["net_profit"].values
            initial_balance = ga_result.best_params.get("initial_balance", 1000.0)
            wfo_win.oos_return_pct = total_return_pct(oos_pnl, initial_balance)
            _, dd_pct = max_drawdown(oos_result.equity_curve)
            wfo_win.oos_max_dd_pct = dd_pct
            wfo_win.oos_n_cycles = len(oos_pnl)
            all_oos_pnl.extend(oos_pnl.tolist())
        else:
            wfo_win.oos_return_pct = 0.0
            wfo_win.oos_max_dd_pct = 0.0
            wfo_win.oos_n_cycles = 0

        logger.info(
            "  OOS fitness: %.4f, return: %.2f%%, dd: %.1f%%, cycles: %d",
            oos_fitness, wfo_win.oos_return_pct,
            wfo_win.oos_max_dd_pct, wfo_win.oos_n_cycles,
        )

        if callback:
            callback(i, "oos_done", {
                "is_fitness": wfo_win.is_best_fitness,
                "oos_fitness": oos_fitness,
                "oos_return": wfo_win.oos_return_pct,
            })

        windows.append(wfo_win)

    # -- Metriques OOS combinees --
    oos_pnl_array = np.array(all_oos_pnl) if all_oos_pnl else np.array([0.0])
    initial_balance = 1000.0

    from ..metrics import equity_curve_from_pnl, sharpe_ratio

    oos_equity = equity_curve_from_pnl(oos_pnl_array, initial_balance)
    _, combined_dd_pct = max_drawdown(oos_equity)
    combined_return = total_return_pct(oos_pnl_array, initial_balance)
    combined_sharpe = sharpe_ratio(oos_pnl_array)

    avg_is = np.mean(all_is_fitness) if all_is_fitness else 0.0
    avg_oos = np.mean(all_oos_fitness) if all_oos_fitness else 0.0
    robustness = avg_oos / avg_is if avg_is > 0 else 0.0

    elapsed = time.time() - t0

    logger.info("=" * 60)
    logger.info("WFO TERMINE en %.1fs", elapsed)
    logger.info("  OOS return: %.2f%%", combined_return)
    logger.info("  OOS max DD: %.1f%%", combined_dd_pct)
    logger.info("  OOS Sharpe: %.2f", combined_sharpe)
    logger.info("  Robustesse: %.2f (avg OOS/IS fitness)", robustness)
    logger.info("=" * 60)

    return WFOResult(
        windows=windows,
        oos_equity_curve=oos_equity,
        oos_total_return_pct=combined_return,
        oos_max_dd_pct=combined_dd_pct,
        oos_sharpe=combined_sharpe,
        oos_avg_fitness=avg_oos,
        robustness_ratio=robustness,
        elapsed_seconds=elapsed,
        best_params_per_window=[w.is_best_params for w in windows],
    )
