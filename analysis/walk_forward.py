"""
Walk-Forward Analysis (WFA) — Validation de robustesse temporelle.

Découpe l'historique en fenêtres glissantes et calcule les métriques
par fenêtre pour vérifier que la stratégie reste rentable dans le temps.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
import pandas as pd
from dateutil.relativedelta import relativedelta

from . import metrics
from .config import EA_PARAMS, WFA_DEFAULTS, WFA_PF_CAP

logger = logging.getLogger(__name__)

MIN_TRADES_PER_WINDOW = 5


@dataclass
class WFAWindow:
    """Résultats d'une fenêtre temporelle."""

    window_id: int
    start_date: datetime
    end_date: datetime
    n_trades: int
    net_profit: float
    profit_factor: float
    win_rate: float
    max_drawdown_pct: float
    sharpe: float
    expectancy: float
    max_consec_losses: int


@dataclass
class WFAResult:
    """Résultats complets du Walk-Forward Analysis."""

    windows: list[WFAWindow] = field(default_factory=list)
    total_trades: int = 0
    consistency_score: float = 0.0
    avg_profit_factor: float = 0.0
    min_profit_factor: float = 0.0
    avg_sharpe: float = 0.0
    overall_assessment: str = "N/A"


def run_walk_forward_analysis(
    cycles_df: pd.DataFrame,
    window_months: int | None = None,
    step_months: int | None = None,
    initial_balance: float | None = None,
    pair_filter: str | None = None,
) -> WFAResult:
    """Lance l'analyse Walk-Forward sur les cycles de grille.

    Args:
        cycles_df: DataFrame de cycles (sortie de trade_parser).
        window_months: Taille de la fenêtre en mois.
        step_months: Pas entre les fenêtres en mois.
        initial_balance: Balance initiale pour les calculs de drawdown.
        pair_filter: Filtrer sur un symbole spécifique (ex: "EURGBP").

    Returns:
        WFAResult avec toutes les fenêtres et l'évaluation globale.
    """
    if window_months is None:
        window_months = WFA_DEFAULTS["window_months"]
    if step_months is None:
        step_months = WFA_DEFAULTS["step_months"]
    if initial_balance is None:
        initial_balance = EA_PARAMS["initial_balance"]

    df = cycles_df.copy()
    if pair_filter:
        df = df[df["symbol"] == pair_filter]

    if df.empty:
        logger.warning("Aucun cycle à analyser pour le WFA")
        return WFAResult()

    df = df.sort_values("close_time")
    date_min = df["close_time"].min()
    date_max = df["close_time"].max()

    # Générer les fenêtres glissantes
    windows: list[WFAWindow] = []
    window_id = 0
    current_start = date_min

    while True:
        window_end = current_start + relativedelta(months=window_months)
        if current_start >= date_max:
            break

        # Filtrer les cycles dans cette fenêtre
        mask = (df["close_time"] >= current_start) & (
            df["close_time"] < window_end
        )
        window_df = df[mask]

        if len(window_df) >= MIN_TRADES_PER_WINDOW:
            pnl = window_df["net_profit"].values
            equity = metrics.equity_curve_from_pnl(pnl, initial_balance)
            _, dd_pct = metrics.max_drawdown(equity)

            w = WFAWindow(
                window_id=window_id,
                start_date=current_start,
                end_date=window_end,
                n_trades=len(pnl),
                net_profit=float(pnl.sum()),
                profit_factor=metrics.profit_factor(pnl),
                win_rate=metrics.win_rate(pnl),
                max_drawdown_pct=dd_pct,
                sharpe=metrics.sharpe_ratio(pnl),
                expectancy=metrics.expectancy(pnl),
                max_consec_losses=metrics.max_consecutive_losses(pnl),
            )
            windows.append(w)
            window_id += 1
        else:
            logger.debug(
                "Fenêtre %s→%s ignorée (%d trades < %d minimum)",
                current_start.strftime("%b %Y"),
                window_end.strftime("%b %Y"),
                len(window_df),
                MIN_TRADES_PER_WINDOW,
            )

        current_start += relativedelta(months=step_months)

    # Calcul du résumé
    result = WFAResult(
        windows=windows,
        total_trades=len(df),
    )

    if windows:
        profitable = [w for w in windows if w.net_profit > 0]
        pf_values = [
            min(w.profit_factor, WFA_PF_CAP) for w in windows
        ]
        sharpe_values = [w.sharpe for w in windows]

        result.consistency_score = len(profitable) / len(windows) * 100.0
        result.avg_profit_factor = np.mean(pf_values) if pf_values else 0.0
        result.min_profit_factor = min(pf_values) if pf_values else 0.0
        result.avg_sharpe = np.mean(sharpe_values)

        # Évaluation
        if result.consistency_score >= 75 and result.avg_profit_factor >= 1.5:
            result.overall_assessment = "ROBUST"
        elif (
            result.consistency_score >= 50 and result.avg_profit_factor >= 1.0
        ):
            result.overall_assessment = "MARGINAL"
        else:
            result.overall_assessment = "WEAK"

    return result


def print_wfa_report(result: WFAResult) -> None:
    """Affiche le rapport WFA dans la console."""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  WALK-FORWARD ANALYSIS")
    print(sep)

    if not result.windows:
        print("  Aucune fenêtre avec suffisamment de données.")
        print(sep)
        return

    # En-tête du tableau
    header = (
        f"{'Fenêtre':<18} | {'Trades':>6} | {'Net P/L':>10} | "
        f"{'PF':>6} | {'WR%':>6} | {'MaxDD%':>7} | {'Sharpe':>7}"
    )
    print(header)
    print("-" * len(header))

    for w in result.windows:
        label = (
            f"{w.start_date.strftime('%b %Y')}"
            f"-{w.end_date.strftime('%b %Y')}"
        )
        pf_str = f"{w.profit_factor:.2f}" if w.profit_factor != float("inf") else "inf"
        print(
            f"{label:<18} | {w.n_trades:>6} | "
            f"{'€':>1}{w.net_profit:>8.2f} | "
            f"{pf_str:>6} | {w.win_rate:>5.1f}% | "
            f"{w.max_drawdown_pct:>6.1f}% | {w.sharpe:>7.2f}"
        )

    print("-" * len(header))
    profitable_count = sum(1 for w in result.windows if w.net_profit > 0)
    print(f"\n  Fenêtres rentables : {profitable_count}/{len(result.windows)} "
          f"({result.consistency_score:.1f}%)")
    print(f"  Profit Factor moyen : {result.avg_profit_factor:.2f}")
    print(f"  Profit Factor min   : {result.min_profit_factor:.2f}")
    print(f"  Sharpe moyen        : {result.avg_sharpe:.2f}")
    print(f"\n  Évaluation : {result.overall_assessment}")
    print(sep)
