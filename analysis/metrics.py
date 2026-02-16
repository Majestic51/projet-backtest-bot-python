"""
Fonctions de calcul de métriques de performance.
Partagées entre Walk-Forward Analysis et Monte Carlo.
"""

import numpy as np

__all__ = [
    "profit_factor",
    "win_rate",
    "max_drawdown",
    "sharpe_ratio",
    "sortino_ratio",
    "expectancy",
    "max_consecutive_losses",
    "equity_curve_from_pnl",
    "total_return_pct",
    "pairwise_drawdown_correlation",
]


def profit_factor(pnl: np.ndarray) -> float:
    """Somme des gains / |somme des pertes|."""
    gains = pnl[pnl > 0].sum()
    losses = abs(pnl[pnl < 0].sum())
    if losses == 0:
        return float("inf") if gains > 0 else 0.0
    return gains / losses


def win_rate(pnl: np.ndarray) -> float:
    """Pourcentage de trades gagnants (profit > 0)."""
    if len(pnl) == 0:
        return 0.0
    return (pnl > 0).sum() / len(pnl) * 100.0


def max_drawdown(equity_curve: np.ndarray) -> tuple[float, float]:
    """Drawdown maximum en valeur absolue et en pourcentage.

    Returns:
        (max_dd_absolu, max_dd_pourcent)
    """
    peak = np.maximum.accumulate(equity_curve)
    drawdown = peak - equity_curve
    max_dd = drawdown.max()
    idx = drawdown.argmax()
    max_dd_pct = (max_dd / peak[idx]) * 100.0 if peak[idx] > 0 else 0.0
    return float(max_dd), float(max_dd_pct)


def sharpe_ratio(pnl: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Ratio de Sharpe annualisé."""
    if len(pnl) < 2 or pnl.std() == 0:
        return 0.0
    return float((pnl.mean() / pnl.std()) * np.sqrt(periods_per_year))


def sortino_ratio(pnl: np.ndarray, periods_per_year: float = 252.0) -> float:
    """Ratio de Sortino (déviation à la baisse uniquement)."""
    if len(pnl) < 2:
        return 0.0
    downside = pnl[pnl < 0]
    if len(downside) == 0 or downside.std() == 0:
        return float("inf") if pnl.mean() > 0 else 0.0
    return float((pnl.mean() / downside.std()) * np.sqrt(periods_per_year))


def expectancy(pnl: np.ndarray) -> float:
    """Espérance mathématique (P/L moyen par trade)."""
    return float(pnl.mean()) if len(pnl) > 0 else 0.0


def max_consecutive_losses(pnl: np.ndarray) -> int:
    """Plus longue série de pertes consécutives."""
    max_streak = 0
    current = 0
    for p in pnl:
        if p < 0:
            current += 1
            max_streak = max(max_streak, current)
        else:
            current = 0
    return max_streak


def equity_curve_from_pnl(
    pnl: np.ndarray, initial_balance: float = 1000.0
) -> np.ndarray:
    """Construit la courbe d'equity : balance initiale + cumsum(pnl)."""
    return initial_balance + np.cumsum(pnl)


def total_return_pct(pnl: np.ndarray, initial_balance: float = 1000.0) -> float:
    """Rendement total en pourcentage."""
    total = pnl.sum()
    return (total / initial_balance) * 100.0 if initial_balance > 0 else 0.0


def pairwise_drawdown_correlation(
    equity_curves: dict[str, np.ndarray],
) -> dict[tuple[str, str], float]:
    """Calcule la correlation des drawdowns entre paires.

    Args:
        equity_curves: {symbol: equity_curve_array}

    Returns:
        Dict de (paire1, paire2) -> correlation des drawdowns.
    """
    symbols = list(equity_curves.keys())
    drawdowns = {}
    for sym, eq in equity_curves.items():
        peak = np.maximum.accumulate(eq)
        dd = (peak - eq) / np.where(peak > 0, peak, 1.0)
        drawdowns[sym] = dd

    correlations = {}
    for i in range(len(symbols)):
        for j in range(i + 1, len(symbols)):
            s1, s2 = symbols[i], symbols[j]
            min_len = min(len(drawdowns[s1]), len(drawdowns[s2]))
            if min_len > 10:
                corr = np.corrcoef(drawdowns[s1][:min_len], drawdowns[s2][:min_len])[0, 1]
                correlations[(s1, s2)] = float(corr)
    return correlations
