"""
Filtres de trading : news blackout et swap overnight.
"""

import logging
import os

import pandas as pd

from .grid import GridBasket

logger = logging.getLogger(__name__)


def _load_news_blackout(filepath: str) -> pd.DataFrame | None:
    """Charge le fichier de blackout news (retourne None si absent)."""
    if not os.path.exists(filepath):
        return None
    try:
        df = pd.read_csv(filepath)
        required_cols = {"date", "time_utc", "currency"}
        if not required_cols.issubset(df.columns):
            logger.warning("News blackout CSV: colonnes manquantes %s", required_cols - set(df.columns))
            return None
        return df
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        return None


def _is_news_blocked(bar_time: pd.Timestamp, symbol: str,
                     blackout_df: pd.DataFrame | None) -> bool:
    """Verifie si la barre tombe dans une fenetre de blackout news."""
    if blackout_df is None:
        return False
    currencies = [symbol[:3], symbol[3:]]
    relevant = blackout_df[blackout_df["currency"].isin(currencies)]
    for _, row in relevant.iterrows():
        event_time = pd.Timestamp(f"{row['date']} {row['time_utc']}")
        before = pd.Timedelta(minutes=row.get("minutes_before", 30))
        after = pd.Timedelta(minutes=row.get("minutes_after", 30))
        if event_time - before <= bar_time <= event_time + after:
            return True
    return False


def _apply_overnight_swap(baskets: dict[str, GridBasket],
                          swap_rates: dict, specs: dict,
                          dow: int, p: dict) -> float:
    """Applique le swap overnight a tous les baskets actifs.

    Les swap rates sont en points MT5 par lot par nuit.
    Le mercredi (dow=2), le swap est triple (week-end).

    Args:
        baskets: Baskets actifs par symbole.
        swap_rates: Swap rates en points MT5 par symbole.
        specs: PAIR_SPECS pour tick_value.
        dow: Jour de la semaine (0=lundi, 6=dimanche).
        p: Parametres du backtest.

    Returns:
        Total du swap applique (negatif = cout).
    """
    if not p.get("use_swap", True):
        return 0.0

    triple_day = p.get("swap_triple_day", 2)  # mercredi par defaut
    multiplier = 3.0 if dow == triple_day else 1.0

    swap_total = 0.0
    for sym, basket in baskets.items():
        if basket.is_active and sym in swap_rates:
            rate_key = "long" if basket.direction == "BUY" else "short"
            swap_points = swap_rates[sym][rate_key]
            tick_value = specs.get(sym, {}).get("tick_value", 1.0)
            daily_swap = swap_points * basket.total_volume * tick_value * multiplier
            basket.accumulated_swap += daily_swap
            swap_total += daily_swap
    return swap_total
