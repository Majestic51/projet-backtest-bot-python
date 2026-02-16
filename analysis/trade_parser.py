"""
Regroupement des deals bruts en cycles de grille complétés.

Un cycle = ouverture d'un panier (RSI signal) → ajout de niveaux →
fermeture totale (virtual TP ou kill switch).
"""

import logging

import numpy as np
import pandas as pd

from .config import (
    CYCLE_CLOSE_GAP_SECONDS,
    DEAL_ENTRY_IN,
    DEAL_ENTRY_OUT,
    DEAL_ENTRY_OUT_BY,
    DEAL_TYPE_BUY,
    MAGIC_TO_SYMBOL,
)

logger = logging.getLogger(__name__)


def group_deals_into_cycles(deals_df: pd.DataFrame) -> pd.DataFrame:
    """Regroupe les deals en cycles de grille complétés.

    Heuristique : les deals de sortie espacés de moins de
    ``CYCLE_CLOSE_GAP_SECONDS`` secondes font partie du même cycle.

    Args:
        deals_df: DataFrame de deals bruts (sortie de ``mt5_connector.get_deals``).

    Returns:
        DataFrame où chaque ligne est un cycle complété, avec colonnes :
        cycle_id, symbol, magic, direction, open_time, close_time,
        duration_hours, n_levels, total_volume, gross_profit,
        total_commission, total_swap, net_profit.
    """
    if deals_df.empty:
        return _empty_cycles_df()

    cycles = []
    cycle_id = 0

    for magic, group in deals_df.groupby("magic"):
        group = group.sort_values("time").copy()

        entries = group[group["entry"] == DEAL_ENTRY_IN]
        exits = group[group["entry"].isin([DEAL_ENTRY_OUT, DEAL_ENTRY_OUT_BY])]

        if exits.empty:
            continue

        # Identifier les clusters de sortie (deals proches = même cycle)
        exit_clusters = _cluster_exits(exits)

        for cluster_exits in exit_clusters:
            close_time = cluster_exits["time"].max()

            # Trouver les entrées correspondantes :
            # toutes les entrées avant cette fermeture et après le dernier
            # cluster de sortie précédent
            cluster_entries = entries[entries["time"] < close_time]

            if not cycles:
                # Premier cycle : toutes les entrées avant la fermeture
                pass
            else:
                # Entrées après la dernière fermeture connue pour ce magic
                prev_close = _last_close_for_magic(cycles, magic)
                if prev_close is not None:
                    cluster_entries = cluster_entries[
                        cluster_entries["time"] > prev_close
                    ]

            if cluster_entries.empty:
                continue

            direction = (
                "BUY"
                if (cluster_entries["type"] == DEAL_TYPE_BUY).sum()
                >= len(cluster_entries) / 2
                else "SELL"
            )

            cycle = {
                "cycle_id": cycle_id,
                "symbol": MAGIC_TO_SYMBOL.get(magic, f"UNKNOWN_{magic}"),
                "magic": magic,
                "direction": direction,
                "open_time": cluster_entries["time"].min(),
                "close_time": close_time,
                "duration_hours": (
                    (close_time - cluster_entries["time"].min()).total_seconds()
                    / 3600.0
                ),
                "n_levels": len(cluster_entries),
                "total_volume": cluster_entries["volume"].sum(),
                "gross_profit": cluster_exits["profit"].sum(),
                "total_commission": (
                    cluster_entries["commission"].sum()
                    + cluster_exits["commission"].sum()
                ),
                "total_swap": cluster_exits["swap"].sum(),
                "net_profit": (
                    cluster_exits["profit"].sum()
                    + cluster_exits["swap"].sum()
                    + cluster_entries["commission"].sum()
                    + cluster_exits["commission"].sum()
                ),
            }
            cycles.append(cycle)
            cycle_id += 1

    if not cycles:
        logger.warning("Aucun cycle complété trouvé")
        return _empty_cycles_df()

    result = pd.DataFrame(cycles)
    result.sort_values("close_time", inplace=True)
    result.reset_index(drop=True, inplace=True)
    result["cycle_id"] = range(len(result))

    logger.info(
        "Identifié %d cycles complétés (%s)",
        len(result),
        ", ".join(
            f"{sym}: {cnt}"
            for sym, cnt in result["symbol"].value_counts().items()
        ),
    )
    return result


def compute_cycle_pnl_series(cycles_df: pd.DataFrame) -> np.ndarray:
    """Extrait la série des P/L nets par cycle (ordre chronologique)."""
    if cycles_df.empty:
        return np.array([])
    return cycles_df.sort_values("close_time")["net_profit"].values


# ---------------------------------------------------------------------------
# Fonctions internes
# ---------------------------------------------------------------------------


def _cluster_exits(exits_df: pd.DataFrame) -> list[pd.DataFrame]:
    """Regroupe les deals de sortie en clusters temporels.

    Deux deals de sortie à moins de CYCLE_CLOSE_GAP_SECONDS
    d'intervalle appartiennent au même cluster.
    """
    if exits_df.empty:
        return []

    exits = exits_df.sort_values("time").copy()
    time_diffs = exits["time"].diff()
    gap = pd.Timedelta(seconds=CYCLE_CLOSE_GAP_SECONDS)

    # Marquer le début d'un nouveau cluster quand l'écart dépasse le seuil
    cluster_starts = (time_diffs > gap) | time_diffs.isna()
    exits["_cluster"] = cluster_starts.cumsum()

    clusters = [
        cluster_df.drop(columns=["_cluster"])
        for _, cluster_df in exits.groupby("_cluster")
    ]
    return clusters


def _last_close_for_magic(
    cycles: list[dict], magic: int
) -> pd.Timestamp | None:
    """Retourne le close_time du dernier cycle pour un magic number donné."""
    for c in reversed(cycles):
        if c["magic"] == magic:
            return c["close_time"]
    return None


def _empty_cycles_df() -> pd.DataFrame:
    """Retourne un DataFrame vide avec le bon schéma de colonnes."""
    return pd.DataFrame(
        columns=[
            "cycle_id",
            "symbol",
            "magic",
            "direction",
            "open_time",
            "close_time",
            "duration_hours",
            "n_levels",
            "total_volume",
            "gross_profit",
            "total_commission",
            "total_swap",
            "net_profit",
        ]
    )
