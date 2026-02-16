"""
Connexion à MetaTrader 5 et extraction de l'historique des deals.
"""

import logging
from datetime import datetime

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None  # type: ignore[assignment]

import pandas as pd

from .config import ALL_MAGIC_NUMBERS, DEAL_TYPE_BUY, DEAL_TYPE_SELL

logger = logging.getLogger(__name__)


def _require_mt5() -> None:
    """Raise ImportError if MetaTrader5 is not installed."""
    if mt5 is None:
        raise ImportError(
            "MetaTrader5 package is required for MT5 operations. "
            "Install it with: pip install MetaTrader5"
        )


def initialize_mt5(path: str | None = None) -> bool:
    """Initialise la connexion au terminal MT5.

    Args:
        path: Chemin vers le terminal MT5 (optionnel, auto-détecté sinon).

    Returns:
        True si la connexion est établie.
    """
    _require_mt5()
    kwargs = {}
    if path:
        kwargs["path"] = path

    if not mt5.initialize(**kwargs):
        error = mt5.last_error()
        logger.error("Impossible de se connecter à MT5 : %s", error)
        return False

    info = mt5.terminal_info()
    if info is not None:
        logger.info(
            "Connecté à MT5 — %s (build %d)", info.name, info.build
        )
    return True


def shutdown_mt5() -> None:
    """Ferme proprement la connexion MT5."""
    _require_mt5()
    mt5.shutdown()
    logger.info("Déconnecté de MT5")


def get_deals(
    date_from: datetime,
    date_to: datetime,
    magic_numbers: list[int] | None = None,
) -> pd.DataFrame:
    """Récupère les deals historiques depuis MT5 et retourne un DataFrame.

    Args:
        date_from: Date de début (incluse).
        date_to: Date de fin (incluse).
        magic_numbers: Liste de magic numbers à garder.
                       Par défaut : tous les magic numbers du EA.

    Returns:
        DataFrame avec colonnes MT5 standard + ``net_profit``.
        Vide si aucun deal trouvé.
    """
    if magic_numbers is None:
        magic_numbers = ALL_MAGIC_NUMBERS

    _require_mt5()
    raw = mt5.history_deals_get(date_from, date_to)

    if raw is None:
        error = mt5.last_error()
        logger.error("Erreur lors de la récupération des deals : %s", error)
        return pd.DataFrame()

    if len(raw) == 0:
        logger.warning("Aucun deal trouvé entre %s et %s", date_from, date_to)
        return pd.DataFrame()

    df = pd.DataFrame([d._asdict() for d in raw])

    # Filtrer par magic number
    df = df[df["magic"].isin(magic_numbers)].copy()

    # Garder uniquement BUY et SELL (exclure BALANCE, CREDIT, etc.)
    df = df[df["type"].isin([DEAL_TYPE_BUY, DEAL_TYPE_SELL])].copy()

    if df.empty:
        logger.warning(
            "Aucun deal correspondant aux magic numbers %s", magic_numbers
        )
        return df

    # Convertir le timestamp en datetime
    df["time"] = pd.to_datetime(df["time"], unit="s")

    # Profit net (incluant swap et commission)
    df["net_profit"] = df["profit"] + df["swap"] + df["commission"]

    df.sort_values("time", inplace=True)
    df.reset_index(drop=True, inplace=True)

    logger.info(
        "Récupéré %d deals (du %s au %s)",
        len(df),
        df["time"].iloc[0].strftime("%Y-%m-%d"),
        df["time"].iloc[-1].strftime("%Y-%m-%d"),
    )
    return df


