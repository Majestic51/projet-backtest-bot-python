"""
Fonctions d'execution du backtester.

Spread dynamique, slippage, calcul de lots, virtual TP,
P/L flottant, exposition, chemin intra-barre.
"""

import random

from .grid import GridBasket


def _floating_pnl(basket: GridBasket, current_price: float,
                  contract_size: float) -> float:
    """P/L flottant du panier (version optimisee via p_avg)."""
    if not basket.is_active:
        return 0.0
    if basket.direction == "BUY":
        return (current_price - basket.p_avg) * basket.total_volume * contract_size
    return (basket.p_avg - current_price) * basket.total_volume * contract_size


def _intrabar_path(open_price: float, high: float, low: float,
                   close: float) -> list[float]:
    """Genere un chemin de prix intra-barre etendu (8 points).

    Ajoute des points intermediaires entre les extremes pour mieux
    resoudre l'ambiguite OHLC sur les grilles multi-niveaux.
    Heuristique : bougie haussiere O->L->mid_low->O->mid_rise->H->mid_high->C,
                  baissiere O->H->mid_high->O->mid_fall->L->mid_low->C.
    """
    if close >= open_price:
        mid_low = (low + open_price) / 2
        mid_rise = (open_price + high) / 2
        mid_high = (high + close) / 2
        return [open_price, low, mid_low, open_price, mid_rise, high, mid_high, close]
    else:
        mid_high = (high + open_price) / 2
        mid_fall = (open_price + low) / 2
        mid_low = (low + close) / 2
        return [open_price, high, mid_high, open_price, mid_fall, low, mid_low, close]


def _dynamic_spread(hour: int, atr: float, atr_avg: float,
                    spec: dict, spread_model: dict,
                    is_news: bool = False) -> float:
    """Spread dynamique calibre IC Markets Raw Spread.

    Args:
        hour: Heure de la barre (0-23, heure serveur).
        atr: ATR courant.
        atr_avg: ATR moyen sur la periode.
        spec: Specifications de la paire (point, pip, etc.).
        spread_model: Parametres du modele de spread pour la paire.
        is_news: True si la barre est dans une fenetre news.
    """
    base = spread_model["base_points"] * spec["point"]
    min_spread = spread_model.get("min_points", 0) * spec["point"]

    # Majoration session asiatique (0h-7h et 22h+)
    if hour < 7 or hour >= 22:
        base *= spread_model.get("asian_mult", 2.0)
    # Majoration ouverture London (7h-8h)
    elif hour == 7:
        base *= spread_model.get("london_open_mult", 1.3)

    # Majoration news
    if is_news:
        base *= spread_model.get("news_mult", 4.0)
    # Majoration si volatilite elevee (hors news)
    elif atr_avg > 0:
        vol_ratio = atr / atr_avg
        if vol_ratio > 1.5:
            base *= min(vol_ratio, spread_model.get("news_mult", 4.0))

    return max(base, min_spread)


def _apply_slippage(price: float, direction: str, is_entry: bool,
                    p: dict, point: float,
                    is_news: bool = False,
                    volume: float = 0.0) -> float:
    """Applique un slippage aleatoire defavorable (distribution triangulaire).

    En conditions normales : distribution triangulaire (mode=mean, max=max).
    Pendant les news : distribution uniforme [0, news_max].
    Le slippage est toujours dans la direction defavorable au trader.
    Le slippage augmente avec le volume (market impact).

    Args:
        price: Prix avant slippage.
        direction: "BUY" ou "SELL".
        is_entry: True si ouverture, False si fermeture.
        p: Parametres du backtest (slippage_mean_points, slippage_max_points, etc.).
        point: Valeur d'un point pour la paire.
        is_news: True si la barre est dans une fenetre news.
        volume: Volume de l'ordre (pour market impact).
    """
    max_pts = p.get("slippage_max_points", 0)
    if max_pts <= 0:
        return price

    if is_news:
        news_max = p.get("slippage_news_max_points", 20)
        slip_pts = random.randint(0, news_max)
    else:
        mean_pts = p.get("slippage_mean_points", 2)
        slip_pts = int(random.triangular(0, max_pts, mean_pts))

    # Market impact : slippage augmente avec le volume
    if volume > 0.5:
        volume_factor = 1.0 + (volume - 0.5) * 0.5  # +50% par lot au-dela de 0.5
        slip_pts = int(slip_pts * volume_factor)

    slip = slip_pts * point
    # Slippage defavorable : on achete plus cher, on vend moins cher
    if (direction == "BUY" and is_entry) or (direction == "SELL" and not is_entry):
        return price + slip
    return price - slip


def _exposure_pct(basket: GridBasket, equity: float, spec: dict,
                  leverage: int) -> float:
    """Calcule l'exposition approximative en % de l'equity.

    Approxime la marge utilisee par le basket en l'absence de marge reelle.
    """
    if equity <= 0 or not basket.is_active:
        return 0.0
    notional = basket.total_volume * spec["contract_size"] * basket.p_avg
    margin_approx = notional / leverage
    return (margin_approx / equity) * 100.0


def _grid_lot(level_index: int, p: dict,
              equity: float | None = None, spec: dict | None = None) -> float:
    """Lot pour le niveau n (0-indexed) avec cap optionnel par equity.

    Args:
        level_index: Index du niveau de grille (0 = initial).
        p: Parametres du backtest.
        equity: Equity courante (si fournie, applique le cap 2% marge).
        spec: Specifications de la paire (si fourni, pour calcul marge).
    """
    lot = p["base_lot"] * (p["lot_multiplier"] ** level_index)
    # Cap par equity (identique EA ligne 1068)
    if equity is not None and spec is not None:
        leverage = p.get("assumed_leverage", 30)
        max_margin = equity * 0.02
        margin_per_lot = spec["contract_size"] / leverage
        if margin_per_lot > 0:
            max_lot = max_margin / margin_per_lot
            lot = min(lot, max_lot)
    return round(max(lot, p["base_lot"]), 2)


def _virtual_tp_distance(atr: float, n_levels: int, p: dict,
                         spec: dict) -> float:
    """Distance du virtual TP."""
    level_bonus = p["tp_level_bonus"] * min(n_levels - 1, p["tp_level_bonus_cap"])
    effective_mult = p["tp_base_mult"] + level_bonus
    tp_dist = atr * effective_mult
    min_tp = p["min_tp_pips"] * spec["pip"]
    return max(tp_dist, min_tp)
