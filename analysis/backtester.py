"""
Moteur de backtest Python pour DynamicATR Grid EA v2 (revision 2).

Reimplemente la logique de grille du EA MQL5 avec des ameliorations
de realisme par rapport au Strategy Tester MT5 :

- Entrees RSI + trend filter EMA (identique EA)
- Grid spacing base sur TRV (ATR trime)
- Lots geometriques (1.4x) avec cap par equity
- Virtual TP adaptatif
- Kill switch + daily loss limit
- Session filter + volatility lock
- Exposure cap par paire (identique EA)
- Cooldown anti-duplicata (1 entree par barre)
- Simulation intra-barre (resolution ambiguite OHLC)
- Spread dynamique (session + volatilite)
- Slippage simule (aleatoire defavorable)
- Swap overnight
- Commission
- Timeline unifiee multi-paires
- News filter configurable (blackout CSV)
"""

import logging
import random
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

from .config import (
    BACKTEST_PARAMS,
    BROKER_SUFFIX,
    BROKER_SYMBOL_MAP,
    NEWS_BLACKOUT_FILE,
    PAIR_SPECS,
    PAIRS,
    SPREAD_MODEL,
    SWAP_RATES,
)
from .data_provider import (
    CachedDataProvider,
    DataProvider,
    ParquetDataProvider,
)
from .engine.execution import (
    _apply_slippage,
    _dynamic_spread,
    _exposure_pct,
    _floating_pnl,
    _grid_lot,
    _intrabar_path,
    _virtual_tp_distance,
)
from .engine.filters import (
    _apply_overnight_swap,
    _is_news_blocked,
    _load_news_blackout,
)
from .engine.grid import GridBasket, GridLevel
from .engine.indicators import (
    HAS_NUMBA,
    _select_atr_fn,
    _select_ema_fn,
    _select_rsi_fn,
    compute_atr,
    compute_ema,
    compute_rsi,
    compute_trv,
)
from .engine.timeline import (
    _align_h1_to_m15,
    _build_time_index,
    _build_unified_timeline,
)
from .journal import TradeJournal

# Import MT5 conditionnel (permet de tourner sans MT5 installe)
try:
    import MetaTrader5 as mt5
    HAS_MT5 = True
except ImportError:
    mt5 = None  # type: ignore[assignment]
    HAS_MT5 = False

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    """Resultats complets d'un backtest."""

    cycles: pd.DataFrame
    equity_curve: np.ndarray
    total_bars: int
    parameters: dict
    journal: TradeJournal | None = None


# ---------------------------------------------------------------------------
# Fermeture de basket
# ---------------------------------------------------------------------------

def _close_basket(basket: GridBasket, m15_data: np.ndarray,
                  bar_index: int, cycle_id: int, reason: str,
                  close_price: float | None = None,
                  p: dict | None = None) -> tuple[dict, float]:
    """Ferme un panier et retourne (cycle_dict, net_trading_pnl).

    Le net_trading_pnl = gross - commission. Le swap est deja applique
    au balance quotidiennement, il est enregistre dans le cycle pour reporting.
    """
    spec = PAIR_SPECS.get(basket.symbol, PAIR_SPECS["EURGBP"])
    cs = spec["contract_size"]
    direction = basket.direction  # sauvegarder avant reset

    if close_price is None:
        close_price = (m15_data["high"][bar_index] + m15_data["low"][bar_index]) / 2

    # P/L brut
    gross = 0.0
    for lvl in basket.levels:
        if direction == "BUY":
            gross += (close_price - lvl.price) * lvl.volume * cs
        else:
            gross += (lvl.price - close_price) * lvl.volume * cs

    # Commission
    commission = 0.0
    if p is not None:
        commission = basket.total_volume * p.get("commission_per_lot", 0.0)

    net_trading = gross - commission
    total_swap = basket.accumulated_swap

    open_time = pd.Timestamp(m15_data["time"][basket.open_bar], unit="s")
    close_time = pd.Timestamp(m15_data["time"][bar_index], unit="s")

    cycle = {
        "cycle_id": cycle_id,
        "symbol": basket.symbol,
        "magic": PAIRS.get(basket.symbol, {}).get("magic", 0),
        "direction": direction,
        "open_time": open_time,
        "close_time": close_time,
        "close_price": close_price,
        "duration_hours": (close_time - open_time).total_seconds() / 3600,
        "n_levels": basket.n_levels,
        "total_volume": basket.total_volume,
        "gross_profit": gross,
        "total_commission": commission,
        "total_swap": total_swap,
        "net_profit": net_trading + total_swap,
        "close_reason": reason,
    }

    basket.reset()
    return cycle, net_trading


# ---------------------------------------------------------------------------
# Calcul des indicateurs
# ---------------------------------------------------------------------------

def _compute_all_indicators(data: dict, p: dict) -> dict:
    """Calcule tous les indicateurs pour une paire."""
    m15 = data["m15"]
    h1 = data["h1"]

    atr_fn = _select_atr_fn()
    rsi_fn = _select_rsi_fn()
    ema_fn = _select_ema_fn()

    atr = atr_fn(m15["high"], m15["low"], m15["close"], p["atr_period"])
    trv = compute_trv(m15["high"], m15["low"], m15["close"],
                      p["trv_period"], p["trv_trim_pct"])
    rsi = rsi_fn(m15["close"], p["rsi_period"])

    ema_fast_h1 = ema_fn(h1["close"], p["ema_fast"])
    ema_slow_h1 = ema_fn(h1["close"], p["ema_slow"])

    # Aligner H1 -> M15
    ema_fast = _align_h1_to_m15(h1["time"], m15["time"], ema_fast_h1)
    ema_slow = _align_h1_to_m15(h1["time"], m15["time"], ema_slow_h1)

    # ATR moyen glissant (200 periodes) pour le spread dynamique
    atr_avg_arr = np.full(len(atr), np.nan)
    lookback = 200
    for idx in range(lookback, len(atr)):
        atr_avg_arr[idx] = np.nanmean(atr[idx - lookback:idx])
    # Fallback pour les premieres barres
    first_valid = np.nanmean(atr[:lookback])
    atr_avg_arr[:lookback] = first_valid

    return {
        "atr": atr,
        "trv": trv,
        "rsi": rsi,
        "ema_fast": ema_fast,
        "ema_slow": ema_slow,
        "atr_avg": atr_avg_arr,
    }


# ---------------------------------------------------------------------------
# Recuperation des donnees (MT5 — fallback)
# ---------------------------------------------------------------------------

def _fetch_ohlc(symbol: str, timeframe: int,
                date_from: datetime, date_to: datetime,
                broker_symbol: str | None = None) -> np.ndarray | None:
    """Recupere les barres OHLC depuis MT5 (par morceaux annuels).

    Args:
        symbol: Nom canonique (pour les logs).
        timeframe: Constante MT5 du timeframe.
        date_from: Date de debut.
        date_to: Date de fin.
        broker_symbol: Nom reel chez le broker (si different de symbol).
    """
    if not HAS_MT5:
        logger.error("MetaTrader5 non installe, impossible de recuperer les donnees")
        return None

    from dateutil.relativedelta import relativedelta

    fetch_sym = broker_symbol or symbol

    all_rates = []
    chunk_start = date_from

    while chunk_start < date_to:
        chunk_end = min(chunk_start + relativedelta(years=1), date_to)
        rates = mt5.copy_rates_range(fetch_sym, timeframe, chunk_start, chunk_end)
        if rates is not None and len(rates) > 1:
            all_rates.append(rates)
        chunk_start = chunk_end

    if not all_rates:
        logger.error("Pas de donnees pour %s (TF=%d)", fetch_sym, timeframe)
        return None

    combined = np.concatenate(all_rates)
    # Supprimer les doublons (barres aux frontieres des chunks)
    _, unique_idx = np.unique(combined["time"], return_index=True)
    combined = combined[np.sort(unique_idx)]

    if fetch_sym != symbol:
        logger.info("  %s (%s) TF=%d : %d barres", symbol, fetch_sym, timeframe, len(combined))
    else:
        logger.info("  %s TF=%d : %d barres", symbol, timeframe, len(combined))
    return combined


# ---------------------------------------------------------------------------
# Moteur principal
# ---------------------------------------------------------------------------

def run_backtest(
    symbols: list[str] | None = None,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
    params: dict | None = None,
    data_provider: DataProvider | None = None,
) -> BacktestResult:
    """Lance le backtest complet.

    Args:
        symbols: Liste de paires (defaut: toutes les paires configurees).
        date_from: Date de debut (defaut: 2022-01-01).
        date_to: Date de fin (defaut: maintenant).
        params: Override des parametres de la strategie.
        data_provider: DataProvider (si None, auto-detect Parquet puis MT5).

    Returns:
        BacktestResult avec cycles, equity curve, et stats.
    """
    if symbols is None:
        symbols = list(PAIRS.keys())
    if date_from is None:
        date_from = datetime(2022, 1, 1)
    if date_to is None:
        date_to = datetime.now()

    p = {**BACKTEST_PARAMS, **(params or {})}
    initial_balance = p["initial_balance"]

    # Seed pour reproductibilite du slippage
    random.seed(p.get("random_seed", 42))

    logger.info(
        "Backtest v2: %s du %s au %s",
        ", ".join(symbols),
        date_from.strftime("%Y-%m-%d"),
        date_to.strftime("%Y-%m-%d"),
    )

    # ── Charger le news blackout ───────────────────────────────────
    blackout_df = _load_news_blackout(NEWS_BLACKOUT_FILE)
    if blackout_df is not None:
        logger.info("News blackout charge : %d evenements", len(blackout_df))

    # ── Resoudre le DataProvider ──────────────────────────────────
    # Priorite : data_provider explicite > Parquet local > MT5
    if data_provider is None:
        try:
            data_provider = ParquetDataProvider("./data")
            logger.info("DataProvider: Parquet local (./data)")
        except Exception:
            if HAS_MT5:
                from .data_provider import MT5DataProvider
                data_provider = MT5DataProvider(
                    broker_suffix=BROKER_SUFFIX,
                    manual_map=BROKER_SYMBOL_MAP,
                )
                logger.info("DataProvider: MT5 (fallback)")
            else:
                logger.error(
                    "Pas de donnees locales (./data) et MT5 non installe. "
                    "Lancez d'abord: python download_data.py"
                )
                return BacktestResult(
                    cycles=pd.DataFrame(),
                    equity_curve=np.array([initial_balance]),
                    total_bars=0,
                    parameters=p,
                )

    # ── Recuperer les donnees OHLC ─────────────────────────────────
    all_data: dict = {}
    for sym in list(symbols):
        m15 = data_provider.fetch_ohlc(sym, "M15", date_from, date_to)
        h1 = data_provider.fetch_ohlc(sym, "H1", date_from, date_to)

        if m15 is None or h1 is None or len(m15) < 100:
            logger.warning("Donnees insuffisantes pour %s, paire ignoree", sym)
            continue
        all_data[sym] = {"m15": m15, "h1": h1}

    if not all_data:
        logger.error("Aucune donnee OHLC recuperee")
        return BacktestResult(
            cycles=pd.DataFrame(),
            equity_curve=np.array([initial_balance]),
            total_bars=0,
            parameters=p,
        )

    # ── Calculer les indicateurs ───────────────────────────────────
    indicators = {}
    for sym, data in all_data.items():
        indicators[sym] = _compute_all_indicators(data, p)

    # ── Construire la timeline unifiee ─────────────────────────────
    unified_timeline = _build_unified_timeline(all_data)
    n_bars = len(unified_timeline)

    time_indices: dict[str, np.ndarray] = {}
    for sym in all_data:
        time_indices[sym] = _build_time_index(all_data[sym]["m15"], unified_timeline)

    # ── Initialiser la simulation ──────────────────────────────────
    baskets = {sym: GridBasket(symbol=sym) for sym in all_data}
    equity_curve = np.full(n_bars, initial_balance)
    balance = initial_balance
    all_cycles: list[dict] = []
    cycle_id = 0
    journal = TradeJournal()

    # Kill switch state
    kill_cooldown_end = -1
    equity_peak = initial_balance  # high water mark pour kill switch

    # Daily loss tracking — FIX 1.3 : utiliser date() au lieu de dayofyear
    daily_start_balance = initial_balance
    current_day = None

    # Barre de demarrage (indicateurs doivent etre initialises)
    start_offset = max(p["atr_period"], p["trv_period"], p["rsi_period"]) + 1

    for i in range(n_bars):
        bar_time = pd.Timestamp(unified_timeline[i], unit="s")
        hour = bar_time.hour
        dow = bar_time.dayofweek  # 0=Monday, 6=Sunday

        # Detection gap (> 4h entre barres = gap week-end probable)
        if i > 0:
            time_gap = unified_timeline[i] - unified_timeline[i - 1]
            is_gap = time_gap > 4 * 3600
        else:
            is_gap = False

        # FIX 1.3 : reset journalier avec date() (distingue les annees)
        bar_date = bar_time.date()
        if bar_date != current_day:
            # Swap overnight a la transition de jour
            if current_day is not None:
                swap_cost = _apply_overnight_swap(baskets, SWAP_RATES, PAIR_SPECS, dow, p)
                balance += swap_cost
            current_day = bar_date
            daily_start_balance = balance

        # Verifier que les indicateurs sont prets pour au moins une paire
        any_pair_ready = False
        for sym in all_data:
            pair_idx = time_indices[sym][i]
            if pair_idx >= start_offset:
                any_pair_ready = True
                break
        if not any_pair_ready:
            equity_curve[i] = balance
            continue

        # ── Calcul equity flottante ────────────────────────────────
        floating = 0.0
        for sym in all_data:
            pair_idx = time_indices[sym][i]
            if pair_idx == -1 or not baskets[sym].is_active:
                continue
            spec = PAIR_SPECS.get(sym, PAIR_SPECS["EURGBP"])
            mid = (all_data[sym]["m15"]["high"][pair_idx]
                   + all_data[sym]["m15"]["low"][pair_idx]) / 2
            floating += _floating_pnl(baskets[sym], mid, spec["contract_size"])

        equity = balance + floating
        equity_curve[i] = equity

        # ── Kill switch (base sur high water mark) ─────────────────
        equity_peak = max(equity_peak, equity)
        kill_level = equity_peak * (1 - p["max_drawdown_pct"] / 100)
        if equity <= kill_level and i > kill_cooldown_end:
            for sym in all_data:
                pair_idx = time_indices[sym][i]
                if pair_idx == -1 or not baskets[sym].is_active:
                    continue
                spec = PAIR_SPECS.get(sym, PAIR_SPECS["EURGBP"])
                direction = baskets[sym].direction
                cycle, pnl = _close_basket(
                    baskets[sym], all_data[sym]["m15"], pair_idx, cycle_id,
                    "kill_switch", p=p,
                )
                # FIX 1.1 : close_price corrige (etait close_time)
                journal.log_close(
                    time=bar_time, symbol=sym,
                    direction=direction,
                    reason="kill_switch",
                    close_price=cycle.get("close_price", 0),
                    n_levels=cycle["n_levels"],
                    total_volume=cycle["total_volume"],
                    p_avg=0, virtual_tp=0,
                    realized_pnl=pnl, balance=balance + pnl,
                    equity=equity,
                    duration_hours=cycle["duration_hours"],
                )
                all_cycles.append(cycle)
                balance += pnl
                cycle_id += 1
            kill_cooldown_end = i + p["kill_cooldown_bars"]
            continue

        # ── Cooldown actif ─────────────────────────────────────────
        if i <= kill_cooldown_end:
            continue

        # ── Daily loss limit ───────────────────────────────────────
        daily_loss_pct = ((daily_start_balance - equity) / daily_start_balance * 100
                          if daily_start_balance > 0 else 0)
        if daily_loss_pct >= p["daily_max_loss_pct"]:
            journal.log_block(bar_time, "ALL", "daily_loss_limit",
                              f"Perte jour={daily_loss_pct:.1f}%",
                              balance=balance, equity=equity)
            continue

        # ── Exposition globale ──────────────────────────────────
        leverage = p.get("assumed_leverage", 500)
        global_exposure = 0.0
        for _sym in all_data:
            _pidx = time_indices[_sym][i]
            if _pidx != -1 and baskets[_sym].is_active:
                _spec = PAIR_SPECS.get(_sym, PAIR_SPECS["EURGBP"])
                global_exposure += _exposure_pct(baskets[_sym], equity, _spec, leverage)

        # ── Traiter chaque paire ───────────────────────────────────
        for sym in all_data:
            pair_idx = time_indices[sym][i]
            if pair_idx == -1 or pair_idx < start_offset:
                continue

            m15_bar = all_data[sym]["m15"]
            ind = indicators[sym]
            spec = PAIR_SPECS.get(sym, PAIR_SPECS["EURGBP"])
            k_spacing = PAIRS[sym].get("k_spacing", 1.4) * p.get("k_spacing_mult", 1.0)
            basket = baskets[sym]

            open_i = m15_bar["open"][pair_idx]
            high_i = m15_bar["high"][pair_idx]
            low_i = m15_bar["low"][pair_idx]
            close_i = m15_bar["close"][pair_idx]

            # News check pour cette barre/paire
            is_news = _is_news_blocked(bar_time, sym, blackout_df)

            # Spread : dynamique ou fixe
            if p["use_dynamic_spread"] and sym in SPREAD_MODEL:
                spread = _dynamic_spread(
                    hour, ind["atr"][pair_idx], ind["atr_avg"][pair_idx],
                    spec, SPREAD_MODEL[sym], is_news=is_news,
                )
            else:
                spread = p["spread_points"] * spec["point"]

            atr_i = ind["atr"][pair_idx]
            trv_i = ind["trv"][pair_idx]
            rsi_i = ind["rsi"][pair_idx]
            ema_fast_i = ind["ema_fast"][pair_idx]
            ema_slow_i = ind["ema_slow"][pair_idx]

            if np.isnan(atr_i) or np.isnan(trv_i) or atr_i == 0:
                continue

            # Grid spacing
            grid_spacing = trv_i * k_spacing
            min_spacing = p["min_spacing_pips"] * spec["pip"]
            grid_spacing = max(grid_spacing, min_spacing)

            # ── Basket actif : simulation intra-barre ──────────────
            if basket.is_active:
                # Detection gap weekend/overnight
                if is_gap and pair_idx > 0:
                    prev_close = m15_bar["close"][pair_idx - 1]
                    gap_size = abs(open_i - prev_close)
                    if gap_size > grid_spacing * 2:
                        journal.log_block(bar_time, sym, "gap_detected",
                                          f"gap={gap_size/spec['pip']:.1f} pips",
                                          balance=balance, equity=equity)

                # Generer le chemin intra-barre
                path = _intrabar_path(open_i, high_i, low_i, close_i)
                basket_closed = False

                for sub_price in path:
                    if basket_closed:
                        break

                    # Verifier Virtual TP
                    tp_dist = _virtual_tp_distance(atr_i, basket.n_levels, p, spec)

                    if basket.direction == "BUY":
                        virtual_tp = basket.p_avg + tp_dist
                        if sub_price >= virtual_tp:
                            tp_price = _apply_slippage(
                                virtual_tp, "BUY", False, p, spec["point"], is_news,
                                volume=basket.total_volume,
                            )
                            n_lvl = basket.n_levels
                            vol = basket.total_volume
                            pavg = basket.p_avg
                            cycle, pnl = _close_basket(
                                basket, m15_bar, pair_idx, cycle_id,
                                "tp", tp_price, p=p,
                            )
                            journal.log_close(
                                time=bar_time, symbol=sym, direction="BUY",
                                reason="tp", close_price=tp_price,
                                n_levels=n_lvl, total_volume=vol,
                                p_avg=pavg, virtual_tp=virtual_tp,
                                realized_pnl=pnl, balance=balance + pnl,
                                equity=equity,
                                duration_hours=cycle["duration_hours"],
                            )
                            all_cycles.append(cycle)
                            balance += pnl
                            cycle_id += 1
                            basket_closed = True
                            break

                    else:  # SELL
                        virtual_tp = basket.p_avg - tp_dist
                        if sub_price <= virtual_tp:
                            tp_price = _apply_slippage(
                                virtual_tp, "SELL", False, p, spec["point"], is_news,
                                volume=basket.total_volume,
                            )
                            n_lvl = basket.n_levels
                            vol = basket.total_volume
                            pavg = basket.p_avg
                            cycle, pnl = _close_basket(
                                basket, m15_bar, pair_idx, cycle_id,
                                "tp", tp_price, p=p,
                            )
                            journal.log_close(
                                time=bar_time, symbol=sym, direction="SELL",
                                reason="tp", close_price=tp_price,
                                n_levels=n_lvl, total_volume=vol,
                                p_avg=pavg, virtual_tp=virtual_tp,
                                realized_pnl=pnl, balance=balance + pnl,
                                equity=equity,
                                duration_hours=cycle["duration_hours"],
                            )
                            all_cycles.append(cycle)
                            balance += pnl
                            cycle_id += 1
                            basket_closed = True
                            break

                    # Verifier ajout de niveau
                    if basket.n_levels < p["max_grid_levels"]:
                        # Cooldown : pas 2 entrees sur la meme barre
                        if basket.last_entry_bar == pair_idx:
                            continue

                        distance = abs(sub_price - basket.last_entry_price)
                        adverse = (
                            (basket.direction == "BUY" and sub_price < basket.last_entry_price)
                            or (basket.direction == "SELL" and sub_price > basket.last_entry_price)
                        )
                        if distance >= grid_spacing and adverse:
                            # Exposure cap par paire
                            exp_pct = _exposure_pct(basket, equity, spec, leverage)
                            if exp_pct >= p.get("max_exposure_pct", 15.0):
                                journal.log_block(
                                    bar_time, sym, "exposure_lock",
                                    f"Exposure={exp_pct:.1f}%",
                                    balance=balance, equity=equity,
                                )
                                continue
                            # Exposure cap global
                            if global_exposure >= p.get("max_global_exposure_pct", 30.0):
                                journal.log_block(
                                    bar_time, sym, "global_exposure_lock",
                                    f"Global exposure={global_exposure:.1f}%",
                                    balance=balance, equity=equity,
                                )
                                continue

                            lot = _grid_lot(basket.n_levels, p, equity, spec)
                            if basket.direction == "BUY":
                                entry_price = sub_price + spread / 2
                            else:
                                entry_price = sub_price - spread / 2
                            entry_price = _apply_slippage(
                                entry_price, basket.direction, True,
                                p, spec["point"], is_news,
                                volume=lot,
                            )
                            fl_pnl = _floating_pnl(basket, sub_price, spec["contract_size"])
                            basket.add_level(entry_price, lot, pair_idx)
                            journal.log_add_level(
                                time=bar_time, symbol=sym,
                                direction=basket.direction, price=entry_price,
                                lot=lot, level=basket.n_levels,
                                total_volume=basket.total_volume,
                                p_avg=basket.p_avg, distance=distance,
                                grid_spacing=grid_spacing, atr=atr_i,
                                floating_pnl=fl_pnl, balance=balance,
                                equity=equity,
                            )

                if basket_closed:
                    continue

            # ── Pas de basket : verifier entree initiale ───────────
            else:
                # Session filter
                if dow >= 5:
                    journal.log_block(bar_time, sym, "weekend",
                                      balance=balance, equity=equity)
                    continue
                if hour < p["session_start_hour"] or hour >= p["session_end_hour"]:
                    journal.log_block(bar_time, sym, "hors_session",
                                      f"heure={hour}",
                                      balance=balance, equity=equity)
                    continue

                # News filter
                if _is_news_blocked(bar_time, sym, blackout_df):
                    journal.log_block(bar_time, sym, "news_blackout",
                                      balance=balance, equity=equity)
                    continue

                # Volatility lock
                bar_range = high_i - low_i
                if atr_i > 0 and (bar_range / atr_i) > p["volatility_lock_ratio"]:
                    journal.log_block(bar_time, sym, "volatility_lock",
                                      f"ratio={bar_range/atr_i:.2f}",
                                      atr=atr_i, balance=balance, equity=equity)
                    continue

                # RSI signal (evalue sur close)
                signal = None
                if rsi_i < p["rsi_oversold"]:
                    signal = "BUY"
                elif rsi_i > p["rsi_overbought"]:
                    signal = "SELL"

                if signal is None:
                    continue

                # Trend filter
                if not np.isnan(ema_fast_i) and not np.isnan(ema_slow_i):
                    if signal == "BUY" and ema_fast_i < ema_slow_i:
                        journal.log_block(bar_time, sym, "trend_filter",
                                          f"BUY bloque (EMA20<EMA50) RSI={rsi_i:.1f}",
                                          rsi=rsi_i, balance=balance, equity=equity)
                        continue
                    if signal == "SELL" and ema_fast_i > ema_slow_i:
                        journal.log_block(bar_time, sym, "trend_filter",
                                          f"SELL bloque (EMA20>EMA50) RSI={rsi_i:.1f}",
                                          rsi=rsi_i, balance=balance, equity=equity)
                        continue

                # Exposure cap par paire (avant ouverture initiale aussi)
                exp_pct = _exposure_pct(basket, equity, spec, leverage)
                if exp_pct >= p.get("max_exposure_pct", 15.0):
                    journal.log_block(bar_time, sym, "exposure_lock",
                                      f"Exposure={exp_pct:.1f}%",
                                      balance=balance, equity=equity)
                    continue
                # Exposure cap global
                if global_exposure >= p.get("max_global_exposure_pct", 30.0):
                    journal.log_block(bar_time, sym, "global_exposure_lock",
                                      f"Global exposure={global_exposure:.1f}%",
                                      balance=balance, equity=equity)
                    continue

                # Ouvrir le panier (sur le close de la barre)
                lot = _grid_lot(0, p, equity, spec)
                if signal == "BUY":
                    entry_price = close_i + spread / 2
                else:
                    entry_price = close_i - spread / 2
                entry_price = _apply_slippage(
                    entry_price, signal, True, p, spec["point"], is_news,
                    volume=lot,
                )
                basket.direction = signal
                basket.open_bar = pair_idx
                basket.add_level(entry_price, lot, pair_idx)

                trend_str = ""
                if not np.isnan(ema_fast_i) and not np.isnan(ema_slow_i):
                    trend_str = "UP" if ema_fast_i > ema_slow_i else "DOWN"
                journal.log_open(
                    time=bar_time, symbol=sym, direction=signal,
                    price=entry_price, lot=lot, rsi=rsi_i, atr=atr_i,
                    grid_spacing=grid_spacing, balance=balance,
                    equity=equity, trend_info=f"Trend={trend_str}",
                )

    # ── Fermer les baskets encore ouverts a la fin ─────────────────
    for sym in all_data:
        if baskets[sym].is_active:
            last_pair_idx = len(all_data[sym]["m15"]) - 1
            bar_time = pd.Timestamp(all_data[sym]["m15"]["time"][last_pair_idx], unit="s")
            n_lvl = baskets[sym].n_levels
            vol = baskets[sym].total_volume
            pavg = baskets[sym].p_avg
            dirn = baskets[sym].direction
            cycle, pnl = _close_basket(
                baskets[sym], all_data[sym]["m15"], last_pair_idx, cycle_id,
                "end", p=p,
            )
            journal.log_close(
                time=bar_time, symbol=sym, direction=dirn,
                reason="end", close_price=cycle.get("close_price", 0),
                n_levels=n_lvl, total_volume=vol,
                p_avg=pavg, virtual_tp=0,
                realized_pnl=pnl, balance=balance + pnl,
                equity=equity_curve[-1] if len(equity_curve) > 0 else balance,
                duration_hours=cycle["duration_hours"],
            )
            all_cycles.append(cycle)
            balance += pnl
            cycle_id += 1

    # ── Construire le DataFrame ────────────────────────────────────
    if all_cycles:
        cycles_df = pd.DataFrame(all_cycles)
        cycles_df.sort_values("close_time", inplace=True)
        cycles_df.reset_index(drop=True, inplace=True)
        cycles_df["cycle_id"] = range(len(cycles_df))
    else:
        cycles_df = pd.DataFrame()

    logger.info(
        "Backtest termine: %d cycles, profit net = %.2f, equity finale = %.2f",
        len(all_cycles), balance - initial_balance, equity_curve[-1],
    )

    return BacktestResult(
        cycles=cycles_df,
        equity_curve=equity_curve,
        total_bars=n_bars,
        parameters=p,
        journal=journal,
    )
