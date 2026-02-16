"""
Tests unitaires pour le backtester DynamicATR Grid EA v2.

Utilise des donnees synthetiques — pas besoin de MT5 pour les tests.
Lance avec : pytest tests/test_backtester.py -v
"""

import random

import numpy as np
import pandas as pd
import pytest

from analysis.backtester import (
    BacktestResult,
    GridBasket,
    GridLevel,
    _apply_slippage,
    _build_time_index,
    _build_unified_timeline,
    _close_basket,
    _dynamic_spread,
    _exposure_pct,
    _floating_pnl,
    _grid_lot,
    _intrabar_path,
    _virtual_tp_distance,
    compute_atr,
    compute_ema,
    compute_rsi,
)
from analysis.config import BACKTEST_PARAMS, PAIR_SPECS


# ---------------------------------------------------------------------------
# Helpers : donnees synthetiques
# ---------------------------------------------------------------------------

def make_ohlc(n: int = 500, base: float = 1.2000, volatility: float = 0.0010,
              seed: int = 42) -> np.ndarray:
    """Genere des barres OHLC synthetiques (structured numpy array)."""
    rng = np.random.RandomState(seed)
    dtype = np.dtype([
        ("time", "i8"), ("open", "f8"), ("high", "f8"),
        ("low", "f8"), ("close", "f8"), ("tick_volume", "i8"),
        ("spread", "i4"), ("real_volume", "i8"),
    ])
    data = np.zeros(n, dtype=dtype)

    price = base
    start_time = 1704067200  # 2024-01-01 00:00:00 UTC

    for i in range(n):
        o = price
        change = rng.normal(0, volatility)
        c = o + change
        h = max(o, c) + abs(rng.normal(0, volatility * 0.5))
        l = min(o, c) - abs(rng.normal(0, volatility * 0.5))

        data[i]["time"] = start_time + i * 900  # barres M15
        data[i]["open"] = round(o, 5)
        data[i]["high"] = round(h, 5)
        data[i]["low"] = round(l, 5)
        data[i]["close"] = round(c, 5)
        data[i]["tick_volume"] = rng.randint(100, 1000)
        price = c

    return data


def make_basket(symbol: str = "EURGBP", direction: str = "BUY",
                price: float = 1.2000, volume: float = 0.01) -> GridBasket:
    """Cree un basket de test avec un niveau."""
    basket = GridBasket(symbol=symbol)
    basket.direction = direction
    basket.open_bar = 0
    basket.add_level(price, volume, 0)
    return basket


# ---------------------------------------------------------------------------
# 1. test_grid_lot_calculation
# ---------------------------------------------------------------------------

class TestGridLot:
    """Verifie la progression geometrique et le cap equity."""

    def test_geometric_progression(self) -> None:
        p = {**BACKTEST_PARAMS}
        lots = [_grid_lot(i, p) for i in range(5)]
        assert lots[0] == p["base_lot"]
        for i in range(1, 5):
            expected = round(p["base_lot"] * (p["lot_multiplier"] ** i), 2)
            assert lots[i] == expected

    def test_equity_cap(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        p = {**BACKTEST_PARAMS, "assumed_leverage": 30}
        # Equity tres faible → lot doit etre cappe
        lot = _grid_lot(5, p, equity=100.0, spec=spec)
        uncapped = round(p["base_lot"] * (p["lot_multiplier"] ** 5), 2)
        assert lot <= uncapped
        assert lot >= p["base_lot"]

    def test_minimum_is_base_lot(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        p = {**BACKTEST_PARAMS, "assumed_leverage": 30}
        lot = _grid_lot(0, p, equity=10.0, spec=spec)
        assert lot == p["base_lot"]


# ---------------------------------------------------------------------------
# 2. test_virtual_tp_distance
# ---------------------------------------------------------------------------

class TestVirtualTP:
    """Verifie le TP adaptatif pour differents niveaux."""

    def test_tp_increases_with_levels(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        p = {**BACKTEST_PARAMS}
        atr = 0.0050  # assez haut pour depasser le plancher min_tp

        tp_1 = _virtual_tp_distance(atr, 1, p, spec)
        tp_3 = _virtual_tp_distance(atr, 3, p, spec)
        tp_5 = _virtual_tp_distance(atr, 5, p, spec)

        assert tp_3 > tp_1
        assert tp_5 > tp_3

    def test_tp_capped_at_bonus_cap(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        p = {**BACKTEST_PARAMS}
        atr = 0.0010

        tp_6 = _virtual_tp_distance(atr, 6, p, spec)
        tp_8 = _virtual_tp_distance(atr, 8, p, spec)
        # Au-dela du cap (5), le bonus ne devrait plus augmenter
        assert tp_6 == tp_8

    def test_min_tp(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        p = {**BACKTEST_PARAMS}
        # ATR tres faible → TP devrait etre au minimum
        tp = _virtual_tp_distance(0.00001, 1, p, spec)
        min_tp = p["min_tp_pips"] * spec["pip"]
        assert tp == min_tp


# ---------------------------------------------------------------------------
# 3. test_intrabar_path
# ---------------------------------------------------------------------------

class TestIntrabarPath:
    """Verifie l'ordre O->L->H->C vs O->H->L->C."""

    def test_bullish_candle(self) -> None:
        path = _intrabar_path(1.2000, 1.2050, 1.1980, 1.2030)
        assert len(path) == 8
        assert path[0] == 1.2000   # open
        assert path[1] == 1.1980   # low first (bullish)
        assert path[5] == 1.2050   # high
        assert path[7] == 1.2030   # close

    def test_bearish_candle(self) -> None:
        path = _intrabar_path(1.2050, 1.2070, 1.2000, 1.2010)
        assert len(path) == 8
        assert path[0] == 1.2050   # open
        assert path[1] == 1.2070   # high first (bearish)
        assert path[5] == 1.2000   # low
        assert path[7] == 1.2010   # close

    def test_doji(self) -> None:
        # close == open -> traite comme haussier
        path = _intrabar_path(1.2000, 1.2010, 1.1990, 1.2000)
        assert len(path) == 8
        assert path[0] == 1.2000   # open
        assert path[1] == 1.1990   # low first
        assert path[7] == 1.2000   # close


# ---------------------------------------------------------------------------
# 4. test_dynamic_spread
# ---------------------------------------------------------------------------

class TestDynamicSpread:
    """Verifie spread asiatique vs europeen."""

    def test_european_session(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        model = {"base_points": 12, "asian_mult": 1.8, "news_mult": 3.0}
        spread_eu = _dynamic_spread(10, 0.0010, 0.0010, spec, model)
        expected = 12 * spec["point"]
        assert abs(spread_eu - expected) < 1e-10

    def test_asian_session_higher(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        model = {"base_points": 12, "asian_mult": 1.8, "news_mult": 3.0}
        spread_eu = _dynamic_spread(10, 0.0010, 0.0010, spec, model)
        spread_asia = _dynamic_spread(3, 0.0010, 0.0010, spec, model)
        assert spread_asia > spread_eu
        assert abs(spread_asia - 12 * spec["point"] * 1.8) < 1e-10

    def test_high_volatility_increases_spread(self) -> None:
        spec = PAIR_SPECS["EURGBP"]
        model = {"base_points": 12, "asian_mult": 1.8, "news_mult": 3.0}
        spread_normal = _dynamic_spread(10, 0.0010, 0.0010, spec, model)
        spread_volatile = _dynamic_spread(10, 0.0020, 0.0010, spec, model)
        assert spread_volatile > spread_normal


# ---------------------------------------------------------------------------
# 5. test_exposure_cap
# ---------------------------------------------------------------------------

class TestExposureCap:
    """Verifie le blocage au-dela de 15%."""

    def test_low_exposure(self) -> None:
        basket = make_basket(price=1.2000, volume=0.01)
        spec = PAIR_SPECS["EURGBP"]
        pct = _exposure_pct(basket, 1000.0, spec, 30)
        # 0.01 * 100_000 * 1.2 / 30 = 40 → 40/1000 * 100 = 4%
        assert pct < 15.0

    def test_high_exposure(self) -> None:
        basket = make_basket(price=1.2000, volume=0.10)
        spec = PAIR_SPECS["EURGBP"]
        pct = _exposure_pct(basket, 1000.0, spec, 30)
        # 0.10 * 100_000 * 1.2 / 30 = 400 → 400/1000 * 100 = 40%
        assert pct > 15.0

    def test_inactive_basket(self) -> None:
        basket = GridBasket(symbol="EURGBP")
        spec = PAIR_SPECS["EURGBP"]
        pct = _exposure_pct(basket, 1000.0, spec, 30)
        assert pct == 0.0

    def test_zero_equity(self) -> None:
        basket = make_basket()
        spec = PAIR_SPECS["EURGBP"]
        pct = _exposure_pct(basket, 0.0, spec, 30)
        assert pct == 0.0


# ---------------------------------------------------------------------------
# 6. test_floating_pnl_fast
# ---------------------------------------------------------------------------

class TestFloatingPnl:
    """Verifie equivalence avec la version boucle."""

    def test_buy_profit(self) -> None:
        basket = make_basket(direction="BUY", price=1.2000, volume=0.01)
        cs = PAIR_SPECS["EURGBP"]["contract_size"]
        pnl = _floating_pnl(basket, 1.2010, cs)
        expected = (1.2010 - 1.2000) * 0.01 * 100_000
        assert abs(pnl - expected) < 0.01

    def test_buy_loss(self) -> None:
        basket = make_basket(direction="BUY", price=1.2000, volume=0.01)
        cs = PAIR_SPECS["EURGBP"]["contract_size"]
        pnl = _floating_pnl(basket, 1.1990, cs)
        assert pnl < 0

    def test_sell_profit(self) -> None:
        basket = make_basket(direction="SELL", price=1.2000, volume=0.01)
        cs = PAIR_SPECS["EURGBP"]["contract_size"]
        pnl = _floating_pnl(basket, 1.1990, cs)
        expected = (1.2000 - 1.1990) * 0.01 * 100_000
        assert abs(pnl - expected) < 0.01

    def test_multi_level_equivalence(self) -> None:
        """Verifie que p_avg donne le meme resultat que la boucle."""
        basket = GridBasket(symbol="EURGBP")
        basket.direction = "BUY"
        basket.open_bar = 0
        basket.add_level(1.2000, 0.01, 0)
        basket.add_level(1.1980, 0.014, 1)
        basket.add_level(1.1960, 0.0196, 2)

        cs = 100_000
        current = 1.1970

        # Version boucle
        pnl_loop = 0.0
        for lvl in basket.levels:
            pnl_loop += (current - lvl.price) * lvl.volume * cs

        # Version p_avg
        pnl_fast = _floating_pnl(basket, current, cs)

        assert abs(pnl_loop - pnl_fast) < 0.01

    def test_inactive(self) -> None:
        basket = GridBasket(symbol="EURGBP")
        pnl = _floating_pnl(basket, 1.2000, 100_000)
        assert pnl == 0.0


# ---------------------------------------------------------------------------
# 7. test_close_basket_with_commission
# ---------------------------------------------------------------------------

class TestCloseBasketCommission:
    """Verifie que la commission est bien deduite."""

    def test_commission_applied(self) -> None:
        ohlc = make_ohlc(100)
        basket = make_basket(direction="BUY", price=1.2000, volume=0.05)
        p = {**BACKTEST_PARAMS, "commission_per_lot": 7.0}

        cycle, net_pnl = _close_basket(
            basket, ohlc, 50, 0, "tp", close_price=1.2010, p=p,
        )

        assert cycle["total_commission"] == 0.05 * 7.0
        assert cycle["gross_profit"] > cycle["net_profit"]
        assert abs(cycle["gross_profit"] - cycle["total_commission"] - net_pnl) < 0.001

    def test_no_commission(self) -> None:
        ohlc = make_ohlc(100)
        basket = make_basket(direction="BUY", price=1.2000, volume=0.05)
        p = {**BACKTEST_PARAMS, "commission_per_lot": 0.0}

        cycle, _ = _close_basket(
            basket, ohlc, 50, 0, "tp", close_price=1.2010, p=p,
        )

        assert cycle["total_commission"] == 0.0
        assert cycle["gross_profit"] == cycle["net_profit"] - cycle["total_swap"]

    def test_close_price_in_cycle(self) -> None:
        """FIX 1.1 : close_price doit etre present dans le cycle dict."""
        ohlc = make_ohlc(100)
        basket = make_basket(direction="BUY", price=1.2000, volume=0.01)

        cycle, _ = _close_basket(basket, ohlc, 50, 0, "kill_switch", p=BACKTEST_PARAMS)

        assert "close_price" in cycle
        assert isinstance(cycle["close_price"], float)


# ---------------------------------------------------------------------------
# 8. test_atr_wilder
# ---------------------------------------------------------------------------

class TestATRWilder:
    """Verifie l'ATR contre une implementation manuelle."""

    def test_atr_basic(self) -> None:
        ohlc = make_ohlc(100)
        atr = compute_atr(ohlc["high"], ohlc["low"], ohlc["close"], 14)

        # Les 13 premieres valeurs doivent etre NaN
        assert np.isnan(atr[0])
        assert np.isnan(atr[12])
        # A partir de period-1, valeurs definies
        assert not np.isnan(atr[13])

    def test_atr_positive(self) -> None:
        ohlc = make_ohlc(200)
        atr = compute_atr(ohlc["high"], ohlc["low"], ohlc["close"], 14)
        valid = atr[~np.isnan(atr)]
        assert np.all(valid > 0)

    def test_atr_smoothing(self) -> None:
        """L'ATR Wilder doit etre plus lisse que le True Range brut."""
        ohlc = make_ohlc(200)
        atr = compute_atr(ohlc["high"], ohlc["low"], ohlc["close"], 14)
        # Calculer TR brut
        tr = np.zeros(200)
        tr[0] = ohlc["high"][0] - ohlc["low"][0]
        for i in range(1, 200):
            tr[i] = max(
                ohlc["high"][i] - ohlc["low"][i],
                abs(ohlc["high"][i] - ohlc["close"][i - 1]),
                abs(ohlc["low"][i] - ohlc["close"][i - 1]),
            )
        # La variance de l'ATR doit etre inferieure a celle du TR
        valid_atr = atr[14:]
        valid_tr = tr[14:]
        assert np.var(valid_atr) < np.var(valid_tr)


# ---------------------------------------------------------------------------
# 9. test_swap_overnight
# ---------------------------------------------------------------------------

class TestSwapOvernight:
    """Verifie le cumul de swap sur un cycle multi-jours."""

    def _swap_params(self) -> dict:
        return {**BACKTEST_PARAMS, "use_swap": True, "swap_triple_day": 2}

    def test_swap_accumulation(self) -> None:
        from analysis.backtester import _apply_overnight_swap

        basket = make_basket(direction="BUY", volume=0.05)
        baskets = {"EURGBP": basket}
        swap_rates = {"EURGBP": {"long": -4.78, "short": 1.06}}
        specs = {"EURGBP": {"tick_value": 1.0}}
        p = self._swap_params()

        # 3 nuits normales (lundi, mardi, jeudi → dow=0,1,3)
        total = 0.0
        for dow in [0, 1, 3]:
            daily = _apply_overnight_swap(baskets, swap_rates, specs, dow, p)
            total += daily

        expected = -4.78 * 0.05 * 1.0 * 3  # 3 nuits simples
        assert abs(total - expected) < 1e-6
        assert abs(basket.accumulated_swap - expected) < 1e-6

    def test_swap_triple_wednesday(self) -> None:
        from analysis.backtester import _apply_overnight_swap

        basket = make_basket(direction="BUY", volume=0.01)
        baskets = {"EURGBP": basket}
        swap_rates = {"EURGBP": {"long": -4.78, "short": 1.06}}
        specs = {"EURGBP": {"tick_value": 1.0}}
        p = self._swap_params()

        # Mercredi (dow=2) → triple swap
        daily = _apply_overnight_swap(baskets, swap_rates, specs, 2, p)
        expected = -4.78 * 0.01 * 1.0 * 3.0
        assert abs(daily - expected) < 1e-6

    def test_swap_sell_direction(self) -> None:
        from analysis.backtester import _apply_overnight_swap

        basket = make_basket(direction="SELL", volume=0.10)
        baskets = {"EURGBP": basket}
        swap_rates = {"EURGBP": {"long": -4.78, "short": 1.06}}
        specs = {"EURGBP": {"tick_value": 1.0}}
        p = self._swap_params()

        _apply_overnight_swap(baskets, swap_rates, specs, 0, p)
        expected = 1.06 * 0.10 * 1.0  # SELL → short rate (credit)
        assert abs(basket.accumulated_swap - expected) < 1e-6

    def test_swap_inactive_basket(self) -> None:
        from analysis.backtester import _apply_overnight_swap

        basket = GridBasket(symbol="EURGBP")
        baskets = {"EURGBP": basket}
        swap_rates = {"EURGBP": {"long": -4.78, "short": 1.06}}
        specs = {"EURGBP": {"tick_value": 1.0}}
        p = self._swap_params()

        total = _apply_overnight_swap(baskets, swap_rates, specs, 0, p)
        assert total == 0.0

    def test_swap_disabled(self) -> None:
        from analysis.backtester import _apply_overnight_swap

        basket = make_basket(direction="BUY", volume=0.05)
        baskets = {"EURGBP": basket}
        swap_rates = {"EURGBP": {"long": -4.78, "short": 1.06}}
        specs = {"EURGBP": {"tick_value": 1.0}}
        p = {**BACKTEST_PARAMS, "use_swap": False}

        total = _apply_overnight_swap(baskets, swap_rates, specs, 0, p)
        assert total == 0.0


# ---------------------------------------------------------------------------
# 10. test_unified_timeline
# ---------------------------------------------------------------------------

class TestUnifiedTimeline:
    """Verifie que les paires avec barres manquantes ne causent pas d'erreur."""

    def test_union_of_times(self) -> None:
        ohlc1 = make_ohlc(100, seed=1)
        ohlc2 = make_ohlc(80, seed=2)  # moins de barres

        all_data = {
            "EURGBP": {"m15": ohlc1},
            "AUDNZD": {"m15": ohlc2},
        }

        timeline = _build_unified_timeline(all_data)
        assert len(timeline) >= max(len(ohlc1), len(ohlc2))
        assert len(timeline) == len(np.unique(timeline))
        # Tri croissant
        assert np.all(np.diff(timeline) > 0)

    def test_time_index_mapping(self) -> None:
        ohlc = make_ohlc(100)
        timeline = np.array(sorted(set(ohlc["time"].tolist())))

        idx = _build_time_index(ohlc, timeline)
        # Chaque barre doit etre mappee a son propre index
        for i in range(len(ohlc)):
            assert idx[i] == i

    def test_missing_bars_return_minus_one(self) -> None:
        ohlc = make_ohlc(50)
        # Timeline avec timestamps supplementaires
        extra_times = np.array([999999999, 999999998])
        timeline = np.sort(np.concatenate([ohlc["time"], extra_times]))

        idx = _build_time_index(ohlc, timeline)
        # Les timestamps extra doivent donner -1
        missing = idx[np.isin(timeline, extra_times)]
        assert np.all(missing == -1)


# ---------------------------------------------------------------------------
# 11. test_slippage
# ---------------------------------------------------------------------------

class TestSlippage:
    """Verifie que le slippage est toujours defavorable."""

    def _slip_params(self, max_pts: int = 8, mean_pts: int = 2) -> dict:
        return {**BACKTEST_PARAMS, "slippage_max_points": max_pts,
                "slippage_mean_points": mean_pts, "slippage_news_max_points": 20}

    def test_buy_entry_slippage_up(self) -> None:
        random.seed(42)
        p = self._slip_params()
        prices = [_apply_slippage(1.2000, "BUY", True, p, 0.00001) for _ in range(100)]
        # BUY entry → prix monte (defavorable)
        assert all(pr >= 1.2000 for pr in prices)

    def test_sell_entry_slippage_down(self) -> None:
        random.seed(42)
        p = self._slip_params()
        prices = [_apply_slippage(1.2000, "SELL", True, p, 0.00001) for _ in range(100)]
        # SELL entry → prix baisse (defavorable)
        assert all(pr <= 1.2000 for pr in prices)

    def test_zero_slippage(self) -> None:
        p = self._slip_params(max_pts=0)
        price = _apply_slippage(1.2000, "BUY", True, p, 0.00001)
        assert price == 1.2000

    def test_triangular_distribution(self) -> None:
        """Le slippage doit etre concentre pres du mode (2 pts)."""
        random.seed(42)
        p = self._slip_params(max_pts=8, mean_pts=2)
        point = 0.00001
        slips = []
        for _ in range(10000):
            pr = _apply_slippage(1.2000, "BUY", True, p, point)
            slips.append((pr - 1.2000) / point)
        avg_slip = sum(slips) / len(slips)
        # Moyenne d'une triangulaire(0, 8, 2) = (0+8+2)/3 ≈ 3.33
        assert 2.5 < avg_slip < 4.5

    def test_news_slippage_higher(self) -> None:
        """Slippage pendant les news doit etre plus eleve."""
        random.seed(42)
        p = self._slip_params()
        point = 0.00001
        normal = [_apply_slippage(1.2000, "BUY", True, p, point) for _ in range(1000)]
        random.seed(42)
        news = [_apply_slippage(1.2000, "BUY", True, p, point, is_news=True) for _ in range(1000)]
        avg_normal = sum(normal) / len(normal)
        avg_news = sum(news) / len(news)
        assert avg_news > avg_normal


# ---------------------------------------------------------------------------
# 12. test_ema
# ---------------------------------------------------------------------------

class TestEMA:
    """Verifie l'EMA basique."""

    def test_ema_converges(self) -> None:
        # Donnees constantes → EMA = constante
        close = np.full(100, 1.2000)
        ema = compute_ema(close, 20)
        assert abs(ema[50] - 1.2000) < 1e-10

    def test_ema_follows_trend(self) -> None:
        close = np.linspace(1.0, 2.0, 200)
        ema = compute_ema(close, 20)
        # L'EMA doit etre en dessous d'une tendance haussiere
        valid = ema[20:]
        close_valid = close[20:]
        assert np.all(valid < close_valid)


# ---------------------------------------------------------------------------
# 13. test_rsi
# ---------------------------------------------------------------------------

class TestRSI:
    """Verifie le RSI basique."""

    def test_rsi_range(self) -> None:
        ohlc = make_ohlc(200)
        rsi = compute_rsi(ohlc["close"], 14)
        valid = rsi[14:]
        assert np.all(valid >= 0)
        assert np.all(valid <= 100)

    def test_rsi_overbought_on_uptrend(self) -> None:
        close = np.linspace(1.0, 2.0, 100)
        rsi = compute_rsi(close, 14)
        # Forte tendance haussiere → RSI > 70
        assert rsi[-1] > 70


# ---------------------------------------------------------------------------
# 14. test_resolve_broker_symbol
# ---------------------------------------------------------------------------

class _FakeSymbolInfo:
    """Simule mt5.symbol_info() pour les tests."""

    def __init__(self, name: str, visible: bool = True) -> None:
        self.name = name
        self.visible = visible
        self.spread = 8


class _FakeMT5:
    """Mock minimal du module MetaTrader5 pour tester la resolution."""

    def __init__(self, symbols: list[_FakeSymbolInfo]) -> None:
        self._symbols = {s.name: s for s in symbols}
        self._all = symbols
        self.selected: list[str] = []

    def symbol_info(self, name: str):
        return self._symbols.get(name)

    def symbols_get(self):
        return self._all

    def symbol_select(self, name: str, select: bool) -> None:
        if select:
            self.selected.append(name)


class TestResolveBrokerSymbol:
    """Verifie la resolution de symbole avec un mock MT5."""

    def test_exact_match(self) -> None:
        from analysis.data_provider import resolve_broker_symbol

        fake = _FakeMT5([_FakeSymbolInfo("EURGBP")])
        result = resolve_broker_symbol("EURGBP", _mt5=fake)
        assert result == "EURGBP"

    def test_suffix_match(self) -> None:
        from analysis.data_provider import resolve_broker_symbol

        fake = _FakeMT5([_FakeSymbolInfo("EURGBP.raw")])
        result = resolve_broker_symbol("EURGBP", broker_suffix=".raw", _mt5=fake)
        assert result == "EURGBP.raw"

    def test_pattern_match(self) -> None:
        from analysis.data_provider import resolve_broker_symbol

        fake = _FakeMT5([
            _FakeSymbolInfo("AUDNZD.raw"),
            _FakeSymbolInfo("AUDNZDm"),
        ])
        result = resolve_broker_symbol("AUDNZD", _mt5=fake)
        # Devrait choisir le plus court
        assert result == "AUDNZDm"

    def test_not_found(self) -> None:
        from analysis.data_provider import resolve_broker_symbol

        fake = _FakeMT5([_FakeSymbolInfo("USDJPY")])
        result = resolve_broker_symbol("AUDNZD", _mt5=fake)
        assert result is None

    def test_activates_invisible_symbol(self) -> None:
        from analysis.data_provider import resolve_broker_symbol

        info = _FakeSymbolInfo("NZDCAD", visible=False)
        fake = _FakeMT5([info])
        result = resolve_broker_symbol("NZDCAD", _mt5=fake)
        assert result == "NZDCAD"
        assert "NZDCAD" in fake.selected


# ---------------------------------------------------------------------------
# 15. test_build_symbol_mapping
# ---------------------------------------------------------------------------

class TestBuildSymbolMapping:
    """Verifie la construction du mapping canonique -> broker."""

    def test_all_resolved(self) -> None:
        from analysis.data_provider import build_symbol_mapping

        fake = _FakeMT5([
            _FakeSymbolInfo("EURGBP"),
            _FakeSymbolInfo("AUDNZD.raw"),
            _FakeSymbolInfo("NZDCAD"),
        ])
        mapping = build_symbol_mapping(
            ["EURGBP", "NZDCAD"], _mt5=fake,
        )
        assert mapping == {"EURGBP": "EURGBP", "NZDCAD": "NZDCAD"}

    def test_missing_symbol_excluded(self) -> None:
        from analysis.data_provider import build_symbol_mapping

        fake = _FakeMT5([_FakeSymbolInfo("EURGBP")])
        mapping = build_symbol_mapping(
            ["EURGBP", "AUDNZD"], _mt5=fake,
        )
        assert "EURGBP" in mapping
        assert "AUDNZD" not in mapping

    def test_manual_map_priority(self) -> None:
        from analysis.data_provider import build_symbol_mapping

        fake = _FakeMT5([_FakeSymbolInfo("EURGBP")])
        mapping = build_symbol_mapping(
            ["EURGBP"],
            manual_map={"EURGBP": "EURGBP-ECN"},
            _mt5=fake,
        )
        assert mapping["EURGBP"] == "EURGBP-ECN"

    def test_suffix_applied(self) -> None:
        from analysis.data_provider import build_symbol_mapping

        fake = _FakeMT5([_FakeSymbolInfo("EURGBP.raw")])
        mapping = build_symbol_mapping(
            ["EURGBP"], broker_suffix=".raw", _mt5=fake,
        )
        assert mapping["EURGBP"] == "EURGBP.raw"
