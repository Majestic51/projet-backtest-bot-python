"""
Indicateurs techniques pour le backtester.

ATR (Wilder), TRV (Trimmed Range Volatility), RSI, EMA.
Versions Python pures + variantes Numba (optionnel).
"""

import numpy as np

# Numba optionnel pour acceleration des indicateurs
try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False


# ---------------------------------------------------------------------------
# Indicateurs — versions Python pures
# ---------------------------------------------------------------------------

def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int) -> np.ndarray:
    """ATR classique (Wilder)."""
    n = len(high)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    atr = np.zeros(n)
    atr[:period] = np.nan
    atr[period - 1] = np.mean(tr[:period])
    for i in range(period, n):
        atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
    return atr


def compute_trv(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                period: int, trim_pct: float) -> np.ndarray:
    """Trimmed Range Volatility — ATR trime."""
    n = len(high)
    tr = np.zeros(n)
    tr[0] = high[0] - low[0]
    for i in range(1, n):
        tr[i] = max(
            high[i] - low[i],
            abs(high[i] - close[i - 1]),
            abs(low[i] - close[i - 1]),
        )
    trv = np.full(n, np.nan)
    trim_count = int(np.floor(period * trim_pct))
    for i in range(period - 1, n):
        window = np.sort(tr[i - period + 1: i + 1])
        trimmed = window[trim_count: period - trim_count]
        if len(trimmed) > 0:
            trv[i] = trimmed.mean()
    return trv


def compute_rsi(close: np.ndarray, period: int) -> np.ndarray:
    """RSI classique (Wilder smoothing)."""
    n = len(close)
    rsi = np.full(n, 50.0)
    delta = np.diff(close, prepend=close[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = np.zeros(n)
    avg_loss = np.zeros(n)
    avg_gain[period] = np.mean(gains[1:period + 1])
    avg_loss[period] = np.mean(losses[1:period + 1])
    for i in range(period + 1, n):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gains[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + losses[i]) / period
    for i in range(period, n):
        if avg_loss[i] == 0:
            rsi[i] = 100.0
        else:
            rs = avg_gain[i] / avg_loss[i]
            rsi[i] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def compute_ema(close: np.ndarray, period: int) -> np.ndarray:
    """EMA classique."""
    ema = np.full(len(close), np.nan)
    ema[period - 1] = np.mean(close[:period])
    k = 2.0 / (period + 1)
    for i in range(period, len(close)):
        ema[i] = close[i] * k + ema[i - 1] * (1 - k)
    return ema


# ---------------------------------------------------------------------------
# Indicateurs — versions Numba (optionnel)
# ---------------------------------------------------------------------------

if HAS_NUMBA:
    @njit(cache=True)
    def _compute_atr_numba(high, low, close, period):
        """ATR Wilder accelere par Numba."""
        n = len(high)
        tr = np.empty(n)
        tr[0] = high[0] - low[0]
        for i in range(1, n):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i - 1])
            lc = abs(low[i] - close[i - 1])
            tr[i] = max(hl, max(hc, lc))
        atr = np.empty(n)
        for j in range(period):
            atr[j] = np.nan
        s = 0.0
        for j in range(period):
            s += tr[j]
        atr[period - 1] = s / period
        for i in range(period, n):
            atr[i] = (atr[i - 1] * (period - 1) + tr[i]) / period
        return atr

    @njit(cache=True)
    def _compute_rsi_numba(close, period):
        """RSI Wilder accelere par Numba."""
        n = len(close)
        rsi = np.full(n, 50.0)
        delta = np.empty(n)
        delta[0] = 0.0
        for i in range(1, n):
            delta[i] = close[i] - close[i - 1]
        gains = np.empty(n)
        losses = np.empty(n)
        for i in range(n):
            gains[i] = delta[i] if delta[i] > 0 else 0.0
            losses[i] = -delta[i] if delta[i] < 0 else 0.0
        avg_gain = 0.0
        avg_loss = 0.0
        for i in range(1, period + 1):
            avg_gain += gains[i]
            avg_loss += losses[i]
        avg_gain /= period
        avg_loss /= period
        if avg_loss == 0:
            rsi[period] = 100.0
        else:
            rsi[period] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        for i in range(period + 1, n):
            avg_gain = (avg_gain * (period - 1) + gains[i]) / period
            avg_loss = (avg_loss * (period - 1) + losses[i]) / period
            if avg_loss == 0:
                rsi[i] = 100.0
            else:
                rsi[i] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
        return rsi

    @njit(cache=True)
    def _compute_ema_numba(close, period):
        """EMA acceleree par Numba."""
        n = len(close)
        ema = np.full(n, np.nan)
        s = 0.0
        for i in range(period):
            s += close[i]
        ema[period - 1] = s / period
        k = 2.0 / (period + 1)
        for i in range(period, n):
            ema[i] = close[i] * k + ema[i - 1] * (1.0 - k)
        return ema


def _select_atr_fn():
    """Retourne la meilleure implementation ATR disponible."""
    if HAS_NUMBA:
        return _compute_atr_numba
    return compute_atr


def _select_rsi_fn():
    """Retourne la meilleure implementation RSI disponible."""
    if HAS_NUMBA:
        return _compute_rsi_numba
    return compute_rsi


def _select_ema_fn():
    """Retourne la meilleure implementation EMA disponible."""
    if HAS_NUMBA:
        return _compute_ema_numba
    return compute_ema
