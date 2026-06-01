"""Ported indicator functions from python-project/core for ML feature engineering.

Pure compute, no DB/IB dependencies. These are used to build feature matrices
for the price prediction model.
"""
import logging

import numpy as np

logger = logging.getLogger(__name__)

_MIN_BARS_GARCH = 50


def ema(values: list[float], period: int) -> list[float]:
    """Exponential moving average."""
    k = 2 / (period + 1)
    out = [values[0]]
    for v in values[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def rsi(closes: list[float], period: int = 14) -> float:
    """Relative Strength Index (14-period default)."""
    if len(closes) < period + 1:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
    if avg_l == 0:
        return 50.0 if avg_g == 0 else 100.0
    rs = avg_g / avg_l
    return 100.0 - (100.0 / (1.0 + rs))


def macd_hist(closes: list[float]) -> float:
    """MACD histogram: (EMA12-EMA26) - signal(9)."""
    if len(closes) < 35:
        return 0.0
    ema12 = ema(closes, 12)
    ema26 = ema(closes, 26)
    macd_line = [a - b for a, b in zip(ema12, ema26)]
    signal_line = ema(macd_line, 9)
    return macd_line[-1] - signal_line[-1]


def range_position(closes: list[float], lookback: int = 20) -> float:
    """Normalized position of last close within [min, max] of lookback window."""
    window = closes[-lookback:]
    lo, hi = min(window), max(window)
    if hi == lo:
        return 0.5
    return (closes[-1] - lo) / (hi - lo)


def garch_vol(closes: list[float]) -> float:
    """Next-bar conditional σ from GARCH(1,1) on log returns."""
    if len(closes) < _MIN_BARS_GARCH:
        return 0.0
    from arch import arch_model  # lazy: only the GARCH path needs the heavy arch/scipy stack

    arr = np.asarray(closes, dtype=float)
    if np.any(arr <= 0):
        return 0.0
    returns = np.diff(np.log(arr)) * 100
    if np.std(returns) == 0:
        return 0.0
    try:
        model = arch_model(returns, vol="GARCH", p=1, q=1, mean="Zero", rescale=False)
        res = model.fit(disp="off", show_warning=False)
        forecast = res.forecast(horizon=1, reindex=False)
        return float(np.sqrt(forecast.variance.values[-1, 0])) / 100
    except Exception as e:
        logger.warning("GARCH fit failed (%d closes): %s", len(closes), e)
        return 0.0


def realized_vol(closes: list[float]) -> float:
    """Unconditional σ — stdev of log returns."""
    if len(closes) < 2:
        return 0.0
    arr = np.asarray(closes, dtype=float)
    if np.any(arr <= 0):
        return 0.0
    return float(np.std(np.diff(np.log(arr))))


def atr(bars: list[dict], period: int = 14) -> float:
    """Wilder-smoothed Average True Range."""
    if len(bars) < period + 1:
        return 0.0
    trs: list[float] = []
    for i in range(1, len(bars)):
        h = float(bars[i]["high"])
        l = float(bars[i]["low"])
        prev_c = float(bars[i - 1]["close"])
        trs.append(max(h - l, abs(h - prev_c), abs(l - prev_c)))
    val = sum(trs[:period]) / period
    for tr in trs[period:]:
        val = (val * (period - 1) + tr) / period
    return val
