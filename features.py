"""Feature engineering for price prediction model.

Builds a feature matrix with strict no-look-ahead semantics: at each bar t,
features use only data up to bar t; labels are next-bar returns (bar t+1).
"""
import numpy as np
import pandas as pd

from config import FEATURE_WINDOW, NEWS_DECAY_TAU_HOURS, NEWS_WINDOW_HOURS
from db import fetch_news_sentiment, fetch_ohlc
from indicators import atr, macd_hist, range_position, realized_vol, rsi


def _news_sentiment_at(news_ts, news_scores, bar_ts) -> float:
    """Recency-weighted news score for one bar, using only articles published at
    or before the bar (no look-ahead). Exp decay (τ) over a trailing window, same
    shape as the pipeline's aggregate_sentiment. 0.0 = neutral / no news in window.

    `news_ts`/`bar_ts` are numpy datetime64; age is computed unit-safe via timedelta64.
    """
    if news_ts.size == 0:
        return 0.0
    age_h = (bar_ts - news_ts) / np.timedelta64(1, "h")
    mask = (age_h >= 0) & (age_h <= NEWS_WINDOW_HOURS)
    if not mask.any():
        return 0.0
    w = np.exp(-age_h[mask] / NEWS_DECAY_TAU_HOURS)
    den = w.sum()
    if den == 0.0:
        return 0.0
    return float(np.clip((w * news_scores[mask]).sum() / den, -1.0, 1.0))


def build_feature_matrix(pool=None, symbols=None) -> pd.DataFrame:
    """Build a feature matrix from OHLC data with no look-ahead bias.

    Args:
        pool: Optional asyncpg pool (unused here, for API consistency).
        symbols: Optional list of symbols to include. If None, fetch all.

    Returns:
        DataFrame with columns: symbol, timestamp, close, rsi, macd, range_pos,
        realized_vol, atr, returns, news_sentiment, next_direction, next_return.
    """
    df = fetch_ohlc(symbols=symbols)

    if df.empty:
        return pd.DataFrame()

    news = fetch_news_sentiment(symbols=symbols)

    rows = []

    for symbol in df["symbol"].unique():
        sym_df = df[df["symbol"] == symbol].reset_index(drop=True)

        closes = sym_df["close"].tolist()
        bars = sym_df[["high", "low", "close"]].to_dict("records")
        bar_ts = pd.to_datetime(sym_df["timestamp"], utc=True).dt.tz_convert(None).values

        sym_news = news[news["symbol"] == symbol] if not news.empty else news
        news_ts = (
            pd.to_datetime(sym_news["ts"], utc=True).dt.tz_convert(None).values
            if not sym_news.empty else np.empty(0, dtype="datetime64[ns]")
        )
        news_scores = sym_news["score"].to_numpy(dtype=float) if not sym_news.empty else np.empty(0)

        # Process each bar starting from FEATURE_WINDOW, ending before the last bar
        # (need at least one future bar for the label)
        for i in range(FEATURE_WINDOW, len(sym_df) - 1):
            # Features use data up to bar i (inclusive)
            hist_closes = closes[:i+1]
            hist_bars = bars[:i+1]

            row = {
                "symbol": symbol,
                "timestamp": sym_df.iloc[i]["timestamp"],
                "close": closes[i],
                "rsi": rsi(hist_closes),
                "macd": macd_hist(hist_closes),
                "range_pos": range_position(hist_closes),
                "realized_vol": realized_vol(hist_closes),
                "atr": atr(hist_bars),
                "news_sentiment": _news_sentiment_at(news_ts, news_scores, bar_ts[i]),
            }

            # Raw returns at bar i (log return from i-1 to i)
            if i > 0:
                row["returns"] = (closes[i] - closes[i-1]) / closes[i-1]
            else:
                row["returns"] = 0.0

            # Label: next-bar direction and return (bar i+1)
            next_close = closes[i+1]
            next_ret = (next_close - closes[i]) / closes[i]
            row["next_return"] = next_ret
            row["next_direction"] = 1 if next_ret > 0 else 0  # 1=up, 0=down

            rows.append(row)

    return pd.DataFrame(rows)


def get_train_test_split(df: pd.DataFrame, n_folds: int = 5):
    """Walk-forward split for time-series data.

    Yields (train_df, test_df) tuples for each fold, where test set is always
    chronologically after train set.

    Args:
        df: Feature matrix with timestamp column.
        n_folds: Number of walk-forward folds.

    Yields:
        (train_df, test_df) tuples.
    """
    if df.empty:
        return

    # Sort globally by time so folds are chronological across the whole universe.
    # build_feature_matrix emits rows grouped per-symbol, so an index split would
    # otherwise put whole symbols (not earlier time → later time) in each fold.
    df = df.sort_values("timestamp").reset_index(drop=True)

    n_total = len(df)
    fold_size = n_total // (n_folds + 1)

    for fold in range(n_folds):
        train_end = fold_size * (fold + 1)
        test_end = min(fold_size * (fold + 2), n_total)

        train_df = df.iloc[:train_end].copy()
        test_df = df.iloc[train_end:test_end].copy()

        if not test_df.empty:
            yield train_df, test_df
