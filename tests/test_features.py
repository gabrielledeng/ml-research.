"""Unit tests for the pure feature helpers: per-bar news sentiment + walk-forward split.

Both are DB-free, so these run without a database (importing `features` only needs
`psycopg2` importable, not a live connection).
"""
import numpy as np
import pandas as pd
import pytest

from config import NEWS_WINDOW_HOURS
from features import _news_sentiment_at, get_train_test_split


def _news_ts(base, hours_before):
    """datetime64[ns] array for articles published `hours_before` (list) before `base`."""
    series = pd.Series([base - pd.Timedelta(hours=h) for h in hours_before])
    return pd.to_datetime(series, utc=True).dt.tz_convert(None).values


BASE = pd.Timestamp("2026-01-10 15:00", tz="UTC")
BAR = np.datetime64(BASE.tz_convert(None))


# --- _news_sentiment_at ---------------------------------------------------

def test_no_news_is_neutral():
    empty = np.empty(0, dtype="datetime64[ns]")
    assert _news_sentiment_at(empty, np.empty(0), BAR) == 0.0


def test_single_recent_article_returns_its_score():
    ts = _news_ts(BASE, [1])
    assert _news_sentiment_at(ts, np.array([0.8]), BAR) == pytest.approx(0.8)


def test_future_articles_are_excluded_no_lookahead():
    # An article published *after* the bar must never influence it.
    ts = _news_ts(BASE, [-1])  # 1h in the future
    assert _news_sentiment_at(ts, np.array([1.0]), BAR) == 0.0


def test_stale_articles_beyond_window_excluded():
    ts = _news_ts(BASE, [NEWS_WINDOW_HOURS + 1])
    assert _news_sentiment_at(ts, np.array([1.0]), BAR) == 0.0


def test_recency_weighting_favours_newer_news():
    # Newer +1 should dominate older -1 under exponential decay -> net positive.
    ts = _news_ts(BASE, [1, 6])
    val = _news_sentiment_at(ts, np.array([1.0, -1.0]), BAR)
    assert 0.0 < val < 1.0


def test_mixed_window_only_aggregates_eligible_articles():
    # recent +1.0, future +1.0 (excluded), stale -1.0 (excluded) -> just the recent one.
    ts = _news_ts(BASE, [1, -1, NEWS_WINDOW_HOURS + 5])
    val = _news_sentiment_at(ts, np.array([1.0, 1.0, -1.0]), BAR)
    assert val == pytest.approx(1.0)


def test_score_clipped_to_unit_range():
    ts = _news_ts(BASE, [1, 2])
    assert _news_sentiment_at(ts, np.array([5.0, 5.0]), BAR) == pytest.approx(1.0)
    assert _news_sentiment_at(ts, np.array([-5.0, -5.0]), BAR) == pytest.approx(-1.0)


# --- get_train_test_split -------------------------------------------------

def _shuffled_frame(n=12):
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="h"),
        "next_direction": [0, 1] * (n // 2),
    })
    return df.sample(frac=1, random_state=1)  # shuffle to prove the internal sort


def test_split_folds_are_chronological():
    folds = list(get_train_test_split(_shuffled_frame(), n_folds=3))
    assert len(folds) == 3
    for train_df, test_df in folds:
        assert train_df["timestamp"].max() <= test_df["timestamp"].min()


def test_split_is_walk_forward_expanding_train():
    sizes = [len(tr) for tr, _ in get_train_test_split(_shuffled_frame(), n_folds=3)]
    assert sizes == sorted(sizes)  # each fold trains on >= the previous fold's window


def test_empty_frame_yields_no_folds():
    assert list(get_train_test_split(pd.DataFrame(), n_folds=3)) == []
