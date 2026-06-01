"""Unit tests for the walk-forward split helper (pure, DB-free)."""
import pandas as pd

from features import get_train_test_split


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
