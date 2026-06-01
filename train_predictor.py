"""Train a price direction predictor using walk-forward validation.

Builds an XGBoost model on historical features; compares against majority-class
baseline; saves artifact.
"""
import os
import pickle
import logging

import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier

from config import ARTIFACT_DIR, FEATURE_WINDOW, N_FOLDS
from features import build_feature_matrix, get_train_test_split

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def majority_class_baseline(y_test):
    """Always predict the majority class."""
    majority = 1 if (y_test == 1).sum() >= len(y_test) / 2 else 0
    return np.full(len(y_test), majority)


def _new_model():
    """Fresh XGBoost classifier with the fixed hyperparameters used everywhere here."""
    return XGBClassifier(
        max_depth=5, learning_rate=0.1, n_estimators=100, random_state=42, verbosity=0,
    )


def walk_forward(df, X_cols, log_folds=False):
    """Walk-forward eval for the given feature set; returns a per-fold results DataFrame.

    A fresh model is trained per fold on the expanding train window and scored on the
    next chunk, so this never leaks future bars into a fold's training data.
    """
    results = []
    for fold, (train_df, test_df) in enumerate(get_train_test_split(df, N_FOLDS), start=1):
        X_train, y_train = train_df[X_cols].fillna(0.0).values, train_df["next_direction"].values
        X_test, y_test = test_df[X_cols].fillna(0.0).values, test_df["next_direction"].values

        model = _new_model()
        model.fit(X_train, y_train, verbose=False)
        y_pred = model.predict(X_test)

        results.append({
            "fold": fold,
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "baseline_accuracy": accuracy_score(y_test, majority_class_baseline(y_test)),
            "samples": len(y_test),
        })
        if log_folds:
            r = results[-1]
            logger.info(
                "Fold %d: train=%d test=%d | acc=%.3f prec=%.3f rec=%.3f f1=%.3f | baseline=%.3f",
                fold, len(train_df), len(test_df),
                r["accuracy"], r["precision"], r["recall"], r["f1"], r["baseline_accuracy"],
            )
    return pd.DataFrame(results)


def train_and_evaluate(symbols=None):
    """Train walk-forward XGBoost model; log results. `symbols` limits the universe."""
    logger.info("Building feature matrix...")
    df = build_feature_matrix(symbols=symbols)

    if df.empty:
        logger.error("No data available. Ensure ohlc_data table has >= %d bars per symbol.", FEATURE_WINDOW)
        return

    logger.info("Loaded %d feature vectors across %d symbols.", len(df), df["symbol"].nunique())

    feature_cols = ["rsi", "macd", "range_pos", "realized_vol", "atr", "returns"]
    X_cols = [c for c in feature_cols if c in df.columns]

    # Walk-forward with the full feature set.
    full = walk_forward(df, X_cols, log_folds=True)
    logger.info("\n" + "=" * 60)
    logger.info("Walk-forward (%d folds):", len(full))
    logger.info(full.to_string(index=False))
    logger.info("Avg accuracy: %.3f (baseline %.3f) | Avg F1: %.3f",
                full["accuracy"].mean(), full["baseline_accuracy"].mean(), full["f1"].mean())

    # Final model on full data for the artifact, plus feature importances.
    logger.info("Training final model on full dataset...")
    final_model = _new_model()
    final_model.fit(df[X_cols].fillna(0.0).values, df["next_direction"].values, verbose=False)

    importances = sorted(zip(X_cols, final_model.feature_importances_), key=lambda t: t[1], reverse=True)
    logger.info("Feature importances: %s", ", ".join(f"{name}={imp:.3f}" for name, imp in importances))

    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    model_path = os.path.join(ARTIFACT_DIR, "predictor.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": final_model, "features": X_cols}, f)
    logger.info("Model saved to %s", model_path)
    logger.info("=" * 60)

    return final_model, X_cols


if __name__ == "__main__":
    import sys

    train_and_evaluate(symbols=sys.argv[1:] or None)
