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


def train_and_evaluate(symbols=None):
    """Train walk-forward XGBoost model; log results. `symbols` limits the universe."""
    logger.info("Building feature matrix...")
    df = build_feature_matrix(symbols=symbols)

    if df.empty:
        logger.error("No data available. Ensure ohlc_data table has >= %d bars per symbol.", FEATURE_WINDOW)
        return

    logger.info("Loaded %d feature vectors across %d symbols.", len(df), df["symbol"].nunique())

    # Feature columns
    feature_cols = ["rsi", "macd", "range_pos", "realized_vol", "atr", "returns", "news_sentiment"]
    X_cols = [c for c in feature_cols if c in df.columns]

    all_results = []
    fold_models = []

    for fold, (train_df, test_df) in enumerate(get_train_test_split(df, N_FOLDS), start=1):
        logger.info("Fold %d: train=%d, test=%d", fold, len(train_df), len(test_df))

        X_train = train_df[X_cols].fillna(0.0).values
        y_train = train_df["next_direction"].values

        X_test = test_df[X_cols].fillna(0.0).values
        y_test = test_df["next_direction"].values

        # Train XGBoost
        model = XGBClassifier(
            max_depth=5,
            learning_rate=0.1,
            n_estimators=100,
            random_state=42,
            verbosity=0,
        )
        model.fit(X_train, y_train, verbose=False)
        fold_models.append(model)

        # Evaluate
        y_pred = model.predict(X_test)
        y_pred_base = majority_class_baseline(y_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        acc_base = accuracy_score(y_test, y_pred_base)

        fold_result = {
            "fold": fold,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "baseline_accuracy": acc_base,
            "samples": len(y_test),
        }
        all_results.append(fold_result)

        logger.info(
            "  XGBoost: acc=%.3f, prec=%.3f, rec=%.3f, f1=%.3f | Baseline: acc=%.3f",
            acc, prec, rec, f1, acc_base,
        )

    # Retrain on full data for final artifact
    logger.info("Training final model on full dataset...")
    X_full = df[X_cols].fillna(0.0).values
    y_full = df["next_direction"].values
    final_model = XGBClassifier(
        max_depth=5,
        learning_rate=0.1,
        n_estimators=100,
        random_state=42,
        verbosity=0,
    )
    final_model.fit(X_full, y_full, verbose=False)

    # Save model
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    model_path = os.path.join(ARTIFACT_DIR, "predictor.pkl")
    with open(model_path, "wb") as f:
        pickle.dump({"model": final_model, "features": X_cols}, f)
    logger.info("Model saved to %s", model_path)

    # Log summary
    logger.info("\n" + "="*60)
    logger.info("Walk-Forward Results (5 folds):")
    results_df = pd.DataFrame(all_results)
    logger.info(results_df.to_string(index=False))
    logger.info("Average accuracy: %.3f (baseline: %.3f)", results_df["accuracy"].mean(), results_df["baseline_accuracy"].mean())
    logger.info("Average F1: %.3f", results_df["f1"].mean())
    logger.info("="*60)

    return final_model, X_cols


if __name__ == "__main__":
    import sys

    train_and_evaluate(symbols=sys.argv[1:] or None)
