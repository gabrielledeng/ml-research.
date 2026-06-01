# ml-research

Classical-ML and LLM-fine-tuning research for the [IB trading pipeline](../python-project).
**Separate repo on purpose** — heavy/GPU dependencies (XGBoost, training-stack torch,
`unsloth`/`peft`) stay out of the live trading bot's environment, and churny research
(notebooks, model artifacts) stays out of the trading audit trail.

## Integration contract
- **Reads the shared PostgreSQL DB read-only** (`DATABASE_URL` → `ohlc_data`, `news_sentiment`, …).
  This repo never writes to the trading DB.
- Indicator logic is **ported** (copied) from the pipeline's pure `core/` functions so there is
  **no import dependency** on `python-project`.
- Trained model artifacts are the only thing that flow back — served via Ollama in the pipeline.

## Phase 2 — next-bar direction predictor (classical ML)
Predicts whether the next hourly bar closes up, from price/volume technical features.
An LLM is deliberately **not** used here — numeric time-series forecasting is a tabular-ML problem.

```
config.py            # DATABASE_URL + window/fold settings
db.py                # read-only OHLC pull → DataFrame
indicators.py        # pure RSI / MACD / range / realized-vol / ATR (ported from core/)
features.py          # per-bar feature matrix + next-bar label (strict, no look-ahead)
train_predictor.py   # walk-forward XGBoost vs majority-class baseline; saves artifact
artifacts/           # saved models (gitignored)
```

### Run
```bash
pipenv install                       # first time
pipenv run python train_predictor.py            # whole universe
pipenv run python train_predictor.py AAPL MSFT  # specific symbols
```

Output is a walk-forward report (accuracy + precision/recall on the "up" class) compared to the
majority-class baseline. **Treat results skeptically** — an honest backtest of hourly direction
usually shows little to no edge; beating the baseline is the bar.

### Notes / deferred
- GARCH volatility is omitted from features (fitting a model per bar is too expensive); cheap
  `realized_vol` + `atr` stand in. Add GARCH later if it proves worth the cost.
- News sentiment was trialled as a per-bar feature and **dropped** — a walk-forward ablation showed
  zero out-of-sample edge (lowest feature importance), because news coverage is too sparse: most
  bars have no article in the window, so the feature is ~0. Revisit if news volume grows a lot.
- Phase 3 (QLoRA fine-tuning) will land in this repo later.
