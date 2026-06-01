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

## Phase 3 — QLoRA distillation of Claude → a local model
Teach a small local model to reproduce the pipeline's **Claude-quality** recommendations for
free, so the `/api/recommend_local` Ollama path stops trading quality for cost. This is
**distillation, not forecasting** — the LLM's job is the qualitative strategy write-up;
next-bar direction stays the classical-ML problem of Phase 2.

```
dataset.py    # Claude `signals` rows -> chat examples (system + bars prompt ported from
              #   the pipeline's recommend path, so the student trains on what it serves)
finetune.py   # QLoRA (unsloth + trl) on a 4-bit base -> LoRA adapter -> GGUF + Modelfile
```

### Run
```bash
pipenv install --categories finetune     # heavy GPU stack, once (CUDA required)
pipenv run python dataset.py             # -> artifacts/distill.jsonl  (whole universe)
pipenv run python dataset.py AAPL MSFT   # specific symbols
pipenv run python finetune.py            # train adapter + export GGUF/Modelfile
```

Then serve it back through the pipeline:
```bash
ollama create ib-recommender -f artifacts/gguf/Modelfile
# in python-project: LLM_PROVIDER=ollama OLLAMA_MODEL=ib-recommender python app.py
```

### Notes
- **Teacher data must exist first.** The dataset reads `signals` rows where `model LIKE 'claude%'`;
  if you've only run the local path, there's nothing to distill — run the paid recommender first.
- Trained on the bars-only `SYSTEM_PROMPT` that produced the teacher outputs. The live
  `recommend_local` adds sentiment + prior recs to its prompt; aligning those formats (or
  distilling on the richer RAG prompt) is a worthwhile follow-up.
- 4-bit 8B base + rank-16 LoRA fits an 8GB GPU. unsloth/trl APIs churn; the SFT call may need
  a one-line tweak across versions.
- **Treat results skeptically** — a distilled 8B won't match Claude; judge it on whether the
  free output is good enough to act on.
