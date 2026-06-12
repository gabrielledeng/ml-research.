"""Build a QLoRA distillation dataset from Claude's stored recommendations.

Phase 3 is distillation, not forecasting: we teach a small local model to reproduce
the pipeline's Claude-quality `signals` text for free. Each teacher row becomes a chat
example whose system + user format is **ported** from the pipeline's recommend path
(SYSTEM_PROMPT + bars-only user prompt), so the student sees at inference exactly what
it trained on. No import dependency on python-project — the prompt/formatter are copied,
like the indicators in indicators.py.
"""
import json
import logging
import os

from config import DATASET_PATH, MIN_RECOMMENDATION_CHARS
from db import fetch_claude_signals

logger = logging.getLogger(__name__)

# Ported verbatim from services/recommender.py — the prompt that generated the teacher
# outputs. Keep in sync if the pipeline's prompt changes.
SYSTEM_PROMPT = """You are a quantitative trading assistant. Analyze the supplied
OHLC bars and produce a short-term strategy view (intraday to multi-day).

Cover these in order, terse and inline (no markdown headers): trend; notable
price action; strategy (long/short/wait + entry zone); risk (stop level +
invalidation); confidence (low/medium/high + one-sentence justification).

Under 200 words. Don't restate raw numbers."""


def _as_bars(ohlc_context):
    """Normalize a stored ohlc_context into a non-empty list of {t,o,h,l,c,v} bars.

    psycopg2 hands jsonb back already-parsed (list) but may also return a JSON string;
    returns None for anything that isn't a usable bar list so callers can skip bad rows.
    """
    bars = json.loads(ohlc_context) if isinstance(ohlc_context, str) else ohlc_context
    return bars if isinstance(bars, list) and bars else None


def _format_bars(ohlc_context) -> str:
    """Render stored {t,o,h,l,c,v} bars as the CSV block the pipeline feeds the model."""
    bars = _as_bars(ohlc_context)
    lines = ["timestamp,open,high,low,close,volume"]
    for b in bars:
        lines.append(f"{b['t']},{b['o']},{b['h']},{b['l']},{b['c']},{b['v']}")
    return "\n".join(lines)


def build_user_prompt(symbol: str, ohlc_context) -> str:
    """Mirror recommender._build_user_prompt, sourced from the stored OHLC context."""
    bars = _as_bars(ohlc_context)
    first, last = bars[0]["t"][:10], bars[-1]["t"][:10]
    return (
        f"Symbol: {symbol}\n"
        f"Hourly RTH bars from {first} to {last} ({len(bars)} bars):\n\n"
        f"{_format_bars(bars)}"
    )


def to_chat_example(row: dict) -> dict:
    """One signals row -> a {'messages': [...]} chat example for SFT."""
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(row["symbol"], row["ohlc_context"])},
            {"role": "assistant", "content": row["recommendation"].strip()},
        ]
    }


def examples_from_rows(rows) -> list[dict]:
    """Pure: signals rows -> chat examples, skipping truncated/empty teacher outputs."""
    examples = []
    for row in rows:
        if len((row["recommendation"] or "").strip()) < MIN_RECOMMENDATION_CHARS:
            continue
        if _as_bars(row["ohlc_context"]) is None:
            continue                         # malformed/empty OHLC context — skip
        examples.append(to_chat_example(row))
    return examples


def build_dataset(symbols=None) -> list[dict]:
    """Fetch Claude teacher rows from the DB and turn them into chat examples."""
    df = fetch_claude_signals(symbols=symbols)
    return examples_from_rows(df.to_dict("records"))


def write_jsonl(examples, path: str = DATASET_PATH) -> str:
    """Write chat examples as JSONL (one example per line) for the trainer to load."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")
    return path


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO)
    examples = build_dataset(symbols=sys.argv[1:] or None)
    if not examples:
        logger.error("No Claude signals found — run the paid recommender first to "
                     "generate teacher recommendations, then re-run.")
        raise SystemExit(1)
    path = write_jsonl(examples)
    logger.info("Wrote %d distillation examples to %s", len(examples), path)
