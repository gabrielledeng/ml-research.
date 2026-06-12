"""Unit tests for the Phase 3 distillation dataset builder (pure, DB-free)."""
from config import MIN_RECOMMENDATION_CHARS
from dataset import (SYSTEM_PROMPT, _format_bars, build_user_prompt,
                     examples_from_rows, to_chat_example)

BARS = [
    {"t": "2026-05-01T09:30:00+00:00", "o": 10.0, "h": 11.0, "l": 9.5, "c": 10.5, "v": 1000},
    {"t": "2026-05-01T10:30:00+00:00", "o": 10.5, "h": 11.5, "l": 10.0, "c": 11.0, "v": 1200},
]
GOOD_REC = "x" * MIN_RECOMMENDATION_CHARS


def _row(symbol="AAPL", bars=BARS, rec=GOOD_REC):
    return {"symbol": symbol, "ohlc_context": bars, "recommendation": rec, "model": "claude-sonnet-4-6"}


def test_format_bars_has_header_and_one_line_per_bar():
    out = _format_bars(BARS)
    lines = out.splitlines()
    assert lines[0] == "timestamp,open,high,low,close,volume"
    assert len(lines) == len(BARS) + 1
    assert lines[1] == "2026-05-01T09:30:00+00:00,10.0,11.0,9.5,10.5,1000"


def test_format_bars_accepts_json_string():
    import json
    assert _format_bars(json.dumps(BARS)) == _format_bars(BARS)


def test_user_prompt_includes_symbol_dates_and_count():
    prompt = build_user_prompt("AAPL", BARS)
    assert "Symbol: AAPL" in prompt
    assert "2026-05-01 to 2026-05-01" in prompt
    assert f"({len(BARS)} bars)" in prompt
    assert "timestamp,open,high,low,close,volume" in prompt


def test_chat_example_shape_and_roles():
    ex = to_chat_example(_row())
    roles = [m["role"] for m in ex["messages"]]
    assert roles == ["system", "user", "assistant"]
    assert ex["messages"][0]["content"] == SYSTEM_PROMPT
    assert ex["messages"][2]["content"] == GOOD_REC


def test_assistant_content_is_stripped():
    ex = to_chat_example(_row(rec=f"  {GOOD_REC}  "))
    assert ex["messages"][2]["content"] == GOOD_REC


def test_examples_from_rows_skips_short_and_empty():
    rows = [
        _row(rec=GOOD_REC),          # kept
        _row(rec="too short"),       # dropped: under MIN_RECOMMENDATION_CHARS
        _row(rec=""),                # dropped: empty
        _row(rec=None),              # dropped: null teacher output
    ]
    examples = examples_from_rows(rows)
    assert len(examples) == 1
    assert examples[0]["messages"][2]["content"] == GOOD_REC


def test_examples_from_rows_skips_malformed_ohlc_context():
    rows = [
        _row(),                              # kept
        _row(bars={"oops": 1}),              # dict, not a bar list -> skip
        _row(bars=[]),                       # empty -> skip
    ]
    assert len(examples_from_rows(rows)) == 1
