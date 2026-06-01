"""Read-only pulls from the shared IB pipeline PostgreSQL DB."""
import pandas as pd
import psycopg2

from config import CLAUDE_MODEL_PREFIX, DATABASE_URL


def fetch_ohlc(symbols=None) -> pd.DataFrame:
    """Hourly OHLC bars ordered by (symbol, timestamp). Connection is read-only."""
    conn = psycopg2.connect(DATABASE_URL)
    try:
        conn.set_session(readonly=True)
        sql = "SELECT symbol, timestamp, open, high, low, close, volume FROM ohlc_data "
        params = []
        if symbols:
            sql += "WHERE symbol = ANY(%s) "
            params.append(list(symbols))
        sql += "ORDER BY symbol ASC, timestamp ASC"
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    finally:
        conn.close()

    df = pd.DataFrame(rows, columns=cols)
    for c in ("open", "high", "low", "close"):
        df[c] = df[c].astype(float)
    df["volume"] = df["volume"].astype("int64")
    return df


def fetch_claude_signals(symbols=None) -> pd.DataFrame:
    """Stored Claude recommendations for QLoRA distillation, ordered by timestamp.

    Columns: symbol, ohlc_context (list of {t,o,h,l,c,v}), recommendation, model.
    Read-only. Keeps only Claude-produced rows with a non-empty recommendation and
    OHLC context — these are the teacher examples the local student learns to mimic.
    """
    conn = psycopg2.connect(DATABASE_URL)
    try:
        conn.set_session(readonly=True)
        sql = (
            "SELECT symbol, ohlc_context, recommendation, model "
            "FROM signals "
            "WHERE model LIKE %s "
            "  AND recommendation IS NOT NULL AND length(trim(recommendation)) > 0 "
            "  AND ohlc_context IS NOT NULL "
        )
        params = [f"{CLAUDE_MODEL_PREFIX}%"]
        if symbols:
            sql += "AND symbol = ANY(%s) "
            params.append(list(symbols))
        sql += "ORDER BY timestamp ASC"
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    finally:
        conn.close()

    return pd.DataFrame(rows, columns=cols)
