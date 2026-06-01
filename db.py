"""Read-only pulls from the shared IB pipeline PostgreSQL DB."""
import pandas as pd
import psycopg2

from config import DATABASE_URL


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


def fetch_news_sentiment(symbols=None) -> pd.DataFrame:
    """Per-article news sentiment with publish timestamp, ordered by (symbol, ts).

    `score` is `prob_pos - prob_neg` in [-1, 1] (same per-article measure the
    pipeline aggregates). Connection is read-only. Used to build the per-bar
    sentiment feature in features.py.
    """
    conn = psycopg2.connect(DATABASE_URL)
    try:
        conn.set_session(readonly=True)
        sql = (
            "SELECT a.symbol, a.ts, (s.prob_pos - s.prob_neg) AS score "
            "FROM news_sentiment s JOIN news_articles a ON a.id = s.article_id "
        )
        params = []
        if symbols:
            sql += "WHERE a.symbol = ANY(%s) "
            params.append(list(symbols))
        sql += "ORDER BY a.symbol ASC, a.ts ASC"
        with conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
            cols = [d[0] for d in cur.description]
    finally:
        conn.close()

    df = pd.DataFrame(rows, columns=cols)
    if not df.empty:
        df["score"] = df["score"].astype(float)
    return df
