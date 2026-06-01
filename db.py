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
