import sqlite3, time
from .config import DATA

DB = DATA / "queries.db"


def _conn():
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS q(ts REAL, question TEXT, cfg TEXT, retrieve_ms REAL,
                 generate_ms REAL, total_ms REAL, in_tok INT, out_tok INT, cost REAL, found INT)""")
    return c


def log(question, cfg, r_ms, g_ms, i, o, cost, found):
    with _conn() as c:
        c.execute("INSERT INTO q VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (time.time(), question, cfg, r_ms, g_ms, r_ms + g_ms, i, o, cost, int(found)))


def stats():
    with _conn() as c:
        n, ms, cost, found = c.execute("SELECT COUNT(*), AVG(total_ms), AVG(cost), AVG(found) FROM q").fetchone()
        lat = sorted(r[0] for r in c.execute("SELECT total_ms FROM q"))
    p95 = lat[int(0.95 * (len(lat) - 1))] if lat else None
    return {"queries": n, "avg_ms": ms, "p95_ms": p95, "avg_cost_usd": cost, "answer_rate": found}