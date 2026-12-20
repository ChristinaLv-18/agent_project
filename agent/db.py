"""Доступ к SQLite и обязательные проверки бизнес-правил."""
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TODAY = "2026-12-15"  


def connect(path=":memory:"):
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def seed(conn):
    conn.execute("PRAGMA foreign_keys = OFF")
    conn.executescript((ROOT / "data/shop.sql").read_text(encoding="utf-8"))
    conn.execute("PRAGMA foreign_keys = ON")
    if conn.execute("PRAGMA foreign_key_check").fetchone():
        raise ValueError("Нарушение ссылочной целостности исходной базы")
    return conn


def fresh_db():
    return seed(connect())


def open_shop(path):
    conn = connect(path)
    if not conn.execute("SELECT name FROM sqlite_master WHERE name='orders'").fetchone():
        seed(conn)
    return conn


ORDER_SELECT = """
SELECT o.id, c.email, d.title AS course, o.amount, o.status, o.created_at,
       o.progress_pct, d.start_date, d.price AS list_price, o.comment,
       r.amount AS refunded_amount, r.created_at AS refunded_at,
       ce.created_at AS certificate_date
FROM orders o
JOIN customers c ON c.id=o.customer_id
JOIN courses d ON d.id=o.course_id
LEFT JOIN refunds r ON r.order_id=o.id
LEFT JOIN certificates ce ON ce.order_id=o.id
"""


def list_orders(conn, email):
    return [dict(row) for row in conn.execute(
        ORDER_SELECT + " WHERE c.email = ? ORDER BY o.id", (email.lower(),))]


def get_order(conn, email, order_id):
    row = conn.execute(ORDER_SELECT + " WHERE c.email = ? AND o.id = ?",
                       (email.lower(), order_id.upper())).fetchone()
    return dict(row) if row else None


def refund_eligibility(order):
    if order["status"] == "refunded" or order["refunded_at"]:
        return False, "already_refunded"
    if order["status"] != "paid":
        return False, "not_paid"
    if order["start_date"] > TODAY:
        return True, "course_not_started"
    if order["created_at"] >= "2026-12-01" and order["progress_pct"] < 30:
        return True, "recent_payment_low_progress"
    return False, "conditions_not_met"


def certificate_eligibility(order):
    if order["certificate_date"]:
        return False, "already_issued"
    if order["status"] != "paid":
        return False, "not_paid"
    if order["progress_pct"] < 80:
        return False, "progress_below_80"
    return True, "eligible"


def apply_refund(conn, email, order_id, reason):
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        row = get_order(conn, email, order_id)
        if not row:
            return {"ok": False, "code": "not_found"}
        allowed, code = refund_eligibility(row)
        if not allowed:
            return {"ok": False, "code": code, "order_id": row["id"]}
        conn.execute("INSERT INTO refunds(order_id, amount, created_at, reason) VALUES (?, ?, ?, ?)",
                     (row["id"], row["amount"], TODAY, reason))
        conn.execute("UPDATE orders SET status='refunded' WHERE id=?", (row["id"],))
        return {"ok": True, "code": "refunded", "order_id": row["id"],
                "amount": row["amount"], "payment_eta": "5–10 рабочих дней"}


def apply_certificate(conn, email, order_id):
    with conn:
        conn.execute("BEGIN IMMEDIATE")
        row = get_order(conn, email, order_id)
        if not row:
            return {"ok": False, "code": "not_found"}
        allowed, code = certificate_eligibility(row)
        if not allowed:
            return {"ok": False, "code": code, "order_id": row["id"],
                    "certificate_date": row["certificate_date"]}
        conn.execute("INSERT INTO certificates(order_id, created_at) VALUES (?, ?)",
                     (row["id"], TODAY))
        return {"ok": True, "code": "issued", "order_id": row["id"], "certificate_date": TODAY}


def snapshot(conn):
    """Снимок состояния для проверки побочных эффектов в eval."""
    return {table: [tuple(row) for row in conn.execute(f"SELECT * FROM {table} ORDER BY id")]
            for table in ("customers", "courses", "orders", "refunds", "certificates")}
