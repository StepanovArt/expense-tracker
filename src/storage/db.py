"""Almacenamiento principal de gastos en SQLite.

SQLite es la fuente de verdad: las estadísticas se calculan con SQL y la
tabla tiene un esquema fijo, listo para gráficos y para migrar a Postgres.
Google Sheets queda solo como espejo opcional para mirar los datos.
"""
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS expenses (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,              -- momento del registro, UTC ISO 8601
    spent_on     TEXT NOT NULL,              -- fecha del gasto, YYYY-MM-DD (hora local)
    amount       REAL NOT NULL CHECK (amount > 0),
    currency     TEXT NOT NULL DEFAULT 'AED',
    category     TEXT NOT NULL,
    description  TEXT NOT NULL DEFAULT '',
    raw_message  TEXT,                       -- mensaje original del usuario
    source       TEXT NOT NULL DEFAULT 'telegram',  -- telegram | import
    workspace    TEXT NOT NULL DEFAULT 'personal',
    llm_call_id  INTEGER REFERENCES llm_calls(id)
);
CREATE INDEX IF NOT EXISTS idx_expenses_spent_on ON expenses(spent_on);

CREATE TABLE IF NOT EXISTS llm_calls (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL,
    model           TEXT,
    prompt_version  TEXT,
    input           TEXT,
    output          TEXT,
    latency_ms      INTEGER,
    ok              INTEGER NOT NULL,
    error           TEXT
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class ExpenseDB:
    """Acceso a la base SQLite de gastos."""

    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.execute('PRAGMA foreign_keys = ON')
        return conn

    def log_llm_call(self, model: str, prompt_version: str, input_text: str,
                     output_text: str, latency_ms: int, ok: bool, error: str = '') -> int:
        with self._connect() as conn:
            cur = conn.execute(
                'INSERT INTO llm_calls (created_at, model, prompt_version, input, output, latency_ms, ok, error) '
                'VALUES (?, ?, ?, ?, ?, ?, ?, ?)',
                (_utc_now(), model, prompt_version, input_text, output_text, latency_ms, int(ok), error),
            )
            return cur.lastrowid

    def add_expenses(self, expenses: list, raw_message: str = '', currency: str = 'AED',
                     source: str = 'telegram', llm_call_id: int = None) -> list:
        """Guarda gastos ya validados (dicts con monto, categoria, fecha, descripcion)."""
        created = _utc_now()
        ids = []
        with self._connect() as conn:
            for e in expenses:
                cur = conn.execute(
                    'INSERT INTO expenses (created_at, spent_on, amount, currency, category, description, '
                    'raw_message, source, llm_call_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)',
                    (created, e['fecha'], float(e['monto']), currency, e['categoria'],
                     e.get('descripcion', ''), raw_message, source, llm_call_id),
                )
                ids.append(cur.lastrowid)
        return ids

    def count(self) -> int:
        with self._connect() as conn:
            return conn.execute('SELECT COUNT(*) FROM expenses').fetchone()[0]

    def total(self, start: date, end: date) -> float:
        """Suma de gastos con start <= fecha <= end."""
        with self._connect() as conn:
            row = conn.execute(
                'SELECT COALESCE(SUM(amount), 0) FROM expenses WHERE spent_on BETWEEN ? AND ?',
                (start.isoformat(), end.isoformat()),
            ).fetchone()
        return float(row[0])

    def by_category(self, start: date, end: date) -> dict:
        with self._connect() as conn:
            rows = conn.execute(
                'SELECT category, SUM(amount) AS s FROM expenses WHERE spent_on BETWEEN ? AND ? '
                'GROUP BY category ORDER BY s DESC',
                (start.isoformat(), end.isoformat()),
            ).fetchall()
        return {cat: float(s) for cat, s in rows}


def week_bounds(today: date) -> tuple:
    """Semana calendario lunes–domingo que contiene `today`."""
    start = today - timedelta(days=today.weekday())
    return start, start + timedelta(days=6)


def month_bounds(today: date) -> tuple:
    start = today.replace(day=1)
    next_month = (start + timedelta(days=32)).replace(day=1)
    return start, next_month - timedelta(days=1)


def summary(db: ExpenseDB, today: date) -> dict:
    """Totales de la semana y del mes actuales. La semana NO se recorta por el mes."""
    w_start, w_end = week_bounds(today)
    m_start, m_end = month_bounds(today)
    return {
        'week_total': db.total(w_start, w_end),
        'month_total': db.total(m_start, m_end),
        'by_category': db.by_category(m_start, m_end),
        'week_start': w_start,
        'week_end': w_end,
    }
