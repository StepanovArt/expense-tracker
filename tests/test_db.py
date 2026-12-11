"""Tests para src/storage/db.py: totales de semana y mes."""
from datetime import date

from src.storage.db import ExpenseDB, summary, week_bounds, month_bounds


def _e(fecha, monto, cat='Comida'):
    return {'fecha': fecha, 'monto': monto, 'categoria': cat, 'descripcion': 'x'}


def test_week_bounds_monday_to_sunday():
    assert week_bounds(date(2026, 12, 11)) == (date(2026, 12, 7), date(2026, 12, 13))


def test_month_bounds_december():
    assert month_bounds(date(2026, 12, 11)) == (date(2026, 12, 1), date(2026, 12, 31))


def test_week_crossing_month_is_not_cut(tmp_path):
    # Semana 28.12.2026 – 03.01.2027: el gasto de diciembre cuenta en la semana de enero
    db = ExpenseDB(str(tmp_path / 't.db'))
    db.add_expenses([_e('2026-12-29', 100), _e('2027-01-02', 50)])
    s = summary(db, date(2027, 1, 2))
    assert s['week_total'] == 150
    assert s['month_total'] == 50


def test_summary_by_category_sorted(tmp_path):
    db = ExpenseDB(str(tmp_path / 't.db'))
    db.add_expenses([_e('2026-12-10', 20, 'Ocio'), _e('2026-12-11', 80, 'Comida'), _e('2026-11-30', 999)])
    s = summary(db, date(2026, 12, 11))
    assert s['month_total'] == 100
    assert list(s['by_category']) == ['Comida', 'Ocio']


def test_llm_call_logged_and_linked(tmp_path):
    db = ExpenseDB(str(tmp_path / 't.db'))
    call_id = db.log_llm_call('gemini-x', 'v2', 'taxi 25', '[...]', 120, True)
    ids = db.add_expenses([_e('2026-12-11', 25)], raw_message='taxi 25', llm_call_id=call_id)
    assert call_id == 1 and ids == [1]
