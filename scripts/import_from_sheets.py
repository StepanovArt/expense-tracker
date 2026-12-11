"""Importa el historial de gastos de Google Sheets a SQLite (una sola vez).

Uso, desde la raíz del proyecto con el .env cargado:
    python -m scripts.import_from_sheets            # simulación: muestra qué importaría
    python -m scripts.import_from_sheets --apply    # escribe en la base

Las fechas se leen sin formato (número de serie de Sheets), así que no importa
la configuración regional de la planilla. Las filas que no se pueden leer se
listan y NO se importan.
"""
import sys
from datetime import date, timedelta

from src.config import Config
from src.storage.db import ExpenseDB
from src.storage.sheets_client import SheetsClient

SHEETS_EPOCH = date(1899, 12, 30)


def parse_date(value):
    if isinstance(value, (int, float)):
        return SHEETS_EPOCH + timedelta(days=int(value))
    text = str(value).strip()
    try:
        return date.fromisoformat(text)
    except ValueError:
        return None


def parse_amount(value):
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(' ', '').replace(',', '.')
    try:
        return float(text)
    except ValueError:
        return None


def main():
    apply = '--apply' in sys.argv
    config = Config()
    if not config.spreadsheet_id:
        sys.exit("SPREADSHEET_ID no está definido en .env")
    db = ExpenseDB(config.db_path)
    if db.count() and '--force' not in sys.argv:
        sys.exit(f"La base ya tiene {db.count()} gastos. Usá --force para importar igual (puede duplicar).")

    sheets = SheetsClient(config.spreadsheet_id, config.sheet_name,
                          config.google_credentials_path, config.google_credentials_json)
    rows = sheets.read_rows_unformatted()

    good, bad = [], []
    for i, row in enumerate(rows, start=1):
        if len(row) < 4 or not any(str(c).strip() for c in row):
            continue
        d, amount = parse_date(row[0]), parse_amount(row[3])
        if d is None or amount is None or amount <= 0:
            bad.append((i, row))
            continue
        good.append({'fecha': d.isoformat(), 'descripcion': str(row[1]),
                     'categoria': str(row[2]), 'monto': amount})

    print(f"Filas válidas: {len(good)} · no leídas (encabezado u errores): {len(bad)}")
    for i, row in bad[:20]:
        print(f"  fila {i}: {row}")
    if apply and good:
        db.add_expenses(good, raw_message='', currency=config.currency, source='import')
        print(f"Importados {len(good)} gastos en {config.db_path}")
    elif not apply:
        print("Simulación: nada fue escrito. Repetí con --apply.")


if __name__ == '__main__':
    main()
