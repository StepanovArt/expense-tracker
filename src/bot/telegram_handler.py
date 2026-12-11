"""Handlers del bot de Telegram."""
import asyncio
import logging
import time
from datetime import date, datetime
from zoneinfo import ZoneInfo

from telegram import Update
from telegram.ext import ContextTypes

from src.llm.prompt_builder import build_prompt, PROMPT_VERSION
from src.llm.base import LLMConnector
from src.storage.db import ExpenseDB, summary
from src.utils.validators import validate_expense_list
from src.utils.exceptions import (
    OllamaConnectionError,
    OllamaInvalidJSONError,
    GeminiConnectionError,
    GeminiInvalidJSONError,
)


logger = logging.getLogger('telegram-bot-gastos-llm')

_MONTHS_ES = [
    '', 'enero', 'febrero', 'marzo', 'abril', 'mayo', 'junio',
    'julio', 'agosto', 'septiembre', 'octubre', 'noviembre', 'diciembre'
]


def today_local(bot_data: dict) -> date:
    """Fecha de hoy en la zona horaria del usuario, no la del servidor."""
    return datetime.now(ZoneInfo(bot_data['timezone'])).date()


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text(
        "¡Hola! 👋\n\n"
        "Escribime tus gastos como quieras y los registro.\n\n"
        "📝 Ejemplos:\n"
        "• \"super 45\"\n"
        "• \"taxi 12 ayer\"\n"
        "• \"spotify y chatgpt 30 en total\"\n\n"
        "/semana — gastos de esta semana\n"
        "/mes — gastos de este mes por categoría\n"
        "/help — categorías"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    categories = context.bot_data.get('categories', [])
    descriptions = context.bot_data.get('category_descriptions', {})
    lines = '\n'.join(
        f'• {c} — {descriptions[c]}' if c in descriptions else f'• {c}' for c in categories
    )
    await update.message.reply_text(
        f"ℹ️ Ayuda\n\n📂 Categorías:\n{lines}\n\n"
        "💡 No hace falta escribir la categoría. Sin fecha asume hoy.\n"
        "/semana y /mes muestran los totales."
    )


async def week_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    db: ExpenseDB = context.bot_data['db']
    today = today_local(context.bot_data)
    stats = await asyncio.to_thread(summary, db, today)
    currency = context.bot_data['currency']
    w_cats = await asyncio.to_thread(db.by_category, stats['week_start'], stats['week_end'])
    lines = [
        f"📅 Semana {stats['week_start']:%d.%m}–{stats['week_end']:%d.%m}: "
        f"{currency} {stats['week_total']:,.2f}"
    ]
    for cat, amount in w_cats.items():
        lines.append(f"  • {cat}: {currency} {amount:,.2f}")
    await update.message.reply_text('\n'.join(lines))


async def month_command(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    db: ExpenseDB = context.bot_data['db']
    today = today_local(context.bot_data)
    stats = await asyncio.to_thread(summary, db, today)
    await update.message.reply_text(
        "📊 Totales" + format_stats(stats, today, context.bot_data['currency'])
    )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Flujo: prompt → LLM → validar → SQLite → espejo en Sheets → respuesta con totales."""
    user_message = update.message.text
    bot_data = context.bot_data
    llm: LLMConnector = bot_data['llm_connector']
    db: ExpenseDB = bot_data['db']
    currency = bot_data['currency']
    today = today_local(bot_data)

    logger.info(f"Mensaje del usuario {update.effective_user.id}: {user_message}")
    await update.message.chat.send_action(action="typing")

    prompt = build_prompt(user_message, bot_data['categories'],
                          bot_data.get('category_descriptions', {}), today=today)

    # 1. LLM (llamada bloqueante → hilo aparte para no frenar el bot)
    llm.last_raw = ''
    started = time.monotonic()
    try:
        expenses = await asyncio.to_thread(llm.generate, prompt)
        llm_error = ''
    except (OllamaConnectionError, GeminiConnectionError, OllamaInvalidJSONError, GeminiInvalidJSONError) as e:
        expenses, llm_error = None, str(e)
    latency_ms = int((time.monotonic() - started) * 1000)

    # 2. Registrar la llamada: base para mejorar el prompt más adelante
    llm_call_id = await asyncio.to_thread(
        db.log_llm_call, llm.model_name, PROMPT_VERSION, user_message,
        llm.last_raw, latency_ms, expenses is not None, llm_error,
    )

    if expenses is None:
        await update.message.reply_text(
            "❌ No pude entender o procesar el mensaje.\n"
            f"🔧 {llm_error[:200]}\n\n💡 Probá con: \"[qué] [monto]\", por ejemplo \"taxi 25\"."
        )
        return

    # 3. Validar cada gasto por separado
    results = validate_expense_list(expenses, bot_data['categories'])
    valid = [item for item, err in results if item is not None]
    errors = [err for _, err in results if err is not None]
    if not valid:
        detail = '\n'.join(f"• {e}" for e in errors)
        await update.message.reply_text(f"❌ No se pudo registrar ningún gasto:\n{detail}")
        return

    # 4. Guardar en SQLite: si falla, el usuario lo ve
    try:
        await asyncio.to_thread(db.add_expenses, valid, user_message, currency, 'telegram', llm_call_id)
    except Exception as e:
        logger.exception("Error al guardar en SQLite")
        await update.message.reply_text(f"❌ No se guardó el gasto: {e}")
        return

    # 5. Espejo en Sheets: opcional, un fallo no pierde el gasto
    warning = ''
    sheets = bot_data.get('sheets_client')
    if sheets is not None:
        try:
            await asyncio.to_thread(sheets.append_expenses, valid)
        except Exception as e:
            logger.error(f"Espejo en Sheets falló: {e}")
            warning = "\n\n⚠️ Guardado en la base, pero no en la planilla."

    # 6. Respuesta con totales de semana y mes
    stats = await asyncio.to_thread(summary, db, today)
    message = format_confirmation(valid, currency)
    if errors:
        message += "\n\n⚠️ No se registraron:\n" + '\n'.join(f"• {e}" for e in errors)
    message += format_stats(stats, today, currency) + warning
    await update.message.reply_text(message)


def format_confirmation(expenses: list, currency: str = 'AED') -> str:
    if len(expenses) == 1:
        e = expenses[0]
        return (f"✅ {currency} {float(e['monto']):,.2f} — {e['categoria']}\n"
                f"📅 {e['fecha']} · 📝 {e['descripcion']}")
    lines = [f"✅ {len(expenses)} gastos registrados"]
    for e in expenses:
        lines.append(f"• {currency} {float(e['monto']):,.2f} — {e['categoria']} ({e['fecha']}): {e['descripcion']}")
    return '\n'.join(lines)


def format_stats(stats: dict, today: date, currency: str = 'AED') -> str:
    """Bloque de totales. Siempre muestra semana y mes, aunque sean 0."""
    lines = [
        "\n",
        f"📅 Esta semana ({stats['week_start']:%d.%m}–{stats['week_end']:%d.%m}): {currency} {stats['week_total']:,.2f}",
        f"🗓 Este mes ({_MONTHS_ES[today.month]}): {currency} {stats['month_total']:,.2f}",
    ]
    if stats['by_category']:
        for cat, amount in stats['by_category'].items():
            lines.append(f"  • {cat}: {currency} {amount:,.2f}")
    return '\n'.join(lines)


async def error_handler(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Último recurso: loguear y avisar en el chat para que el error no pase inadvertido."""
    logger.error("Excepción no manejada:", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text(f"❌ Error inesperado: {context.error}")
        except Exception:
            pass
