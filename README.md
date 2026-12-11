# Bot de Telegram para Registro de Gastos

Bot de Telegram que procesa mensajes de texto en lenguaje natural sobre gastos y los guarda en una base SQLite (fuente de verdad), con espejo opcional en Google Sheets. Usa Gemini u Ollama como LLM. Corre en un VPS propio con systemd.

## 🎯 Objetivo

Reducir la fricción al registrar gastos personales: escribís el gasto en Telegram como lo dirías en voz alta, y el bot lo anota en tu planilla con categoría, monto y fecha correctos.

## 🌟 Características

- 🤖 **Lenguaje natural**: "super 45", "taxi 12 ayer", "cena con amigos 80 el viernes"
- 📦 **Múltiples gastos en un mensaje**: "spotify y chatgpt 30" → dos filas separadas; si una es inválida, las demás se guardan igual
- 📊 **Registro automático en Google Sheets**: descripción, categoría, monto y fecha
- 🔐 **Acceso restringido**: solo el usuario autorizado puede usar el bot (`ALLOWED_USER_ID`); sin esta variable el bot no arranca
- 🧠 **LLM configurable**: Gemini (cloud) u Ollama (local)
- ⚙️ **100% configurable** vía variables de entorno

## 📂 Categorías

| Categoría | Uso |
|-----------|-----|
| `Vivienda` | Alquiler, expensas |
| `Comida` | Supermercado, verdulería, fiambrería |
| `Compras` | Ropa, tecnología, Amazon, hogar |
| `Suscripciones` | ChatGPT, Spotify, iCloud, apps |
| `Ocio` | Cine, bares, eventos, juegos |
| `Educacion` | Universidad, cursos, libros, exámenes |
| `Personal` | Peluquería, cuidado personal, regalos |
| `Otros` | Solo como categoría de respaldo |

Personalizables vía `EXPENSE_CATEGORIES` en las variables de entorno.

## 🧠 ¿Por qué usar un LLM?

El LLM actúa únicamente como capa de interpretación — convierte texto libre en JSON estructurado. La lógica de negocio y la persistencia son determinísticas.

Ventajas frente a regex o comandos estructurados:
- Entrada libre: "pagué el super", "almuerzo con Juan", "renovar icloud"
- Categorización automática sin que el usuario recuerde las categorías exactas
- Soporte natural para fechas relativas (ayer, el viernes, la semana pasada)
- Múltiples gastos en un solo mensaje

El modelo recibe el mensaje, la fecha de hoy y las categorías válidas, y devuelve un **array JSON**:
```json
[{"monto": 45, "categoria": "Comida", "fecha": "2025-08-23", "descripcion": "super"}]
```

### Conectores LLM

| Conector | Ventajas | Requisitos |
|----------|----------|------------|
| `gemini` | Sin infraestructura local, fácil de desplegar | API key de Google AI Studio (gratuita) |
| `ollama` | Privado, sin costos de API | Ollama instalado con modelo descargado |

## 🏗️ Arquitectura

```mermaid
flowchart LR
    User(["👤 Usuario"])
    Telegram(["📱 Telegram"])
    Sheets(["📊 Google Sheets"])
    Gemini(["✨ Gemini API"])

    subgraph VPS ["VPS (systemd)"]
        direction TB
        Bot["🤖 Bot\npython-telegram-bot"]
        LLM["🧠 LLMConnector\ngemini | ollama"]
        DB[("🗄️ SQLite\nfuente de verdad")]
    end

    User -->|"Texto con gastos"| Telegram
    Bot -->|"Polling"| Telegram
    Bot -->|"Texto → JSON"| LLM
    LLM -->|"gemini"| Gemini
    Bot -->|"INSERT + totales"| DB
    Bot -.->|"espejo opcional"| Sheets
```

```mermaid
sequenceDiagram
    actor User as 👤 Usuario
    participant TG as Telegram API
    participant Handler as telegram_handler.py
    participant Prompt as prompt_builder.py
    participant LLMConn as LLMConnector
    participant Val as validators.py
    participant Sheets as sheets_client.py
    participant GS as Google Sheets

    User->>TG: Mensaje de texto
    TG->>Handler: handle_message(Update)
    Handler->>Prompt: build_prompt(texto, categorías)
    Prompt-->>Handler: prompt con fecha actual
    Handler->>LLMConn: generate(prompt)
    LLMConn-->>Handler: [array de gastos en JSON]

    loop Cada gasto del array
        Handler->>Val: validate_expense_data(item)
    end

    Handler->>Sheets: append_expenses(gastos_válidos)
    Sheets->>GS: append_rows() — una sola llamada API
    GS-->>Sheets: OK
    Handler->>TG: ✅ Confirmación (+ ⚠️ si hubo inválidos)
    TG-->>User: Respuesta final
```

## ⚠️ Limitaciones

- La precisión depende del modelo y del prompt.
- No existe corrección automática ante errores del modelo.

## 📋 Requisitos Previos

1. **Python 3.9+**
2. **Gemini API key** — gratuita en [aistudio.google.com](https://aistudio.google.com)
3. **Google Cloud** con Sheets API y Drive API habilitadas
4. **Bot de Telegram** creado via @BotFather
5. Un VPS con Linux (cualquier proveedor, 1 vCPU y 1 GB alcanzan)

## 🗄️ Datos

- **SQLite (`DB_PATH`, por defecto `data/gastos.db`) es la fuente de verdad.** Tabla `expenses`: una fila por gasto con `spent_on` (fecha local), `amount`, `currency`, `category`, `description`, `raw_message`, `created_at` (UTC). Tabla `llm_calls`: cada llamada al modelo con entrada, salida, latencia y versión del prompt.
- **Google Sheets es solo un espejo** para mirar los datos. Se escribe en modo `RAW`: la fecha queda como texto `YYYY-MM-DD` y el monto como número, sin depender de la configuración regional.
- **"Hoy", la semana y el mes** se calculan en `TIMEZONE` (por defecto `Asia/Dubai`), no en la hora del servidor. La semana es lunes–domingo y no se corta en el cambio de mes.
- **Gráficos:** la tabla `expenses` se lee directo con pandas, Metabase o Grafana. Ejemplo de gasto por semana:

```sql
SELECT strftime('%Y-%W', spent_on) AS semana, category, SUM(amount)
FROM expenses GROUP BY semana, category ORDER BY semana;
```

### Importar el historial de Sheets (una vez)

```bash
python -m scripts.import_from_sheets          # simulación
python -m scripts.import_from_sheets --apply  # escribe en SQLite
```

## 🚀 Despliegue en un VPS

```bash
git clone https://github.com/StepanovArt/expense-tracker ~/telegram-bot-gastos-llm
cd ~/telegram-bot-gastos-llm
python3 -m venv .venv && .venv/bin/pip install -e .
cp .env.example .env    # completar valores; credenciales de Google como archivo en el servidor

# Servicio systemd: reemplazar YOUR_USER en la plantilla
sed "s/YOUR_USER/$USER/g" systemd/telegram-bot-gastos-llm.service.template \
  | sudo tee /etc/systemd/system/telegram-bot-gastos-llm.service
sudo systemctl daemon-reload
sudo systemctl enable --now telegram-bot-gastos-llm
journalctl -u telegram-bot-gastos-llm -f
```

**Backup:** la base es un solo archivo. Copia diaria con cron, por ejemplo:
`sqlite3 data/gastos.db ".backup data/backup-$(date +%F).db"`

### Actualizar el bot

```bash
git pull && .venv/bin/pip install -e . && sudo systemctl restart telegram-bot-gastos-llm
```

## 💻 Ejecución local

```bash
git clone https://github.com/StepanovArt/expense-tracker
cd expense-tracker
git checkout cloud-deploy

python3 -m venv .venv
source .venv/bin/activate
pip install -e .

cp .env.example .env
# Editar .env con tus valores (usar GOOGLE_CREDENTIALS_PATH para archivo local)

python run.py
```

## 🎯 Uso

### Comandos

- `/start` — mensaje de bienvenida y ejemplos
- `/help` — categorías disponibles y consejos
- `/semana` — total de la semana (lunes–domingo) por categoría
- `/mes` — total de la semana y del mes, con desglose por categoría

Cada gasto registrado responde con el total de la semana y del mes.

### Ejemplos de mensajes

```
super 45
taxi 12 ayer
spotify y chatgpt 30
cena con amigos 80 el viernes
alquiler 1200 y expensas 150
```

El bot entiende:
- ✅ Montos en distintos formatos
- ✅ Fechas relativas (ayer, el lunes, la semana pasada)
- ✅ Múltiples gastos en un mismo mensaje
- ✅ Éxito parcial: si un gasto es inválido, los demás se registran igual

## 🔧 Troubleshooting

### El bot no responde
- Verificar que `TELEGRAM_BOT_TOKEN` no tiene espacios al inicio/fin
- Verificar que `ALLOWED_USER_ID` es correcto (obtenerlo con @userinfobot)
- Revisar logs: `journalctl -u telegram-bot-gastos-llm -f`

### Error de Google Sheets
- Verificar que la hoja fue compartida con el `client_email` del JSON
- Verificar que `SHEET_NAME` coincide exactamente con el nombre de la pestaña
- Verificar que `SPREADSHEET_ID` es correcto

### Error con Gemini
- Verificar que `GEMINI_API_KEY` está configurada correctamente
- Revisar `journalctl` para el mensaje de error específico

### Categoría no reconocida
- El bot valida que la categoría devuelta por el LLM esté en `EXPENSE_CATEGORIES`
- Si el LLM falla consistentemente con alguna categoría, revisar el nombre en la variable

## 📁 Estructura del Proyecto

```
expense-tracker/
├── src/
│   ├── main.py                 # Entry point
│   ├── config.py               # Configuración desde variables de entorno
│   ├── bot/
│   │   └── telegram_handler.py # Handlers de Telegram
│   ├── llm/
│   │   ├── base.py             # Interfaz base LLMConnector
│   │   ├── factory.py          # Crea el conector según LLM_CONNECTOR
│   │   ├── ollama_client.py    # Implementación Ollama
│   │   ├── gemini_client.py    # Implementación Gemini
│   │   └── prompt_builder.py   # Construye el prompt con fecha y categorías
│   ├── storage/
│   │   └── sheets_client.py    # Cliente Google Sheets (append_rows batch)
│   └── utils/
│       ├── logger.py           # Logging
│       ├── validators.py       # Validación de gastos individuales y listas
│       └── exceptions.py       # Excepciones
├── tests/                      # Tests unitarios
├── Dockerfile                  # Imagen Docker
├── .env.example                # Template de variables de entorno
└── pyproject.toml              # Dependencias
```

## 🔒 Seguridad

- ❌ **Nunca commitees** `.env` ni el JSON de credenciales de Google
- ✅ En el VPS, `.env` y el JSON de credenciales quedan fuera de git y con permisos solo para tu usuario (`chmod 600`)
- ✅ **Control de acceso obligatorio**: `ALLOWED_USER_ID` es requerido; sin él el bot no arranca. El filtro se aplica a nivel de handler — mensajes de otros usuarios son ignorados sin llegar al código
- ✅ Tu Telegram user ID lo obtenés enviando cualquier mensaje a [@userinfobot](https://t.me/userinfobot)

## 📝 Licencia

Este proyecto es de código abierto. Úsalo y modifícalo como necesites.
