FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml run.py ./
COPY src/ ./src/

RUN pip install --no-cache-dir -e .

# scripts/ se copia después de instalar: si estuviera antes, setuptools vería
# dos paquetes de primer nivel (src y scripts) y fallaría la instalación
COPY scripts/ ./scripts/

CMD ["python", "run.py"]
