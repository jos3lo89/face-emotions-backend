FROM python:3.12-slim

# Evita errores interactivos
ENV PYTHONUNBUFFERED=1

WORKDIR /app


# OpenCV dependencies
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*


# Copiar requirements primero (mejor cache)
COPY requirements.txt .

# Instalar dependencias
RUN pip install --no-cache-dir -r requirements.txt

# Copiar app y modelos
COPY app ./app
COPY models ./models
COPY run.py .

# Exponer puerto FastAPI
EXPOSE 8000

# Comando de arranque
CMD ["python", "run.py"]
