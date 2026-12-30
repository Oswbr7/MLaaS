FROM python:3.13-slim

WORKDIR /app

# Dependencias primero: capa cacheable
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Codigo del job de entrenamiento
COPY train.py .
COPY config ./config

ENTRYPOINT ["python", "train.py"]
