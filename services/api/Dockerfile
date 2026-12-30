FROM python:3.13-slim

WORKDIR /app

# Dependencias primero: capa cacheable que solo se invalida si cambian los reqs
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Codigo de la aplicacion (sin tests: imagen de ejecucion minima)
COPY app ./app

EXPOSE 8000

# Health check nativo de Docker sobre el endpoint /health de la API
HEALTHCHECK --interval=30s --timeout=3s --retries=3 \
  CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
