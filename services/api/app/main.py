"""Entrypoint de la API de MLaaS."""

import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.routers import jobs
from app.worker import poller


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Arranca el worker poller en un thread daemon y lo detiene al apagar."""
    stop_event = threading.Event()
    thread = threading.Thread(target=poller.start_polling, args=(stop_event,), daemon=True)
    thread.start()
    yield
    stop_event.set()
    thread.join(timeout=5)


app = FastAPI(
    title="MLaaS API",
    description="Control plane de la plataforma ML as a Service: datasets, "
    "jobs de entrenamiento, modelos, deployments e inferencia.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(jobs.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check para Docker/k8s (liveness/readiness)."""
    return {"status": "ok"}
