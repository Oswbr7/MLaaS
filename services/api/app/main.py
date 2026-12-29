"""Entrypoint de la API de MLaaS."""

from fastapi import FastAPI

from app.routers import jobs

app = FastAPI(
    title="MLaaS API",
    description="Control plane de la plataforma ML as a Service: datasets, "
    "jobs de entrenamiento, modelos, deployments e inferencia.",
    version="0.1.0",
)

app.include_router(jobs.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Health check para Docker/k8s (liveness/readiness)."""
    return {"status": "ok"}
