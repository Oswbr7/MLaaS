"""Endpoints para encolar trabajos de entrenamiento.

Patrón desacoplado: el endpoint solo valida y publica en SQS, respondiendo
202 Accepted. El procesamiento real (crear el K8s Job) lo hace el worker
poller consumiendo la cola (ver app/worker/poller.py).
"""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.core import queue

router = APIRouter(prefix="/jobs", tags=["jobs"])

# Estado simulado en memoria: el tracking real contra los Jobs de K8s
# llega cuando exista el worker poller (Commit 4). No persiste entre
# reinicios de la API ni entre réplicas: es aceptable para el esqueleto.
JOB_STATUS: dict[str, str] = {}


class TrainingJobRequest(BaseModel):
    """Petición de entrenamiento. `algorithm` e `hyperparameters` se validan
    desde ya aunque el trainer aún no los use (contrato estable)."""

    dataset_key: str = Field(..., examples=["datasets/iris.csv"])
    model_name: str = Field(..., examples=["iris-classifier"])
    target_column: str = Field(..., examples=["species"])
    algorithm: str = Field(default="random_forest", examples=["random_forest"])
    hyperparameters: dict[str, Any] = Field(default_factory=dict)


class TrainingJobResponse(BaseModel):
    job_id: str
    status: str
    message_id: str | None = None


def get_job_queue() -> tuple[Any, str]:
    """Dependencia FastAPI: cliente SQS + URL de la cola, con la cola asegurada."""
    settings: Settings = get_settings()
    client = queue.get_sqs_client(settings)
    queue_url = queue.ensure_queue(client, settings.sqs_queue_name)
    return client, queue_url


@router.post("", status_code=202, response_model=TrainingJobResponse)
def create_job(
    payload: TrainingJobRequest,
    job_queue: tuple[Any, str] = Depends(get_job_queue),
) -> TrainingJobResponse:
    """Encola un trabajo de entrenamiento. Responde 202 porque el
    entrenamiento es asíncrono: el resultado se consulta con GET /jobs/{id}."""
    client, queue_url = job_queue
    job_id = str(uuid.uuid4())
    JOB_STATUS[job_id] = "queued"

    message = {"job_id": job_id, **payload.model_dump()}
    message_id = queue.send_message(client, queue_url, message)

    return TrainingJobResponse(job_id=job_id, status="queued", message_id=message_id)


@router.get("/{job_id}", response_model=TrainingJobResponse)
def get_job(job_id: str) -> TrainingJobResponse:
    """Estado de un job. Simulado (en memoria) hasta que el poller registre
    el estado real consultando los Jobs de Kubernetes."""
    status = JOB_STATUS.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} no encontrado")
    return TrainingJobResponse(job_id=job_id, status=status)
