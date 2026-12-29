"""Endpoints para encolar y consultar trabajos de entrenamiento.

Patrón desacoplado: POST /jobs solo valida y publica en SQS (202 Accepted).
El worker poller (app/worker/poller.py) consume la cola y crea los Jobs de
Kubernetes; GET /jobs/{id} consulta el estado real del Job por su label.
"""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import Settings, get_settings
from app.core import k8s_client, queue

router = APIRouter(prefix="/jobs", tags=["jobs"])

# Estado en memoria de los jobs recién encolados (aún no consumidos por el
# poller, así que no existen en Kubernetes). Una vez el poller crea el Job,
# el estado real lo da Kubernetes y este dict solo sirve de fallback.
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


def get_batch_api() -> Any:
    """Dependencia FastAPI: cliente de la API batch de Kubernetes."""
    return k8s_client.get_k8s_client()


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
def get_job(
    job_id: str,
    batch_api: Any = Depends(get_batch_api),
    settings: Settings = Depends(get_settings),
) -> TrainingJobResponse:
    """Estado del job: el real desde Kubernetes (Job creado por el poller) o,
    como fallback, 'queued' si aún no fue consumido de la cola."""
    status = k8s_client.get_job_status(batch_api, settings.k8s_namespace, job_id)
    if status is None:
        status = JOB_STATUS.get(job_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} no encontrado")
    return TrainingJobResponse(job_id=job_id, status=status)
