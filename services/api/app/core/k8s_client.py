"""Cliente de Kubernetes: crea Jobs de entrenamiento y consulta su estado.

Soporta dos modos de configuración:
- In-cluster: la API corre dentro de kind y usa su ServiceAccount (RBAC).
- Kubeconfig local: desarrollo fuera del clúster (como ahora).
"""

import json
import os
from typing import Any

from kubernetes import client, config
from kubernetes.client.exceptions import ApiException

JOB_ID_LABEL = "job-id"
JOB_NAME_PREFIX = "trainer-"

# Variables de entorno que el Job hereda del pod de la API (endpoints de
# LocalStack/S3 y MLflow), para que el trainer sepa a qué servicios hablar.
INHERITED_ENV_VARS = (
    "MLAAS_S3_ENDPOINT",
    "MLAAS_S3_ACCESS_KEY",
    "MLAAS_S3_SECRET_KEY",
    "MLAAS_S3_BUCKET_DATASETS",
    "MLAAS_S3_REGION",
    "MLAAS_MLFLOW_TRACKING_URI",
)


def _load_config() -> None:
    """Carga in-cluster config o, en su defecto, la kubeconfig por defecto."""
    try:
        config.load_incluster_config()
        return
    except config.ConfigException:
        pass
    try:
        config.load_kube_config()
    except config.ConfigException:
        pass  # config ausente o ya cargada; el error saldrá al usar el cliente


def get_k8s_client() -> client.BatchV1Api:
    """Cliente de la API batch (Jobs). La creación es perezosa: no conecta."""
    _load_config()
    return client.BatchV1Api()


def get_core_client() -> client.CoreV1Api:
    """Cliente de la API core (Namespaces), usado por tests de integración."""
    _load_config()
    return client.CoreV1Api()


def job_name(job_id: str) -> str:
    """Nombre determinista del Job: los mensajes duplicados de SQS (at-least-once)
    producen el mismo nombre y el 409 de creación se trata como éxito."""
    return f"{JOB_NAME_PREFIX}{job_id[:8]}"


def build_training_job_spec(job_id: str, message: dict[str, Any]) -> client.V1Job:
    """Construye el spec del Job de entrenamiento a partir del mensaje SQS."""
    env = [
        client.V1EnvVar(name="DATASET_KEY", value=message["dataset_key"]),
        client.V1EnvVar(name="MODEL_NAME", value=message["model_name"]),
        client.V1EnvVar(name="TARGET_COLUMN", value=message["target_column"]),
        client.V1EnvVar(name="ALGORITHM", value=message.get("algorithm", "random_forest")),
        client.V1EnvVar(name="HYPERPARAMS", value=json.dumps(message.get("hyperparameters", {}))),
    ]
    for var in INHERITED_ENV_VARS:
        if value := os.environ.get(var):
            env.append(client.V1EnvVar(name=var, value=value))

    container = client.V1Container(
        name="trainer",
        image="mlaas-trainer:latest",
        # IfNotPresent: con tag :latest K8s usaria pullPolicy Always y fallaria
        # al no existir la imagen en un registry (imagenes cargadas con kind load)
        image_pull_policy="IfNotPresent",
        env=env,
    )
    return client.V1Job(
        metadata=client.V1ObjectMeta(
            name=job_name(job_id),
            labels={"app": "mlaas-trainer", JOB_ID_LABEL: job_id},
        ),
        spec=client.V1JobSpec(
            backoff_limit=1,
            ttl_seconds_after_finished=3600,
            template=client.V1PodTemplateSpec(
                metadata=client.V1ObjectMeta(labels={"app": "mlaas-trainer"}),
                spec=client.V1PodSpec(containers=[container], restart_policy="Never"),
            ),
        ),
    )


def create_training_job(
    api: client.BatchV1Api, namespace: str, job_id: str, message: dict[str, Any]
) -> str:
    """Crea el Job de entrenamiento. Idempotente: si ya existe (mensaje duplicado
    de SQS), devuelve el nombre sin error. Devuelve el nombre del Job."""
    name = job_name(job_id)
    try:
        body = build_training_job_spec(job_id, message)
        api.create_namespaced_job(namespace=namespace, body=body)
    except ApiException as exc:
        if exc.status != 409:  # 409 = Conflict: el Job ya existe
            raise
    return name


def get_job_status(api: client.BatchV1Api, namespace: str, job_id: str) -> str | None:
    """Estado del Job en Kubernetes, o None si no existe (aún no procesado).

    Mapea las condiciones del Job a estados de dominio: running/pending/completed/failed.
    """
    jobs = api.list_namespaced_job(namespace=namespace, label_selector=f"{JOB_ID_LABEL}={job_id}")
    if not jobs.items:
        return None
    status = jobs.items[0].status
    if status.succeeded:
        return "completed"
    if status.failed:
        return "failed"
    if status.active:
        return "running"
    return "pending"
