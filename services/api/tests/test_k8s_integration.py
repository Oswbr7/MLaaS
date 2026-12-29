"""Test de integración: creación de Jobs en un clúster Kubernetes real (kind).

Requiere un clúster accesible vía kubeconfig/in-cluster. Si no hay clúster,
se omite (skip). Solo verifica la CREACIÓN del Job: la imagen
mlaas-trainer aún no existe (Fase 2), así que el pod quedaría en
ImagePullBackOff, lo cual es esperado y no se comprueba aquí.
"""

import uuid

import pytest
from app.core import k8s_client
from kubernetes.client import V1Namespace
from kubernetes.client.exceptions import ApiException

pytestmark = pytest.mark.integration

MESSAGE = {
    "dataset_key": "datasets/iris.csv",
    "model_name": "iris-classifier",
    "target_column": "species",
}


@pytest.fixture(scope="module")
def batch_api():
    try:
        api = k8s_client.get_k8s_client()
        api.list_namespaced_job(namespace="default", limit=1)
    except Exception as exc:  # noqa: BLE001 - sin kubeconfig o sin clúster => skip
        pytest.skip(f"No hay clúster Kubernetes accesible: {exc}")
    return api


@pytest.fixture(scope="module")
def namespace(batch_api):
    """Asegura el namespace de la plataforma (settings.k8s_namespace)."""
    name = "mlaas"
    core = k8s_client.get_core_client()
    try:
        core.read_namespace(name=name)
    except ApiException as exc:
        if exc.status != 404:
            raise
        core.create_namespace(V1Namespace(metadata={"name": name}))
    return name


def test_creacion_de_job_en_cluster_real(batch_api, namespace):
    job_id = uuid.uuid4().hex
    name = k8s_client.create_training_job(batch_api, namespace, job_id, MESSAGE)
    try:
        created = batch_api.read_namespaced_job(name=name, namespace=namespace)
        assert created.metadata.labels[k8s_client.JOB_ID_LABEL] == job_id
        container = created.spec.template.spec.containers[0]
        assert container.image == "mlaas-trainer:latest"
        # La creación es idempotente: repetir no falla
        assert k8s_client.create_training_job(batch_api, namespace, job_id, MESSAGE) == name
    finally:
        batch_api.delete_namespaced_job(
            name=name, namespace=namespace, propagation_policy="Background"
        )

    # Tras borrarlo, el estado desaparece
    import time

    for _ in range(10):
        if k8s_client.get_job_status(batch_api, namespace, job_id) is None:
            break
        time.sleep(1)
    assert k8s_client.get_job_status(batch_api, namespace, job_id) is None
