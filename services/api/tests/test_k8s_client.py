"""Tests unitarios del builder de Jobs de Kubernetes (sin clúster real)."""

from unittest.mock import ANY, MagicMock

import pytest
from app.core import k8s_client
from kubernetes.client.exceptions import ApiException

MESSAGE = {
    "job_id": "abc123def456",
    "dataset_key": "datasets/iris.csv",
    "model_name": "iris-classifier",
    "target_column": "species",
    "algorithm": "random_forest",
    "hyperparameters": {"n_estimators": 100},
}


def test_nombre_del_job_es_determinista():
    assert k8s_client.job_name("abc123def456") == "trainer-abc123de"
    # El prefijo del id no importa: mismo id => mismo nombre (idempotencia SQS)
    assert k8s_client.job_name("abc123def456-otro") == "trainer-abc123de"


def test_spec_contiene_env_vars_y_politicas(monkeypatch):
    monkeypatch.setenv("MLAAS_MLFLOW_TRACKING_URI", "http://mlflow:5000")
    spec = k8s_client.build_training_job_spec("abc123def456", MESSAGE)

    assert spec.metadata.name == "trainer-abc123de"
    assert spec.metadata.labels[k8s_client.JOB_ID_LABEL] == "abc123def456"

    env = {e.name: e.value for e in spec.spec.template.spec.containers[0].env}
    assert env["DATASET_KEY"] == "datasets/iris.csv"
    assert env["MODEL_NAME"] == "iris-classifier"
    assert env["TARGET_COLUMN"] == "species"
    assert env["ALGORITHM"] == "random_forest"
    assert '"n_estimators": 100' in env["HYPERPARAMS"]
    # Las variables MLAAS_* del entorno se heredan al Job
    assert env["MLAAS_MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    # Imagen local (kind load): nunca forzar pull contra un registry
    assert spec.spec.template.spec.containers[0].image_pull_policy == "IfNotPresent"

    assert spec.spec.template.spec.restart_policy == "Never"
    assert spec.spec.backoff_limit == 1
    assert spec.spec.ttl_seconds_after_finished == 3600


def test_create_training_job_crea_el_job():
    api = MagicMock()
    name = k8s_client.create_training_job(api, "mlaas", "abc123def456", MESSAGE)
    assert name == "trainer-abc123de"
    api.create_namespaced_job.assert_called_once_with(namespace="mlaas", body=ANY)


def test_create_training_job_es_idempotente_ante_duplicados():
    api = MagicMock()
    api.create_namespaced_job.side_effect = ApiException(status=409)
    name = k8s_client.create_training_job(api, "mlaas", "abc123def456", MESSAGE)
    assert name == "trainer-abc123de"  # el 409 (ya existe) no es error


def test_create_training_job_propaga_otros_errores():
    api = MagicMock()
    api.create_namespaced_job.side_effect = ApiException(status=500)
    with pytest.raises(ApiException):
        k8s_client.create_training_job(api, "mlaas", "abc123def456", MESSAGE)


def _job_status(succeeded=0, failed=0, active=0):
    status = MagicMock()
    status.succeeded = succeeded
    status.failed = failed
    status.active = active
    return status


def test_get_job_status_mapea_los_estados_del_job():
    api = MagicMock()
    api.list_namespaced_job.side_effect = [
        MagicMock(items=[MagicMock(status=_job_status(succeeded=1))]),
        MagicMock(items=[MagicMock(status=_job_status(failed=2))]),
        MagicMock(items=[MagicMock(status=_job_status(active=1))]),
        MagicMock(items=[MagicMock(status=_job_status())]),
        MagicMock(items=[]),
    ]
    assert k8s_client.get_job_status(api, "mlaas", "x") == "completed"
    assert k8s_client.get_job_status(api, "mlaas", "x") == "failed"
    assert k8s_client.get_job_status(api, "mlaas", "x") == "running"
    assert k8s_client.get_job_status(api, "mlaas", "x") == "pending"
    assert k8s_client.get_job_status(api, "mlaas", "x") is None
