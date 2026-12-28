"""Tests de configuración: no requieren servicios externos."""

import os

import pytest

from app.config import Settings


@pytest.fixture(autouse=True)
def limpiar_env_mlaas(monkeypatch):
    """Aísla los tests de las variables MLAAS_* del entorno (p. ej. las que
    apunta el CI o una shell local con MinIO/LocalStack levantado)."""
    for var in [k for k in os.environ if k.startswith("MLAAS_")]:
        monkeypatch.delenv(var, raising=False)


def test_settings_defaults_apuntan_a_servicios_del_cluster():
    settings = Settings(_env_file=None)
    assert settings.s3_endpoint == "http://minio:9000"
    assert settings.sqs_endpoint == "http://localstack:4566"
    assert settings.mlflow_tracking_uri == "http://mlflow:5000"
    assert settings.k8s_namespace == "mlaas"
    assert settings.s3_bucket_datasets == "datasets"


def test_settings_se_sobrescriben_con_env_vars(monkeypatch):
    monkeypatch.setenv("MLAAS_S3_BUCKET_DATASETS", "mis-datasets")
    monkeypatch.setenv("MLAAS_S3_ENDPOINT", "http://minio.custom:9000")
    settings = Settings(_env_file=None)
    assert settings.s3_bucket_datasets == "mis-datasets"
    assert settings.s3_endpoint == "http://minio.custom:9000"
