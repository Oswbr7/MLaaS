"""Configuración central de la API, cargada desde variables de entorno.

Todas las variables usan el prefijo MLAAS_ (p. ej. MLAAS_S3_ENDPOINT).
Los valores por defecto apuntan a los servicios dentro del clúster kind.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Settings de la plataforma MLaaS."""

    model_config = SettingsConfigDict(env_prefix="MLAAS_", env_file=".env", extra="ignore")

    # MinIO / S3
    s3_endpoint: str = "http://minio:9000"
    s3_access_key: str = "minioadmin"
    s3_secret_key: str = "minioadmin"
    s3_region: str = "us-east-1"
    s3_bucket_datasets: str = "datasets"

    # LocalStack / SQS
    sqs_endpoint: str = "http://localstack:4566"
    sqs_queue_name: str = "mlaas-jobs"
    aws_region: str = "us-east-1"
    aws_access_key: str = "test"
    aws_secret_key: str = "test"

    # MLflow
    mlflow_tracking_uri: str = "http://mlflow:5000"

    # Kubernetes
    k8s_namespace: str = "mlaas"


@lru_cache
def get_settings() -> Settings:
    """Devuelve la configuración cacheada (se re-lee solo si cambian los env vars)."""
    return Settings()
