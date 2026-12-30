"""Configuración del job de entrenamiento, leída desde variables de entorno.

El poller de la API inyecta estas variables al crear el Job de Kubernetes.
Si falta algo obligatorio, la validación falla al arrancar (fail fast) y el
Job queda en estado Failed con un mensaje claro.

Nota: pydantic-settings 2.16 no enlaza automáticamente este campo con la
variable HYPERPARAMS (caso reproducible aislado); el validation_alias
explicito lo resuelve y mantiene el contrato con el poller.
"""

from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TrainConfig(BaseSettings):
    """Configuración de un job de entrenamiento."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore", populate_by_name=True)

    # Identidad del entrenamiento (inyectadas por el poller)
    dataset_key: str
    model_name: str
    target_column: str
    algorithm: str = "random_forest"
    hyperparameters: dict[str, Any] = Field(
        default_factory=dict, validation_alias="HYPERPARAMS"
    )

    # Servicios (heredadas del pod de la API vía env)
    mlaas_s3_endpoint: str = "http://localstack:4566"
    mlaas_s3_access_key: str = "test"
    mlaas_s3_secret_key: str = "test"
    mlaas_s3_region: str = "us-east-1"
    mlaas_s3_bucket_datasets: str = "datasets"
    mlaas_mlflow_tracking_uri: str = "http://mlflow:5000"
