"""Job de entrenamiento: descarga el dataset de S3, entrena y registra en MLflow.

Se ejecuta como contenedor efímero dentro de un Kubernetes Job creado por
el worker poller de la API. Toda la configuración llega por variables de
entorno (ver config/train_config.py).
"""

import io
import logging
import sys

import boto3
import mlflow
import mlflow.sklearn
import pandas as pd
from botocore.config import Config as BotoConfig
from config.train_config import TrainConfig
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger("trainer")

ALGORITHMS = {
    "random_forest": RandomForestClassifier,
}


def download_csv(cfg: TrainConfig) -> pd.DataFrame:
    """Descarga el dataset desde S3 (LocalStack) y lo carga en un DataFrame."""
    s3 = boto3.client(
        "s3",
        endpoint_url=cfg.mlaas_s3_endpoint,
        aws_access_key_id=cfg.mlaas_s3_access_key,
        aws_secret_access_key=cfg.mlaas_s3_secret_key,
        region_name=cfg.mlaas_s3_region,
        config=BotoConfig(s3={"addressing_style": "path"}),
    )
    buffer = io.BytesIO()
    s3.download_fileobj(cfg.mlaas_s3_bucket_datasets, cfg.dataset_key, buffer)
    buffer.seek(0)
    return pd.read_csv(buffer)


def train(df: pd.DataFrame, cfg: TrainConfig):
    """Entrena el modelo y devuelve (modelo, métricas)."""
    if cfg.target_column not in df.columns:
        columnas = list(df.columns)
        raise ValueError(f"Columna target '{cfg.target_column}' no existe. Columnas: {columnas}")

    X = df.drop(columns=[cfg.target_column])
    y = df[cfg.target_column]

    # random_state fijo: métricas reproducibles entre runs
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model_cls = ALGORITHMS.get(cfg.algorithm)
    if model_cls is None:
        disponibles = list(ALGORITHMS)
        raise ValueError(f"Algoritmo '{cfg.algorithm}' no soportado. Disponibles: {disponibles}")
    # random_state por defecto: métricas reproducibles entre runs (el usuario
    # puede sobreescribirlo pasando random_state en los hiperparámetros)
    params = {"random_state": 42, **cfg.hyperparameters}
    model = model_cls(**params)
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_weighted": f1_score(y_test, predictions, average="weighted"),
    }
    return model, metrics


def log_to_mlflow(cfg: TrainConfig, model, metrics: dict[str, float]) -> str:
    """Registra parámetros, métricas y modelo en MLflow. Devuelve el run_id."""
    mlflow.set_tracking_uri(cfg.mlaas_mlflow_tracking_uri)
    mlflow.set_experiment(cfg.model_name)

    with mlflow.start_run() as run:
        mlflow.log_params({**cfg.hyperparameters, "algorithm": cfg.algorithm})
        mlflow.log_metrics(metrics)
        mlflow.set_tags({"dataset_key": cfg.dataset_key, "target_column": cfg.target_column})
        mlflow.sklearn.log_model(model, "model")
        return run.info.run_id


def main() -> int:
    try:
        cfg = TrainConfig()
    except Exception as exc:  # noqa: BLE001 - pydantic agrupa los errores de validación
        logger.error("Configuración inválida: %s", exc)
        return 1

    logger.info(
        "Descargando dataset %s del bucket %s", cfg.dataset_key, cfg.mlaas_s3_bucket_datasets
    )
    df = download_csv(cfg)
    logger.info("Dataset cargado: %d filas, %d columnas", len(df), len(df.columns))

    model, metrics = train(df, cfg)
    logger.info("Entrenamiento terminado: %s", metrics)

    run_id = log_to_mlflow(cfg, model, metrics)
    logger.info("Modelo registrado en MLflow: run_id=%s", run_id)
    return 0


if __name__ == "__main__":
    sys.exit(main())
