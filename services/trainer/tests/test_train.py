"""Tests unitarios del trainer: no requieren SQS, S3 ni servidor MLflow.

- train(): con iris local (métricas reproducibles por random_state fijo)
- log_to_mlflow(): contra file store temporal (sin servidor)
- download_csv(): con cliente S3 mockeado
- TrainConfig: validación de env vars
"""

import io
from unittest.mock import ANY, MagicMock, patch

import pandas as pd
import pytest
import train
from config.train_config import TrainConfig
from sklearn.datasets import load_iris


@pytest.fixture()
def cfg() -> TrainConfig:
    return TrainConfig(
        dataset_key="datasets/iris.csv",
        model_name="iris-classifier",
        target_column="species",
        mlaas_mlflow_tracking_uri="file:///tmp/mlflow-test",  # se sobreescribe por test
    )


@pytest.fixture()
def iris_df() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(lambda i: iris.target_names[i])
    return df


def test_config_requiere_campos_obligatorios(monkeypatch):
    monkeypatch.delenv("TARGET_COLUMN", raising=False)
    with pytest.raises(ValueError):  # pydantic ValidationError
        TrainConfig(dataset_key="x", model_name="y")


def test_config_parsea_hyperparameters_desde_json(monkeypatch):
    monkeypatch.setenv("DATASET_KEY", "x")
    monkeypatch.setenv("MODEL_NAME", "y")
    monkeypatch.setenv("TARGET_COLUMN", "z")
    monkeypatch.setenv("HYPERPARAMS", '{"n_estimators": 50}')
    cfg = TrainConfig()
    assert cfg.hyperparameters == {"n_estimators": 50}


def test_config_sin_hyperparameters_usa_default(monkeypatch):
    monkeypatch.delenv("HYPERPARAMS", raising=False)
    monkeypatch.setenv("DATASET_KEY", "x")
    monkeypatch.setenv("MODEL_NAME", "y")
    monkeypatch.setenv("TARGET_COLUMN", "z")
    assert TrainConfig().hyperparameters == {}


def test_train_aprende_con_iris(cfg, iris_df):
    model, metrics = train.train(iris_df, cfg)
    # Con semillas fijas (split y modelo, random_state=42) iris da 0.9 exacto
    assert metrics["accuracy"] >= 0.85
    assert metrics["f1_weighted"] >= 0.85
    assert hasattr(model, "predict")


def test_train_es_reproducible(cfg, iris_df):
    _, m1 = train.train(iris_df, cfg)
    _, m2 = train.train(iris_df, cfg)
    assert m1 == m2


def test_train_falla_si_no_existe_la_columna_target(cfg, iris_df):
    cfg.target_column = "no-existe"
    with pytest.raises(ValueError, match="no existe"):
        train.train(iris_df, cfg)


def test_train_falla_con_algoritmo_desconocido(cfg, iris_df):
    cfg.algorithm = "deep_learning_magico"
    with pytest.raises(ValueError, match="no soportado"):
        train.train(iris_df, cfg)


def test_log_to_mlflow_crea_run_con_metricas_y_modelo(cfg, iris_df, tmp_path):
    cfg.mlaas_mlflow_tracking_uri = f"sqlite:///{tmp_path}/mlflow.db"
    model, metrics = train.train(iris_df, cfg)

    run_id = train.log_to_mlflow(cfg, model, metrics)

    client = train.mlflow.tracking.MlflowClient(tracking_uri=cfg.mlaas_mlflow_tracking_uri)
    run = client.get_run(run_id)
    assert run.data.metrics["accuracy"] == pytest.approx(metrics["accuracy"])
    assert run.data.params["algorithm"] == "random_forest"
    assert run.data.tags["dataset_key"] == "datasets/iris.csv"
    # El artifact del modelo existe
    artifacts = [a.path for a in client.list_artifacts(run_id)]
    assert "model" in artifacts


def test_download_csv_desde_s3_mock(cfg, iris_df):
    fake_body = io.BytesIO()
    iris_df.to_csv(fake_body, index=False)
    fake_body.seek(0)

    fake_s3 = MagicMock()
    fake_s3.download_fileobj.side_effect = (
        lambda bucket, key, buf: buf.write(fake_body.read())
    )
    with patch.object(train.boto3, "client", return_value=fake_s3):
        df = train.download_csv(cfg)

    fake_s3.download_fileobj.assert_called_once_with(
        cfg.mlaas_s3_bucket_datasets, cfg.dataset_key, ANY
    )
    assert len(df) == 150
    assert "species" in df.columns
