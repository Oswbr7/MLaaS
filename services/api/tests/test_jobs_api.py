"""Tests unitarios del endpoint /jobs: no requieren SQS real.

Se usa dependency_overrides para inyectar una cola falsa (cliente mock
+ URL simulada) y así probar solo la lógica del endpoint.
"""

from unittest.mock import MagicMock

from app.main import app
from app.routers import jobs
from fastapi.testclient import TestClient

_fake_client = MagicMock()
_fake_client.send_message.return_value = {"MessageId": "fake-message-id"}
FAKE_QUEUE = (_fake_client, "http://fake/queue")

# Simula un clúster sin Jobs: GET /jobs/{id} cae al fallback en memoria.
_empty_batch = MagicMock()
_empty_batch.list_namespaced_job.return_value = MagicMock(items=[])


def _client() -> TestClient:
    app.dependency_overrides[jobs.get_job_queue] = lambda: FAKE_QUEUE
    app.dependency_overrides[jobs.get_batch_api] = lambda: _empty_batch
    return TestClient(app)


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_job_devuelve_202_con_job_id():
    client = _client()
    payload = {
        "dataset_key": "datasets/iris.csv",
        "model_name": "iris-classifier",
        "target_column": "species",
        "algorithm": "random_forest",
        "hyperparameters": {"n_estimators": 100},
    }
    response = client.post("/jobs", json=payload)
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    assert body["job_id"]
    assert body["message_id"]


def test_create_job_usa_valores_por_defecto():
    client = _client()
    payload = {
        "dataset_key": "datasets/iris.csv",
        "model_name": "iris-classifier",
        "target_column": "species",
    }
    response = client.post("/jobs", json=payload)
    assert response.status_code == 202
    assert response.json()["status"] == "queued"


def test_create_job_con_payload_invalido_devuelve_422():
    client = _client()
    response = client.post("/jobs", json={"model_name": "sin-dataset-ni-target"})
    assert response.status_code == 422


def test_get_job_existente_devuelve_estado_queued():
    client = _client()
    created = client.post(
        "/jobs",
        json={
            "dataset_key": "datasets/iris.csv",
            "model_name": "iris-classifier",
            "target_column": "species",
        },
    ).json()
    response = client.get(f"/jobs/{created['job_id']}")
    assert response.status_code == 200
    assert response.json() == {"job_id": created["job_id"], "status": "queued", "message_id": None}


def test_get_job_prioriza_el_estado_de_kubernetes():
    job = MagicMock()
    job.status.succeeded = 1
    batch = MagicMock()
    batch.list_namespaced_job.return_value = MagicMock(items=[job])
    app.dependency_overrides[jobs.get_job_queue] = lambda: FAKE_QUEUE
    app.dependency_overrides[jobs.get_batch_api] = lambda: batch
    client = TestClient(app)

    response = client.get("/jobs/cualquiera")
    assert response.status_code == 200
    assert response.json()["status"] == "completed"


def test_get_job_inexistente_devuelve_404():
    client = _client()
    response = client.get("/jobs/no-existe")
    assert response.status_code == 404
