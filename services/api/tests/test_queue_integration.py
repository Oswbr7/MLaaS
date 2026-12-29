"""Test de integración contra un SQS real (LocalStack).

Requiere SQS accesible (valores por defecto: http://localhost:4566).
Si no responde, el test se omite (skip). El CI usa el mismo patrón
con un service container.
"""

import json
import uuid

import pytest
from app.config import get_settings
from app.core import queue

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def sqs_client():
    settings = get_settings()
    client = queue.get_sqs_client(settings)
    try:
        client.list_queues()
    except Exception as exc:  # noqa: BLE001 - cualquier fallo de conexión => skip
        pytest.skip(f"SQS no disponible en {settings.sqs_endpoint}: {exc}")
    return client


@pytest.fixture()
def queue_url(sqs_client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    url = queue.ensure_queue(sqs_client, name)
    yield url
    sqs_client.delete_queue(QueueUrl=url)


def test_ensure_queue_es_idempotente(sqs_client, queue_url):
    assert queue.ensure_queue(sqs_client, queue_url.split("/")[-1]) == queue_url


def test_flujo_completo_sobre_sqs_real(sqs_client, queue_url):
    job = {"job_id": uuid.uuid4().hex, "model_name": "iris-classifier"}

    # 1. Publicar
    message_id = queue.send_message(sqs_client, queue_url, job)
    assert message_id

    # 2. Recibir (long polling)
    messages = queue.receive_messages(sqs_client, queue_url, wait_time_seconds=1)
    assert len(messages) == 1
    assert messages[0]["Body"] == json.dumps(job)

    # 3. Eliminar tras procesar
    queue.delete_message(sqs_client, queue_url, messages[0]["ReceiptHandle"])

    # 4. La cola queda vacía
    assert queue.receive_messages(sqs_client, queue_url, wait_time_seconds=1) == []
