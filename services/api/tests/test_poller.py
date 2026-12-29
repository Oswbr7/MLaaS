"""Tests unitarios del worker poller: lógica de consumo sin SQS ni K8s reales."""

import json
from unittest.mock import MagicMock

from app.worker import poller
from kubernetes.client.exceptions import ApiException

MESSAGE = {
    "job_id": "abc123def456",
    "dataset_key": "datasets/iris.csv",
    "model_name": "iris-classifier",
    "target_column": "species",
}


def _msg(body: dict, handle: str = "receipt-1") -> dict:
    return {"Body": json.dumps(body), "ReceiptHandle": handle}


def test_procesa_mensaje_valido_y_lo_elimina():
    sqs, api = MagicMock(), MagicMock()
    ok = poller.process_message(sqs, "url", api, "mlaas", _msg(MESSAGE))
    assert ok is True
    api.create_namespaced_job.assert_called_once()
    sqs.delete_message.assert_called_once_with(QueueUrl="url", ReceiptHandle="receipt-1")


def test_no_elimina_el_mensaje_si_falla_la_creacion_del_job():
    sqs, api = MagicMock(), MagicMock()
    api.create_namespaced_job.side_effect = ApiException(status=500)
    ok = poller.process_message(sqs, "url", api, "mlaas", _msg(MESSAGE))
    assert ok is False
    sqs.delete_message.assert_not_called()


def test_mensaje_corrupto_se_descarta_sin_crear_job():
    sqs, api = MagicMock(), MagicMock()
    corrupto = {"Body": "no-es-json", "ReceiptHandle": "rh-1"}
    ok = poller.process_message(sqs, "url", api, "mlaas", corrupto)
    assert ok is True  # se considera procesado (poison message eliminado)
    api.create_namespaced_job.assert_not_called()
    sqs.delete_message.assert_called_once()


def test_poll_once_procesa_todos_los_mensajes_recibidos():
    sqs, api = MagicMock(), MagicMock()
    sqs.receive_message.return_value = {"Messages": [_msg(MESSAGE), _msg(MESSAGE, "r2")]}
    settings = MagicMock(k8s_namespace="mlaas")
    procesados = poller.poll_once(sqs, "url", api, settings)
    assert procesados == 2
    assert api.create_namespaced_job.call_count == 2
    assert sqs.delete_message.call_count == 2
