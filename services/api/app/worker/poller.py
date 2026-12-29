"""Worker poller: consume SQS y lanza Jobs de entrenamiento en Kubernetes.

Corre como thread daemon dentro del proceso de la API (decisión del Commit 4:
lo simple primero; la evolución a Deployment independiente se documenta en
la Fase 5 de k8s). Semántica at-least-once de SQS:
- mensaje procesado OK  -> se elimina de la cola
- fallo creando el Job  -> NO se elimina; vuelve tras el visibility timeout
- mensaje corrupto      -> se elimina (poison message) y se registra warning
"""

import json
import logging
import threading
from typing import Any

from app.config import Settings, get_settings
from app.core import k8s_client, queue

logger = logging.getLogger(__name__)


def process_message(
    sqs: Any,
    queue_url: str,
    batch_api: Any,
    namespace: str,
    message: dict[str, Any],
) -> bool:
    """Procesa un mensaje de la cola. Devuelve True si se completó (y por tanto
    el mensaje se eliminó), False si debe reintentarse."""
    try:
        body = json.loads(message["Body"])
        job_id = body["job_id"]
    except (KeyError, json.JSONDecodeError):
        logger.warning("Mensaje corrupto descartado: %r", message.get("Body"))
        queue.delete_message(sqs, queue_url, message["ReceiptHandle"])
        return True

    try:
        name = k8s_client.create_training_job(batch_api, namespace, job_id, body)
    except Exception:
        logger.exception("No se pudo crear el Job para %s; el mensaje volvera a la cola", job_id)
        return False

    queue.delete_message(sqs, queue_url, message["ReceiptHandle"])
    logger.info("Job %s creado; mensaje %s eliminado", name, job_id)
    return True


def poll_once(sqs: Any, queue_url: str, batch_api: Any, settings: Settings) -> int:
    """Un ciclo de consumo: recibe mensajes (long polling) y los procesa."""
    messages = queue.receive_messages(sqs, queue_url, max_messages=5, wait_time_seconds=5)
    for message in messages:
        process_message(sqs, queue_url, batch_api, settings.k8s_namespace, message)
    return len(messages)


def start_polling(stop_event: threading.Event, interval: float = 2.0) -> None:
    """Bucle de consumo. Se detiene limpiamente cuando stop_event se activa."""
    settings = get_settings()
    sqs = queue.get_sqs_client(settings)
    queue_url = queue.ensure_queue(sqs, settings.sqs_queue_name)
    batch_api = k8s_client.get_k8s_client()
    logger.info("Poller iniciado: cola=%s namespace=%s", queue_url, settings.k8s_namespace)

    while not stop_event.is_set():
        try:
            poll_once(sqs, queue_url, batch_api, settings)
        except Exception:
            logger.exception("Error en el ciclo del poller; se reintenta en %ss", interval)
        stop_event.wait(interval)
