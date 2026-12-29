"""Cliente de cola de mensajes (SQS) sobre LocalStack.

Mismo patrón que storage.py: boto3 con endpoint_url para hablar con
LocalStack de forma transparente. La creación del cliente es perezosa
(boto3 no conecta hasta la primera llamada), así que es seguro crearlo
aunque el servicio aún no esté arriba.
"""

import json
from typing import Any

import boto3
from botocore.exceptions import ClientError

from app.config import Settings


def get_sqs_client(settings: Settings) -> "boto3.client":
    """Crea un cliente SQS apuntando a LocalStack (o a AWS si se configura así)."""
    return boto3.client(
        "sqs",
        endpoint_url=settings.sqs_endpoint,
        aws_access_key_id=settings.aws_access_key,
        aws_secret_access_key=settings.aws_secret_key,
        region_name=settings.aws_region,
    )


def ensure_queue(client: "boto3.client", name: str) -> str:
    """Devuelve la URL de la cola, creándola si no existe (idempotente, como en AWS)."""
    try:
        return client.get_queue_url(QueueName=name)["QueueUrl"]
    except ClientError as exc:
        if exc.response["Error"]["Code"] != "AWS.SimpleQueueService.NonExistentQueue":
            raise
    return client.create_queue(QueueName=name)["QueueUrl"]


def send_message(client: "boto3.client", queue_url: str, message: dict[str, Any]) -> str:
    """Publica un mensaje JSON en la cola y devuelve su MessageId."""
    response = client.send_message(QueueUrl=queue_url, MessageBody=json.dumps(message))
    return response["MessageId"]


def receive_messages(
    client: "boto3.client", queue_url: str, max_messages: int = 1, wait_time_seconds: int = 5
) -> list[dict[str, Any]]:
    """Recibe hasta max_messages mensajes (long polling con wait_time_seconds)."""
    response = client.receive_message(
        QueueUrl=queue_url,
        MaxNumberOfMessages=max_messages,
        WaitTimeSeconds=wait_time_seconds,
    )
    return response.get("Messages", [])


def delete_message(client: "boto3.client", queue_url: str, receipt_handle: str) -> None:
    """Elimina un mensaje ya procesado de la cola."""
    client.delete_message(QueueUrl=queue_url, ReceiptHandle=receipt_handle)
