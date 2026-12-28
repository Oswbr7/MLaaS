"""Cliente de almacenamiento de objetos (S3) sobre MinIO.

Usa boto3 con endpoint_url para hablar con MinIO de forma transparente;
migrar a AWS real solo requiere cambiar el endpoint y las credenciales.
"""

from typing import BinaryIO

import boto3
from botocore.config import Config as BotoConfig

from app.config import Settings


def get_s3_client(settings: Settings) -> "boto3.client":
    """Crea un cliente S3 apuntando a MinIO (addressing style path, necesario para MinIO)."""
    return boto3.client(
        "s3",
        endpoint_url=settings.s3_endpoint,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key,
        region_name=settings.s3_region,
        config=BotoConfig(s3={"addressing_style": "path"}),
    )


def create_bucket_if_not_exists(client: "boto3.client", bucket: str) -> None:
    """Crea el bucket si no existe ya (MinIO lo soporta igual que S3)."""
    existing = {b["Name"] for b in client.list_buckets()["Buckets"]}
    if bucket not in existing:
        client.create_bucket(Bucket=bucket)


def upload_fileobj(client: "boto3.client", fileobj: BinaryIO, bucket: str, key: str) -> None:
    """Sube un archivo binario al bucket en la clave indicada."""
    client.upload_fileobj(fileobj, bucket, key)


def download_file(client: "boto3.client", bucket: str, key: str, destination: str) -> None:
    """Descarga un objeto del bucket a una ruta local."""
    client.download_file(bucket, key, destination)


def list_objects(client: "boto3.client", bucket: str, prefix: str = "") -> list[str]:
    """Lista las claves de los objetos del bucket, opcionalmente filtradas por prefijo."""
    response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    return [obj["Key"] for obj in response.get("Contents", [])]


def delete_object(client: "boto3.client", bucket: str, key: str) -> None:
    """Elimina un objeto del bucket."""
    client.delete_object(Bucket=bucket, Key=key)
