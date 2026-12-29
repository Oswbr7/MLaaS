"""Test de integración contra un servicio S3 real (LocalStack o MinIO).

Requiere un endpoint S3 accesible (valores por defecto: http://localhost:4566,
las credenciales por defecto test/test son las de LocalStack). Si no responde,
el test se omite (skip). El CI usa el mismo patrón con un service container.
"""

import io
import uuid

import pytest
from app.config import get_settings
from app.core import storage

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def s3_client():
    settings = get_settings()
    client = storage.get_s3_client(settings)
    try:
        client.list_buckets()
    except Exception as exc:  # noqa: BLE001 - cualquier fallo de conexión => skip
        pytest.skip(f"MinIO no disponible en {settings.s3_endpoint}: {exc}")
    return client


@pytest.fixture()
def bucket(s3_client):
    name = f"test-{uuid.uuid4().hex[:8]}"
    storage.create_bucket_if_not_exists(s3_client, name)
    yield name
    for key in storage.list_objects(s3_client, name):
        storage.delete_object(s3_client, name, key)
    s3_client.delete_bucket(Bucket=name)


def test_flujo_completo_sobre_s3_real(s3_client, tmp_path, bucket):
    key = "datasets/iris.csv"
    contenido = b"sepal_length,species\n5.1,setosa\n"

    # 1. El bucket no existe al inicio (nombre único)
    assert storage.list_objects(s3_client, bucket) == []

    # 2. Subir
    storage.upload_fileobj(s3_client, io.BytesIO(contenido), bucket, key)
    assert storage.list_objects(s3_client, bucket) == [key]

    # 3. Descargar y verificar contenido idéntico
    destino = tmp_path / "descargado.csv"
    storage.download_file(s3_client, bucket, key, str(destino))
    assert destino.read_bytes() == contenido

    # 4. Listar con prefijo
    assert storage.list_objects(s3_client, bucket, prefix="datasets/") == [key]
    assert storage.list_objects(s3_client, bucket, prefix="otros/") == []

    # 5. Borrar
    storage.delete_object(s3_client, bucket, key)
    assert storage.list_objects(s3_client, bucket) == []
