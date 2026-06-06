import io
from PIL import Image
from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint_returns_ok():

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "ok"
    assert "model_version" in data


def create_test_image_bytes():

    image = Image.new("RGB", (96, 96), color=(255, 255, 255))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer


def test_predict_endpoint_accepts_valid_image():
    
    image_bytes = create_test_image_bytes()

    response = client.post(
        "/predict",
        files={"file": ("test_image.png", image_bytes, "image/png")},
    )

    assert response.status_code == 200

    data = response.json()

    assert "prediction" in data
    assert "label" in data
    assert "confidence" in data
    assert "model_version" in data
    assert "inference_time_ms" in data

    assert isinstance(data["prediction"], bool)
    assert isinstance(data["label"], str)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["inference_time_ms"], float)


def test_predict_endpoint_rejects_invalid_file_type():

    fake_file = io.BytesIO(b"this is not an image")

    response = client.post(
        "/predict",
        files={"file": ("test.txt", fake_file, "text/plain")},
    )

    assert response.status_code == 400

    data = response.json()
    assert "detail" in data