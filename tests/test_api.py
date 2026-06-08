import io
import base64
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

    assert "label" in data
    assert "confidence" in data
    assert "attention_overlay" in data
    assert "model_version" in data
    assert "inference_time_ms" in data

    assert isinstance(data["label"], str)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["inference_time_ms"], float)

    attention_overlay = data["attention_overlay"]

    assert isinstance(attention_overlay, str)
    assert attention_overlay.startswith("data:image/png;base64,")

    # Check that the base64 part can actually be decoded
    base64_data = attention_overlay.replace("data:image/png;base64,", "")
    decoded_bytes = base64.b64decode(base64_data)

    assert len(decoded_bytes) > 0

    # Check that the decoded bytes represent a valid PNG image
    overlay_image = Image.open(io.BytesIO(decoded_bytes))

    assert overlay_image.format == "PNG"
    assert overlay_image.size[0] > 0
    assert overlay_image.size[1] > 0


def test_predict_endpoint_rejects_invalid_file_type():

    fake_file = io.BytesIO(b"this is not an image")

    response = client.post(
        "/predict",
        files={"file": ("test.txt", fake_file, "text/plain")},
    )

    assert response.status_code == 400

    data = response.json()
    assert "detail" in data