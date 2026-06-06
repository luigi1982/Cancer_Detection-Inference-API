import io
import pytest
import torch
from PIL import Image

from app.preprocessing import preprocess_image


def create_test_image_bytes(size=(96, 96)):
    image = Image.new("RGB", size, color=(255, 255, 255))

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return buffer.getvalue()


def test_preprocess_image_returns_tensor_with_batch_dimension():
    image_bytes = create_test_image_bytes()

    tensor = preprocess_image(image_bytes)

    assert isinstance(tensor, torch.Tensor)
    assert tensor.ndim == 4
    assert tensor.shape[0] == 1
    assert tensor.shape[1] == 3


def test_preprocess_image_rejects_invalid_image():
    invalid_bytes = b"not an image"

    with pytest.raises(ValueError):
        preprocess_image(invalid_bytes)