import time
import torch
from torch.nn import functional as F
from PIL import Image
import io

from app.preprocessing import preprocess_image
from app.attention import create_attention_overlay_base64
from model.src.model import ViT


MODEL_PATH = "./artifacts/simple_vit.pth"
MODEL_VERSION = "simple-vit-v1"


class Predictor:
    def __init__(self, model_path: str = MODEL_PATH):

        # For MVP cloud deployment, CPU is simpler and more predictable
        self.device = torch.device("cpu")

        # initialize the model
        self.model = ViT(16, 32)

        # load artifact
        checkpoint = torch.load(
            model_path,
            map_location=self.device,
            weights_only=False,
        )

        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def predict_image(self, image_bytes: bytes) -> dict:

        # measure the time needed for inference
        start_time = time.perf_counter()

        # preprocess the image and pass it to the correct device
        img = preprocess_image(image_bytes)
        img = img.to(self.device)

        # inference
        with torch.inference_mode():

            logit, attention = self.model(img, return_attention=True)
            confidence = torch.sigmoid(logit.squeeze()).item()

        inference_time_ms = (time.perf_counter() - start_time) * 1000

        return {
            "label": "cancer" if confidence >= 0.5 else "healthy",
            "confidence": round(confidence, 4),
            "attention_overlay": create_attention_overlay_base64(
                original_image=Image.open(io.BytesIO(image_bytes)).convert("RGB"),
                attention_map=attention
            ),
            "model_version": MODEL_VERSION,
            "inference_time_ms": round(inference_time_ms, 2),
        }


predictor = Predictor()


def predict_image(image_bytes: bytes) -> dict:
    return predictor.predict_image(image_bytes)