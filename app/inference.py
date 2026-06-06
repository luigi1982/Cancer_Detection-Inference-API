import time
import torch

from app.preprocessing import preprocess_image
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

            logit = self.model(img).squeeze()

            confidence = torch.sigmoid(logit).item()
            prediction = confidence >= 0.5

        inference_time_ms = (time.perf_counter() - start_time) * 1000

        return {
            "prediction": bool(prediction),
            "confidence": round(confidence, 4),
            "model_version": MODEL_VERSION,
            "inference_time_ms": round(inference_time_ms, 2),
        }


predictor = Predictor()


def predict_image(image_bytes: bytes) -> dict:
    return predictor.predict_image(image_bytes)