import io
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms


# define mean, std and image size
MEAN = [0.7008, 0.5384, 0.6916]
STD  = [0.2350, 0.2774, 0.2129]
IMAGE_SIZE = 96 

# define the data transform
inference_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def preprocess_image(image_bytes: bytes) -> torch.Tensor:
    
    """
    Takes raw image bytes from an uploaded file and returns
    a tensor of shape (1, C, H, W), ready for model inference.
    """

    try:
        image = Image.open(io.BytesIO(image_bytes))
    except UnidentifiedImageError as exc:
        raise ValueError("Invalid image file.") from exc

    # Ensure image has 3 channels
    image = image.convert("RGB")

    # Apply deterministic inference preprocessing
    tensor = inference_transform(image)

    # Add batch dimension: (C, H, W) -> (1, C, H, W)
    tensor = tensor.unsqueeze(0)

    return tensor