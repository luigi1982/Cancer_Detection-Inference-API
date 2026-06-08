import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import matplotlib.pyplot as plt


def create_attention_overlay_base64(
    original_image: Image.Image,
    attention_map: torch.Tensor,
    alpha: float = 0.75,
    interpolation: str = "nearest",
) -> str:
    """
    Creates a base64 PNG attention overlay.

    Parameters
    ----------
    original_image:
        PIL image before normalization. It will be resized to image_size x image_size.

    attention_map:
        Tensor of shape (12, 12), containing patch-level attention scores.

    image_size:
        Size of the model input image, e.g. 96.

    alpha:
        Strength of the attention heatmap overlay.

    interpolation:
        "nearest" for patch-faithful visualization,
        "bilinear" for smoother visualization.

    Returns
    -------
    str:
        Data URL string, e.g. "data:image/png;base64,..."
    """

    # Ensure attention is detached and on CPU
    attention = attention_map.detach().cpu().float()

    # Get Attention scores belonging t the classification token
    # Average over the attention heads
    attention = attention[0, :, 0, 1:].mean(dim=0).reshape(12,12)

    # Normalize to [0, 1]
    attention = attention - attention.min()
    attention = attention / (attention.max() + 1e-8)

    # Shape: (12, 12) -> (1, 1, 12, 12)
    attention = attention.unsqueeze(0).unsqueeze(0)

    # get size of the original image
    h, w = original_image.size

    if interpolation == "nearest":
        attention_upsampled = F.interpolate(
            attention,
            size=(w, h),
            mode="nearest",
        )
    elif interpolation == "bilinear":
        attention_upsampled = F.interpolate(
            attention,
            size=(w, h),
            mode="bilinear",
            align_corners=False,
        )
    else:
        raise ValueError("interpolation must be 'nearest' or 'bilinear'")

    # Shape: (1, 1, H, W) -> (H, W)
    attention_np = attention_upsampled.squeeze().numpy()

    # Resize original image to model input size
    image = original_image.convert("RGB")

    image_np = np.asarray(image).astype(np.float32) / 255.0

    # Convert attention map to colored heatmap
    #cmap = plt.get_cmap("jet")
    #heatmap = cmap(attention_np)[..., :3]  # remove alpha channel

    # Blend original image and heatmap
    overlay = (1 - alpha) * image_np + alpha * attention_np[:, :, np.newaxis] * image_np
    overlay = np.clip(overlay, 0, 1)

    # Convert to uint8 image
    overlay_uint8 = (overlay * 255).astype(np.uint8)
    overlay_image = Image.fromarray(overlay_uint8)

    # Save PNG to memory
    buffer = io.BytesIO()
    overlay_image.save(buffer, format="PNG")
    buffer.seek(0)

    # Encode as base64
    encoded = base64.b64encode(buffer.read()).decode("utf-8")

    return f"data:image/png;base64,{encoded}"