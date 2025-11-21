# preproc/preproc_dit.py

import torch
from PIL import Image
from torchvision import transforms as T
from transformers import AutoImageProcessor

# Define the DiT model identifier
MODEL_ID = "microsoft/dit-base"

# --- DiT Configuration (Standard ViT/DiT Preprocessing) ---
DIT_SIZE = 640  # Standard image input size for ViT models
DIT_MEAN = [0.485, 0.456, 0.406]  # ImageNet Mean
DIT_STD = [0.229, 0.224, 0.225]  # ImageNet Standard Deviation
# ---------------------------------------------------------


def load_dit_processor():
    """Loads the DiT image processor."""
    print("Loading DiT image processor...")
    # DiT is a Vision Transformer, so we use AutoImageProcessor
    processor = AutoImageProcessor.from_pretrained(MODEL_ID)
    return processor


def preprocess_dit(img_path: str, processor) -> tuple[Image.Image, dict]:
    """
    Performs manual image preprocessing specific to DiT:
    1. Resizes image to a fixed square (DIT_SIZE x DIT_SIZE).
    2. Normalizes RGB using ImageNet mean/std.

    Args:
        img_path: Path to the input image file.
        processor: The loaded DiT AutoImageProcessor (used for configuration).

    Returns:
        A tuple: (original PIL Image, model input encoding dictionary)
    """
    # 1. Load the original PIL image
    img = Image.open(img_path).convert("RGB")

    # 2. Define the image transformation pipeline (Manual Square + Normalization)
    img_transform = T.Compose(
        [
            # FIX: Ensure InterpolationMode is modern if specified
            T.Resize((DIT_SIZE, DIT_SIZE), interpolation=T.InterpolationMode.BILINEAR),
            T.ToTensor(),
            T.Normalize(DIT_MEAN, DIT_STD),
        ]
    )
    # 3. Apply transform to create the pixel values tensor
    pixel_values = img_transform(img)

    # 4. Create encoding dictionary expected by the DiT model
    encoding = {
        # Add batch dimension (1, C, H, W)
        "pixel_values": pixel_values.unsqueeze(0),
    }

    # We return the original image for the GUI and the processed encoding
    return img, encoding
