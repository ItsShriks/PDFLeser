import torch
from PIL import Image
from torchvision import transforms as T

# ImageNet normalization parameters
DETR_MEAN = [0.485, 0.456, 0.406]
DETR_STD = [0.229, 0.224, 0.225]
MIN_SIDE = 800
MAX_SIDE = 1333


def manual_resize(img: Image.Image) -> Image.Image:
    """
    Resizes the image such that the shortest side is at least MIN_SIDE
    and the largest side is at most MAX_SIDE.
    """
    w, h = img.size

    # Calculate scale factor for minimum side constraint
    scale = MIN_SIDE / min(w, h)

    # Calculate new dimensions
    new_w, new_h = int(w * scale), int(h * scale)

    # Check if the largest side exceeds the maximum constraint
    if max(new_w, new_h) > MAX_SIDE:
        # Re-calculate scale factor based on maximum side constraint
        scale = MAX_SIDE / max(new_w, new_h)
        new_w, new_h = int(w * scale), int(h * scale)

    # --- FIX APPLIED HERE ---

    return img.resize((new_w, new_h), Image.Resampling.BILINEAR)


def preprocess_detr(img_path: str):
    """
    Performs manual preprocessing specific to the DETR model, including:
    1. Resizing (shortest side >= 800, longest side <= 1333).
    2. Conversion to tensor and ImageNet normalization.

    Returns:
        A tuple: (original PIL Image, model input tensors)
    """
    # 1. Load the original PIL image
    img = Image.open(img_path).convert("RGB")

    # 2. Manual Resizing
    img_resized = manual_resize(img.copy())

    # 3. Normalization and Tensor Conversion
    # T.ToTensor() converts PIL image (H, W, C) to Tensor (C, H, W) in [0, 1]
    # T.Normalize applies the mean and standard deviation
    transform = T.Compose([T.ToTensor(), T.Normalize(DETR_MEAN, DETR_STD)])

    # input_ids is now the normalized torch tensor: (C, H, W)
    input_ids = transform(img_resized).unsqueeze(0)  # Add batch dimension

    # We return the original, unresized/unmodified image for the GUI to display
    # and the processed tensor for the model.
    return img, input_ids
