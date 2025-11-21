# preproc/preproc_layoutlmv3.py

import torch
from PIL import Image
from torchvision import transforms as T

# Define the LayoutLMv3 model identifier
MODEL_ID = "microsoft/layoutlmv3-base"

# --- LayoutLMv3 Configuration ---
# LayoutLMv3 is commonly used with a fixed resolution (e.g., 224 or 512).
LMV3_SIZE = 224  # Standard image input size for LayoutLMv3
LMV3_MEAN = [0.485, 0.456, 0.406]  # ImageNet Mean
LMV3_STD = [0.229, 0.224, 0.225]  # ImageNet Standard Deviation
# --------------------------------


def load_layoutlmv3_processor():
    """Loads the LayoutLMv3 processor but we only use it for tokenization in the main app."""
    # We still need the processor to handle tokenization and box scaling,
    # even if we manually handle the image part.
    from transformers import AutoProcessor

    print("Loading LayoutLMv3 processor...")
    processor = AutoProcessor.from_pretrained(MODEL_ID, apply_ocr=False)
    return processor


def preprocess_layoutlmv3(img_path: str, processor) -> tuple[Image.Image, dict]:
    """
    Performs manual image preprocessing specific to LayoutLMv3:
    1. Resizes image to a fixed square (LMV3_SIZE x LMV3_SIZE).
    2. Normalizes RGB using ImageNet mean/std.

    Args:
        img_path: Path to the input image file.
        processor: The loaded LayoutLMv3 AutoProcessor (used for tokenizing/boxes).

    Returns:
        A tuple: (original PIL Image, model input encoding dictionary)
    """
    # 1. Load the original PIL image
    img = Image.open(img_path).convert("RGB")

    # 2. Define the image transformation pipeline
    img_transform = T.Compose(
        [
            # FIX: Ensure InterpolationMode is modern if specified
            T.Resize(
                (LMV3_SIZE, LMV3_SIZE), interpolation=T.InterpolationMode.BILINEAR
            ),
            T.ToTensor(),
            T.Normalize(LMV3_MEAN, LMV3_STD),
        ]
    )
    # 3. Apply transform to create the pixel values tensor
    pixel_values = img_transform(img)

    # 4. Define dummy text and normalized boxes for multimodal input
    dummy_words = ["<document>"]
    dummy_boxes = [[0, 0, 1000, 1000]]

    # 5. Use the processor for tokenization (text input) and tensor preparation
    # FIX: Pass the original image as a list to the 'images' argument.
    # We use the original image here, but the processor skips its processing
    # because we are overriding 'pixel_values' later. However, it still needs
    # the image structure to generate correct input IDs and attention masks for the text tokens.
    encoding = processor(
        images=[img],  # <--- REQUIRED POSITIONAL ARGUMENT FIX
        text=dummy_words,
        boxes=dummy_boxes,
        return_tensors="pt",
    )

    # 6. Manually insert the pixel_values (image tensor) into the encoding
    # This step overrides the image processing done (or skipped) by the processor with our manual tensor.
    encoding["pixel_values"] = pixel_values.unsqueeze(
        0
    )  # Add batch dimension (1, C, H, W)

    return img, encoding
