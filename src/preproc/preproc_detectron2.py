# preproc/preproc_detectron2.py

import layoutparser as lp
import numpy as np
from PIL import Image

from layout_models import PUBLAYNET_MASK_RCNN, ensure_config, weights_config

# Detectron2 model configuration is handled in detector.py


def load_detectron2_model():
    """Loads the Detectron2 LayoutParser model definition."""
    print("Initializing Detectron2 LayoutParser model config...")

    # We return the configuration parameters, not the heavy model itself.
    # The actual model instance will be created only once in the detector.
    config_params = {
        # Using a Fast R-CNN model fine-tuned on PubLayNet
        "config_path": ensure_config(PUBLAYNET_MASK_RCNN),
        "label_map": {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
        "extra_config": [
            "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
            0.8,
            *weights_config(PUBLAYNET_MASK_RCNN),
        ],
    }
    return config_params


def preprocess_detectron2(img_path: str) -> tuple[Image.Image, np.ndarray]:
    """
    Loads and prepares the image for Detectron2 inference via LayoutParser.

    Returns:
        A tuple: (original PIL Image, image as numpy array)
    """
    # 1. Load the original PIL image
    img_pil = Image.open(img_path).convert("RGB")

    # 2. Convert to numpy array (LayoutParser's preferred input format)
    img_np = np.array(img_pil)

    return img_pil, img_np
