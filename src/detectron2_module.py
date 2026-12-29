# detectron2_module.py

import layoutparser as lp
import numpy as np
from PIL import Image, ImageDraw

from layout_models import (
    PUBLAYNET_MASK_RCNN,
    config_path,
    ensure_config,
    weights_config,
)

# Configuration for the LayoutParser Detectron2 Model
D2_CONFIG = {
    "config_path": str(config_path(PUBLAYNET_MASK_RCNN)),
    "label_map": {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
    "extra_config": [
        "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
        0.8,
        *weights_config(PUBLAYNET_MASK_RCNN),
    ],
}

# Define a consistent color map for visualization
COLOR_MAP = {
    "Text": "blue",
    "Title": "magenta",
    "List": "green",
    "Table": "red",
    "Figure": "cyan",
}


class Detectron2Detector:
    """A module to handle Detectron2 model loading and inference via LayoutParser."""

    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self):
        """Initializes the Detectron2 model."""
        print("Loading Detectron2 Model (Mask R-CNN R50 FPN 3x)...")
        try:
            # Note: We use lp.models.Detectron2LayoutModel for robust import path
            self.model = lp.models.Detectron2LayoutModel(
                config_path=ensure_config(PUBLAYNET_MASK_RCNN),
                label_map=D2_CONFIG["label_map"],
                extra_config=D2_CONFIG["extra_config"],
            )
            print("Detectron2 model loaded.")
        except Exception as e:
            # We don't exit the application here, just log the error and set model to None
            print(
                f"ERROR: Failed to load Detectron2 model. Ensure installation is correct. Details: {e}"
            )
            self.model = None

    def detect_and_draw(self, img_path: str) -> Image.Image:
        """
        Loads image, runs Detectron2 inference, and draws bounding boxes.

        Returns: The annotated PIL Image.
        """
        if self.model is None:
            raise RuntimeError("Detectron2 model is not initialized.")

        # 1. Load Image
        img_pil = Image.open(img_path).convert("RGB")
        img_np = np.array(img_pil)
        img_out = img_pil.copy()  # Image to draw on

        # 2. Inference
        layout = self.model.detect(img_np)

        # 3. Drawing Bounding Boxes
        draw = ImageDraw.Draw(img_out)

        for element in layout:
            x_min, y_min, x_max, y_max = [int(c) for c in element.coordinates]
            label = element.type

            # Filter results to show only Table, Text, etc.
            color = COLOR_MAP.get(label, "black")

            # Draw the bounding box
            draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=color, width=3)

        print(f"Detectron2 Detection complete. Found {len(layout)} components.")
        return img_out
