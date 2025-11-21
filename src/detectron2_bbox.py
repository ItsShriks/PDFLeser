import argparse
import os
import sys
from pathlib import Path

import numpy as np  # Import numpy at the top
from PIL import Image

# --- Robust Import for Standalone Module ---
# Assumes detectron2_module.py is in the same directory or accessible via path
try:
    # We use a placeholder for COLOR_MAP as it's typically defined in the module
    from detectron2_module import COLOR_MAP, D2_CONFIG, Detectron2Detector

    D2_AVAILABLE = True
except ImportError as e:
    print(
        f"Error: Could not import Detectron2Detector or its dependencies. Details: {e}"
    )
    D2_AVAILABLE = False
# -------------------------------------------

# --- Configuration (Copied from module for reference in print messages) ---
# FIX: Define MODEL_NAME properly
MODEL_NAME = "LayoutParser/FasterRCNN_R50_FPN_3x_PubLayNet"
# NOTE: D2_CONFIG is likely defined in the imported module, but kept here for context
# FIX: Removed the incomplete D2_CONFIG definition if it was intended to be pulled from the module
# D2_CONFIG = { ... }
# --------------------------------------------------------------------------


def run_detection_script(
    model_detector: Detectron2Detector, image_path: str, output_path: str
):
    """
    Handles file checks, runs detection via the module, and saves the output.
    """
    if not Path(image_path).is_file():
        raise FileNotFoundError(f"Input image not found at: {image_path}")

    print(f"Running detection on {Path(image_path).name} using {MODEL_NAME}...")

    # Run detection and get the Layout object and annotated PIL Image
    # NOTE: The detect_and_draw method usually returns a PIL Image
    layout_result, annotated_image_pil = model_detector.detect_and_draw(image_path)

    # Save Output
    # FIX: The result from detect_and_draw is usually a PIL Image, so no need for fromarray(np.array())
    annotated_image_pil.save(output_path)

    print(f"\n--- Detection Complete ---")
    # FIX: We now use the layout_result (a Layout object) to get the count
    print(f"Found {len(layout_result)} layout elements.")
    print(f"Output saved to: {output_path}")


if __name__ == "__main__":
    if not D2_AVAILABLE:
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description=f"Layout Detection using {MODEL_NAME} (LayoutParser)."
    )
    parser.add_argument(
        "--input_image",
        required=True,
        type=str,
        help="Path to the input document image file.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=".",
        help="Directory to save the output annotated image.",
    )
    args = parser.parse_args()

    input_path = Path(args.input_image)
    output_filename = f"{input_path.stem}_detected{input_path.suffix}"
    output_path = Path(args.output_dir) / output_filename

    try:
        # Initialize the detector module which loads the model once
        layout_detector = Detectron2Detector(
            config_path=D2_CONFIG["config_path"],
            label_map=D2_CONFIG["label_map"],
            extra_config=D2_CONFIG["extra_config"],
        )
        if layout_detector.model:
            # Removed redundant/misplaced numpy import
            run_detection_script(layout_detector, str(input_path), str(output_path))
        else:
            print(
                "\nExiting. Model could not be initialized. Check installation dependencies."
            )

    except Exception as e:
        print(f"\nFATAL RUNTIME ERROR: {e}")
