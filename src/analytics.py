import argparse
import os

import cv2
import numpy as np
from PIL import Image

try:
    import layoutparser as lp
    import torch
    from layoutparser.models.detectron2 import Detectron2LayoutModel
except ImportError:
    print("\n!!! CRITICAL ERROR !!!")
    print(
        "The 'layoutparser' library and/or its required dependencies (Detectron2, PyTorch) are not installed or correctly configured."
    )
    print(
        "Please run: pip install 'layoutparser[full]' to enable full layout detection."
    )
    print(
        "If the error persists, check your PyTorch and CUDA installation compatibility."
    )
    print("!!! CRITICAL ERROR !!!\n")
    exit(1)


LOCAL_CONFIG_PATH = os.path.join(
    os.path.dirname(__file__), "..", "Models", "config.yml"
)

WEIGHTS_URL_FROM_CONFIG = (
    "https://www.dropbox.com/s/dgy9c10wykk4lq4/model_final.pth?dl=1"
)


def get_optimal_device():
    if torch.backends.mps.is_available():
        print("INFO: Using 'mps' device for high-speed inference on Apple Silicon.")
        return "mps"
    print("INFO: Using 'cpu' device for inference.")
    return "cpu"


OPTIMAL_DEVICE = get_optimal_device()

COLOR_MAP = {
    "Text": (255, 0, 0),
    "Title": (0, 0, 255),
    "List": (0, 255, 255),
    "Table": (255, 0, 255),
    "Figure": (0, 255, 0),
    "Caption": (0, 165, 255),
}


def visualize_document_layout(file_path, output_dir):
    print(f"Loading image from: {file_path}...")

    if not os.path.exists(LOCAL_CONFIG_PATH):
        print("\n!!! CRITICAL ERROR !!!")
        print(f"Local config file not found at expected path: {LOCAL_CONFIG_PATH}")
        print(
            "Please ensure you have placed 'config.yml' in the correct location: ../Models/config.yml"
        )
        print("!!! CRITICAL ERROR !!!\n")
        return

    try:
        image = Image.open(file_path).convert("RGB")
        image_np = np.array(image)
    except Exception as e:
        print(f"Error loading image: {e}")
        return

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(file_path))[0]

    print(f"Using local config file: {LOCAL_CONFIG_PATH}")

    model = Detectron2LayoutModel(
        config_path=LOCAL_CONFIG_PATH,
        model_path=WEIGHTS_URL_FROM_CONFIG,
        label_map={
            0: "Text",
            1: "Title",
            2: "List",
            3: "Table",
            4: "Figure",
            5: "Caption",
        },
        extra_config=[
            "MODEL.DEVICE",
            OPTIMAL_DEVICE,
            "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
            0.4,
        ],
    )

    print("Model initialized. Starting layout inference...")

    layout = model.detect(image)

    if not layout:
        print("Warning: The layout model did not detect any blocks in the image.")
        return

    print(f"Successfully detected {len(layout)} layout blocks.")

    image_annotated = lp.draw_box(
        image_np,
        layout,
        box_width=3,
        color_map={
            "Text": "red",
            "Title": "blue",
            "List": "green",
            "Table": "purple",
            "Figure": "pink",
            "Caption": "orange",
        },
    )

    image_annotated_bgr = cv2.cvtColor(np.array(image_annotated), cv2.COLOR_RGB2BGR)

    print("\n" + "=" * 50)
    print("      Deep Learning Layout Visualization Complete")
    print("=" * 50)

    if output_dir:
        output_image_path = os.path.join(output_dir, f"{base_name}_dla_layout.png")
        cv2.imwrite(output_image_path, image_annotated_bgr)
        print(f"\nSaved annotated layout image (PNG) to: {output_image_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Performs NO-OCR Document Layout Analysis using a Deep Learning model (Detectron2 via LayoutParser) to detect all document elements (tables, text, figures).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i",
        "--image_path",
        type=str,
        help="The file path to the scanned document image (e.g., 'invoice.png').",
    )

    parser.add_argument(
        "-o",
        "--output_path",
        type=str,
        default="output",
        help="The directory where the annotated layout image will be saved.",
    )

    args = parser.parse_args()

    if args.image_path is None:
        print(
            "Error: No image path provided. Use the -i flag or --help for instructions."
        )
        exit(1)

    visualize_document_layout(args.image_path, args.output_path)
