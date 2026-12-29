import argparse
import os
import time
from pathlib import Path
from typing import List, Optional, Tuple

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
        "The 'layoutparser' library and/or its required dependencies are not installed."
    )
    print("Please run: pip install 'layoutparser[full]'")
    exit(1)


from layout_models import ensure_config, weights_config

# Available pre-trained models
AVAILABLE_MODELS = {
    "publaynet_fast": {
        "path": "PubLayNet/faster_rcnn_R_50_FPN_3x",
        "labels": {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
        "description": "Fast, good for scientific papers (default, may miss invoice elements)",
    },
    "publaynet_accurate": {
        "path": "PubLayNet/mask_rcnn_X_101_32x8d_FPN_3x",
        "labels": {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
        "description": "Most accurate for scientific papers, slower",
    },
    "primalayout": {
        "path": "PrimaLayout/mask_rcnn_R_50_FPN_3x",
        "labels": {
            0: "TextRegion",
            1: "ImageRegion",
            2: "TableRegion",
            3: "MathsRegion",
            4: "SeparatorRegion",
            5: "other",
        },
        "description": "BEST for invoices/business documents - historical & modern layouts",
    },
    "tablebank": {
        "path": "TableBank/faster_rcnn_R_50_FPN_3x",
        "labels": {0: "Table"},
        "description": "Specialized for table detection only",
    },
    "newspaper": {
        "path": "NewspaperNavigator/faster_rcnn_R_50_FPN_3x",
        "labels": {
            0: "Photograph",
            1: "Illustration",
            2: "Map",
            3: "Comics/Cartoon",
            4: "Editorial Cartoon",
            5: "Headline",
            6: "Advertisement",
        },
        "description": "For newspaper-style layouts",
    },
}

COLOR_MAP = {
    "Text": "red",
    "Title": "blue",
    "List": "green",
    "Table": "purple",
    "Figure": "pink",
    "Caption": "orange",
    "TextRegion": "red",
    "ImageRegion": "green",
    "TableRegion": "purple",
    "MathsRegion": "cyan",
    "SeparatorRegion": "yellow",
    "other": "gray",
}


def get_optimal_device() -> str:
    """Detect the best available device with proper priority."""
    if torch.cuda.is_available():
        device = "cuda"
        print(f"INFO: Using CUDA GPU ({torch.cuda.get_device_name(0)}) for inference.")
        # Enable optimizations
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = "mps"
        print("INFO: Using MPS (Apple Silicon) for inference.")
    else:
        device = "cpu"
        print("INFO: Using CPU for inference (consider GPU for better performance).")
        # Enable CPU optimizations
        torch.set_num_threads(os.cpu_count() or 4)

    return device


class LayoutDetector:
    """Layout detector with model caching."""

    _models = {}  # Cache multiple models

    def __init__(self, model_name: str = "primalayout", confidence: float = 0.5):
        """
        Initialize detector with specified model.

        Args:
            model_name: One of the keys in AVAILABLE_MODELS
            confidence: Detection confidence threshold (0.0-1.0)
        """
        self.model_name = model_name
        self.confidence = confidence

        # Create cache key
        cache_key = f"{model_name}_{confidence}"

        # Load model if not cached
        if cache_key not in self._models:
            self._initialize_model(model_name, confidence, cache_key)

        self._model = self._models[cache_key]

    def _initialize_model(self, model_name: str, confidence: float, cache_key: str):
        """Initialize the model and cache it."""
        if model_name not in AVAILABLE_MODELS:
            raise ValueError(
                f"Unknown model: {model_name}\n"
                f"Available models: {list(AVAILABLE_MODELS.keys())}"
            )

        model_config = AVAILABLE_MODELS[model_name]

        print(f"Initializing '{model_name}' model...")
        print(f"Description: {model_config['description']}")
        print(f"Confidence threshold: {confidence}")

        device = get_optimal_device()

        model = Detectron2LayoutModel(
            config_path=ensure_config(model_config["path"]),
            label_map=model_config["labels"],
            extra_config=[
                *weights_config(model_config["path"]),
                "MODEL.DEVICE",
                device,
                "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
                confidence,
                "MODEL.ROI_HEADS.NMS_THRESH_TEST",
                0.5,
            ],
        )

        self._models[cache_key] = model
        print("Model initialized successfully.\n")

    def detect(self, image: np.ndarray) -> lp.Layout:
        """Perform layout detection on an image."""
        return self._model.detect(image)

    def cleanup(self):
        """Clean up GPU memory."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_image_optimized(file_path: str) -> Optional[np.ndarray]:
    """Load image efficiently using OpenCV directly."""
    if not os.path.exists(file_path):
        print(f"Error: File not found: {file_path}")
        return None

    try:
        # Load directly as RGB using OpenCV (faster than PIL)
        image = cv2.imread(file_path)
        if image is None:
            raise ValueError("Failed to load image")

        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image_rgb

    except Exception as e:
        print(f"Error loading image {file_path}: {e}")
        return None


def process_single_image(
    file_path: str,
    detector: LayoutDetector,
    output_dir: Optional[str] = None,
    visualize: bool = True,
) -> Tuple[Optional[lp.Layout], float]:
    """Process a single image and return layout + processing time."""

    print(f"Processing: {os.path.basename(file_path)}")

    # Load image
    start_time = time.time()
    image_np = load_image_optimized(file_path)
    if image_np is None:
        return None, 0

    load_time = time.time() - start_time

    # Detect layout
    start_time = time.time()
    layout = detector.detect(image_np)
    detect_time = time.time() - start_time

    total_time = load_time + detect_time

    if not layout:
        print(f"  ⚠ No layout elements detected")
        return layout, total_time

    print(f"  ✓ Detected {len(layout)} elements in {detect_time:.3f}s")

    # Visualize if requested
    if visualize and output_dir:
        start_time = time.time()
        save_visualization(file_path, image_np, layout, output_dir)
        vis_time = time.time() - start_time
        total_time += vis_time

    return layout, total_time


def save_visualization(
    file_path: str, image_np: np.ndarray, layout: lp.Layout, output_dir: str
):
    """Save annotated visualization."""
    os.makedirs(output_dir, exist_ok=True)
    base_name = Path(file_path).stem

    # Draw boxes
    image_annotated = lp.draw_box(
        image_np,
        layout,
        box_width=3,
        color_map=COLOR_MAP,
    )

    # Convert to BGR for OpenCV
    image_bgr = cv2.cvtColor(np.array(image_annotated), cv2.COLOR_RGB2BGR)

    # Save
    output_path = os.path.join(output_dir, f"{base_name}_layout.png")
    cv2.imwrite(output_path, image_bgr)
    print(f"  💾 Saved to: {output_path}")


def process_batch(
    image_paths: List[str],
    output_dir: Optional[str] = None,
    visualize: bool = True,
    model_name: str = "primalayout",
    confidence: float = 0.5,
) -> None:
    """Process multiple images efficiently."""

    detector = LayoutDetector(model_name=model_name, confidence=confidence)

    print(f"\n{'=' * 60}")
    print(f"Processing {len(image_paths)} images...")
    print(f"{'=' * 60}\n")

    total_time = 0
    successful = 0

    for i, image_path in enumerate(image_paths, 1):
        print(f"[{i}/{len(image_paths)}] ", end="")

        layout, proc_time = process_single_image(
            image_path, detector, output_dir, visualize
        )

        if layout is not None:
            successful += 1
            total_time += proc_time

        print()

    # Cleanup
    detector.cleanup()

    # Summary
    print(f"{'=' * 60}")
    print(f"SUMMARY")
    print(f"{'=' * 60}")
    print(f"Processed: {successful}/{len(image_paths)} images")
    print(f"Total time: {total_time:.2f}s")
    print(f"Average: {total_time / successful:.3f}s per image")
    print(f"{'=' * 60}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Optimized Document Layout Detection using Deep Learning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-i",
        "--image_path",
        type=str,
        help="Single image path or directory containing images",
    )

    parser.add_argument(
        "-o",
        "--output_path",
        type=str,
        default="output",
        help="Output directory for annotated images",
    )

    parser.add_argument(
        "-m",
        "--model",
        type=str,
        default="primalayout",
        choices=list(AVAILABLE_MODELS.keys()),
        help="Model to use for detection (primalayout recommended for invoices)",
    )

    parser.add_argument(
        "-c",
        "--confidence",
        type=float,
        default=0.5,
        help="Detection confidence threshold (0.0-1.0, lower = more detections)",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all available models and exit",
    )

    parser.add_argument(
        "--no-viz",
        action="store_true",
        help="Skip visualization (faster, detection only)",
    )

    args = parser.parse_args()

    # List models and exit
    if args.list_models:
        print("\nAvailable Models:")
        print("=" * 80)
        for name, config in AVAILABLE_MODELS.items():
            print(f"\n{name}:")
            print(f"  {config['description']}")
            print(f"  Labels: {list(config['labels'].values())}")
        print("\n" + "=" * 80)
        print("\nRecommended for invoices/business documents: primalayout")
        print("Usage: python script.py -i invoice.png -m primalayout -c 0.4\n")
        exit(0)

    if args.image_path is None:
        print("Error: No image path provided. Use -i or --help")
        exit(1)

    # Collect image paths
    image_paths = []
    path = Path(args.image_path)

    if path.is_file():
        image_paths = [str(path)]
    elif path.is_dir():
        # Find all images in directory
        extensions = {".png", ".jpg", ".jpeg", ".tiff", ".bmp"}
        image_paths = [
            str(f) for f in path.rglob("*") if f.suffix.lower() in extensions
        ]
        if not image_paths:
            print(f"No images found in {path}")
            exit(1)
    else:
        print(f"Error: Path does not exist: {path}")
        exit(1)

    # Process
    process_batch(
        image_paths,
        output_dir=args.output_path if not args.no_viz else None,
        visualize=not args.no_viz,
        model_name=args.model,
        confidence=args.confidence,
    )


if __name__ == "__main__":
    main()
