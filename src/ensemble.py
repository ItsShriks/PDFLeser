import os
from typing import Dict, List, Optional, Tuple

import cv2
import layoutparser as lp
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pytesseract
import torch
from PIL import Image
from ultralytics import YOLO

from layout_models import (
    PUBLAYNET_MASK_RCNN,
    ensure_config,
    find_yolo11_weights,
    weights_config,
)

# YOLO models use other class names than PubLayNet. Translate them so that boxes
# from both models can be merged. Names not listed here are kept unchanged.
YOLO_TO_PUBLAYNET = {
    # DocLayNet classes (pretrained models)
    "caption": "Text",
    "footnote": "Text",
    "formula": "Text",
    "list-item": "List",
    "page-footer": "Text",
    "page-header": "Text",
    "picture": "Figure",
    "section-header": "Title",
    "table": "Table",
    "text": "Text",
    "title": "Title",
    # Invoice dataset (fine-tuned models); also has "table"
    "section": "Text",
}


class DocumentLayoutExtractor:
    """
    Extract document layouts using ensemble of YOLO11 and Mask R-CNN models.
    Handles overlaps using IoU-based merging.
    Performs OCR on text-based elements using Tesseract.
    """

    def __init__(
        self,
        score_threshold: float = 0.5,
        nms_threshold: float = 0.5,
        yolo_model_path: Optional[str] = None,
        use_yolo: bool = True,
        use_maskrcnn: bool = True,
        tesseract_cmd: Optional[str] = None,
        ocr_lang: str = "eng",
        ocr_config: str = "--oem 3 --psm 6",
    ):
        """
        Initialize the layout extractor with ensemble models and OCR.

        Args:
            score_threshold: ROI_HEADS_SCORE_THRESH_TEST
            nms_threshold: ROI_HEADS_NMS_THRESH_TEST
            yolo_model_path: Path to YOLO11 model (if None, uses pretrained)
            use_yolo: Whether to use YOLO11 in ensemble
            use_maskrcnn: Whether to use Mask R-CNN in ensemble
            tesseract_cmd: Path to tesseract executable (auto-detect if None)
            ocr_lang: Tesseract language (default: 'eng', can be 'eng+deu+fra' etc.)
            ocr_config: Tesseract configuration string
        """
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.use_yolo = use_yolo
        self.use_maskrcnn = use_maskrcnn

        # OCR configuration
        self.ocr_lang = ocr_lang
        self.ocr_config = ocr_config
        if tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd

        # Test Tesseract installation
        try:
            pytesseract.get_tesseract_version()
            print(f"Tesseract OCR version: {pytesseract.get_tesseract_version()}")
            print(f"OCR Language: {ocr_lang}")
        except Exception as e:
            print(f"Warning: Tesseract not found or not configured properly: {e}")
            print("OCR functionality will be disabled.")

        # Label mapping for PubLayNet
        self.label_map = {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}

        # Text-based element types that should have OCR applied
        self.text_element_types = {"Text", "Title", "List"}

        # Initialize YOLO11 model
        if self.use_yolo:
            print("Loading YOLO11 model...")
            try:
                if yolo_model_path:
                    self.yolo_model = YOLO(yolo_model_path)
                    print(f"Loaded custom YOLO11 model from: {yolo_model_path}")
                else:
                    self.yolo_model = YOLO("yolo11n.pt")  # nano model for speed
                    print("Loaded YOLO11 pretrained model (yolo11n)")
                    print(
                        "Note: For best results, fine-tune YOLO11 on PubLayNet dataset"
                    )

                # Configure YOLO parameters
                self.yolo_model.overrides["conf"] = score_threshold
                self.yolo_model.overrides["iou"] = nms_threshold

            except Exception as e:
                print(f"Warning: Could not load YOLO11 model: {e}")
                self.use_yolo = False

        # Initialize Mask R-CNN model
        if self.use_maskrcnn:
            print("Loading Mask R-CNN R50-FPN-3x model...")
            try:
                self.mask_rcnn = lp.Detectron2LayoutModel(
                    ensure_config(PUBLAYNET_MASK_RCNN),
                    extra_config=[
                        *weights_config(PUBLAYNET_MASK_RCNN),
                        "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
                        score_threshold,
                        "MODEL.ROI_HEADS.NMS_THRESH_TEST",
                        nms_threshold,
                    ],
                    label_map=self.label_map,
                )
            except Exception as e:
                print(f"Warning: Could not load Mask R-CNN model: {e}")
                self.use_maskrcnn = False

        if not self.use_yolo and not self.use_maskrcnn:
            raise RuntimeError("At least one model must be successfully loaded!")

        # Color map for visualization
        self.color_map = {
            "Text": "blue",
            "Title": "red",
            "List": "green",
            "Table": "purple",
            "Figure": "orange",
            "Logo": "cyan",
        }

    def perform_ocr(
        self, image: np.ndarray, block: lp.TextBlock, preprocessing: str = "auto"
    ) -> Dict:
        """
        Perform OCR on a specific region of the image.

        Args:
            image: Full document image
            block: Layout block to extract text from
            preprocessing: OCR preprocessing method ('auto', 'grayscale', 'threshold', 'denoise', 'none')

        Returns:
            Dictionary with OCR results including text, confidence, and word-level data
        """
        try:
            # Extract region
            x1, y1, x2, y2 = map(int, block.coordinates)

            # Add padding to improve OCR accuracy
            padding = 5
            x1 = max(0, x1 - padding)
            y1 = max(0, y1 - padding)
            x2 = min(image.shape[1], x2 + padding)
            y2 = min(image.shape[0], y2 + padding)

            roi = image[y1:y2, x1:x2]

            if roi.size == 0:
                return {"text": "", "confidence": 0.0, "words": []}

            # Preprocessing based on block type and method
            if preprocessing == "auto":
                # Auto-select based on element type
                if block.type == "Title":
                    preprocessing = "threshold"
                elif block.type == "Text":
                    preprocessing = "grayscale"
                else:
                    preprocessing = "denoise"

            if preprocessing == "grayscale":
                roi = (
                    cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
                    if len(roi.shape) == 3
                    else roi
                )
            elif preprocessing == "threshold":
                roi = (
                    cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
                    if len(roi.shape) == 3
                    else roi
                )
                # Adaptive thresholding for better results
                roi = cv2.adaptiveThreshold(
                    roi, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
                )
            elif preprocessing == "denoise":
                roi = (
                    cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
                    if len(roi.shape) == 3
                    else roi
                )
                roi = cv2.fastNlMeansDenoising(roi, None, 10, 7, 21)

            # Convert to PIL Image
            pil_roi = Image.fromarray(roi)

            # Perform OCR with detailed data
            ocr_data = pytesseract.image_to_data(
                pil_roi,
                lang=self.ocr_lang,
                config=self.ocr_config,
                output_type=pytesseract.Output.DICT,
            )

            # Extract text
            text = pytesseract.image_to_string(
                pil_roi, lang=self.ocr_lang, config=self.ocr_config
            ).strip()

            # Calculate average confidence
            confidences = [int(conf) for conf in ocr_data["conf"] if conf != "-1"]
            avg_confidence = np.mean(confidences) if confidences else 0.0

            # Extract word-level information
            words = []
            n_boxes = len(ocr_data["text"])
            for i in range(n_boxes):
                if int(ocr_data["conf"][i]) > 0:  # Only include confident detections
                    word_info = {
                        "text": ocr_data["text"][i],
                        "confidence": int(ocr_data["conf"][i]),
                        "bbox": {
                            "x": ocr_data["left"][i],
                            "y": ocr_data["top"][i],
                            "w": ocr_data["width"][i],
                            "h": ocr_data["height"][i],
                        },
                    }
                    words.append(word_info)

            return {
                "text": text,
                "confidence": avg_confidence,
                "words": words,
                "preprocessing": preprocessing,
            }

        except Exception as e:
            print(f"OCR error for block {block.type}: {e}")
            return {"text": "", "confidence": 0.0, "words": []}

    def extract_text_from_layout(
        self,
        image: np.ndarray,
        layout: lp.Layout,
        perform_ocr: bool = True,
        ocr_preprocessing: str = "auto",
    ) -> lp.Layout:
        """
        Perform OCR on all text-based elements in the layout.

        Args:
            image: Document image
            layout: Detected layout
            perform_ocr: Whether to perform OCR
            ocr_preprocessing: OCR preprocessing method

        Returns:
            Layout with OCR text added to blocks
        """
        if not perform_ocr:
            return layout

        print(f"\nPerforming OCR on text elements...")

        for block in layout:
            # Only OCR text-based elements
            if block.type in self.text_element_types:
                ocr_result = self.perform_ocr(image, block, ocr_preprocessing)

                # Add OCR data to block
                block.text = ocr_result["text"]
                block.ocr_confidence = ocr_result["confidence"]
                block.ocr_words = ocr_result["words"]

                # Print preview
                preview = (
                    block.text[:100] + "..." if len(block.text) > 100 else block.text
                )
                print(
                    f"  {block.type} (conf: {ocr_result['confidence']:.1f}%): {preview}"
                )

        return layout

    def yolo_to_layout(self, yolo_results, image_shape) -> lp.Layout:
        """
        Convert YOLO11 detection results to LayoutParser Layout format.

        Args:
            yolo_results: YOLO detection results
            image_shape: Shape of the image

        Returns:
            Layout object
        """
        blocks = []

        if yolo_results and len(yolo_results) > 0:
            result = yolo_results[0]  # First image results

            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
                scores = result.boxes.conf.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)

                for box, score, cls in zip(boxes, scores, classes):
                    if score >= self.score_threshold:
                        x1, y1, x2, y2 = box

                        # Use the model's own class names, translated to PubLayNet
                        name = result.names[int(cls)]
                        label = YOLO_TO_PUBLAYNET.get(name.lower(), name)

                        block = lp.TextBlock(
                            block=lp.Rectangle(x1, y1, x2, y2),
                            type=label,
                            score=float(score),
                        )
                        blocks.append(block)

        return lp.Layout(blocks)

    def calculate_iou(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float],
    ) -> float:
        """
        Calculate Intersection over Union (IoU) between two bounding boxes.

        Args:
            box1, box2: Bounding boxes as (x1, y1, x2, y2)

        Returns:
            IoU score
        """
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2

        # Calculate intersection area
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)

        if x2_i < x1_i or y2_i < y1_i:
            return 0.0

        intersection = (x2_i - x1_i) * (y2_i - y1_i)

        # Calculate union area
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0

    def merge_overlapping_boxes(
        self, layouts: List[lp.Layout], iou_threshold: float = 0.3
    ) -> lp.Layout:
        """
        Merge overlapping detections from different models using IoU-based merging.

        Args:
            layouts: List of layout detections from different models
            iou_threshold: IoU threshold for merging

        Returns:
            Merged layout
        """
        if not layouts:
            return lp.Layout()

        # Combine all detections
        all_blocks = []
        for layout in layouts:
            all_blocks.extend(layout)

        if not all_blocks:
            return lp.Layout()

        # Assign default scores if missing
        for block in all_blocks:
            if not hasattr(block, "score") or block.score is None:
                block.score = 0.5

        # Sort by score (descending)
        all_blocks.sort(key=lambda x: x.score, reverse=True)

        merged_blocks = []
        used = [False] * len(all_blocks)

        for i, block1 in enumerate(all_blocks):
            if used[i]:
                continue

            # Find all overlapping blocks
            overlapping = [i]
            box1 = (
                block1.coordinates[0],
                block1.coordinates[1],
                block1.coordinates[2],
                block1.coordinates[3],
            )

            for j, block2 in enumerate(all_blocks[i + 1 :], start=i + 1):
                if used[j]:
                    continue

                box2 = (
                    block2.coordinates[0],
                    block2.coordinates[1],
                    block2.coordinates[2],
                    block2.coordinates[3],
                )

                iou = self.calculate_iou(box1, box2)

                if iou > iou_threshold and block1.type == block2.type:
                    overlapping.append(j)

            # Merge overlapping boxes (weighted average by score)
            if len(overlapping) > 1:
                total_score = sum(all_blocks[idx].score for idx in overlapping)

                x1 = (
                    sum(
                        all_blocks[idx].coordinates[0] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                y1 = (
                    sum(
                        all_blocks[idx].coordinates[1] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                x2 = (
                    sum(
                        all_blocks[idx].coordinates[2] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )
                y2 = (
                    sum(
                        all_blocks[idx].coordinates[3] * all_blocks[idx].score
                        for idx in overlapping
                    )
                    / total_score
                )

                avg_score = total_score / len(overlapping)

                merged_block = lp.TextBlock(
                    block=lp.Rectangle(x1, y1, x2, y2),
                    type=block1.type,
                    score=avg_score,
                )
            else:
                merged_block = block1

            merged_blocks.append(merged_block)
            for idx in overlapping:
                used[idx] = True

        return lp.Layout(merged_blocks)

    def extract_layout(
        self,
        image_path: str,
        use_ensemble: bool = True,
        merge_iou_threshold: float = 0.3,
        perform_ocr: bool = True,
        ocr_preprocessing: str = "auto",
    ) -> Tuple[np.ndarray, lp.Layout]:
        """
        Extract layout from document image and perform OCR.

        Args:
            image_path: Path to document image
            use_ensemble: Whether to use ensemble of models
            merge_iou_threshold: IoU threshold for merging overlaps
            perform_ocr: Whether to perform OCR on text elements
            ocr_preprocessing: OCR preprocessing method

        Returns:
            Tuple of (image, layout with OCR text)
        """
        # Read image using OpenCV
        image = cv2.imread(image_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        print(f"Image shape: {image_rgb.shape}")

        layouts = []

        if use_ensemble:
            print("Running ensemble detection...")

            # YOLO11 detection
            if self.use_yolo:
                print("Running YOLO11 detection...")
                yolo_results = self.yolo_model.predict(
                    image_rgb,
                    conf=self.score_threshold,
                    iou=self.nms_threshold,
                    verbose=False,
                )
                layout_yolo = self.yolo_to_layout(yolo_results, image_rgb.shape)
                layouts.append(layout_yolo)
                print(f"YOLO11 detections: {len(layout_yolo)}")

            # Mask R-CNN detection
            if self.use_maskrcnn:
                print("Running Mask R-CNN detection...")
                layout_mask = self.mask_rcnn.detect(image_rgb)
                layouts.append(layout_mask)
                print(f"Mask R-CNN detections: {len(layout_mask)}")

            # Merge overlapping detections
            if len(layouts) > 1:
                layout = self.merge_overlapping_boxes(
                    layouts, iou_threshold=merge_iou_threshold
                )
                print(f"Merged detections: {len(layout)}")
            elif len(layouts) == 1:
                layout = layouts[0]
            else:
                layout = lp.Layout()
        else:
            # Use only one model
            if self.use_yolo:
                print("Running YOLO11 detection (single model)...")
                yolo_results = self.yolo_model.predict(
                    image_rgb,
                    conf=self.score_threshold,
                    iou=self.nms_threshold,
                    verbose=False,
                )
                layout = self.yolo_to_layout(yolo_results, image_rgb.shape)
            elif self.use_maskrcnn:
                print("Running Mask R-CNN detection (single model)...")
                layout = self.mask_rcnn.detect(image_rgb)
            else:
                layout = lp.Layout()

            print(f"Single model detections: {len(layout)}")

        # Perform OCR on text elements
        if perform_ocr:
            layout = self.extract_text_from_layout(
                image_rgb, layout, perform_ocr=True, ocr_preprocessing=ocr_preprocessing
            )

        return image_rgb, layout

    def visualize_layout(
        self,
        image: np.ndarray,
        layout: lp.Layout,
        figsize: Tuple[int, int] = (15, 10),
        show_scores: bool = True,
    ):
        """
        Visualize detected layout with bounding boxes using matplotlib.

        Args:
            image: Document image
            layout: Detected layout
            figsize: Figure size
            show_scores: Whether to show confidence scores
        """
        fig, ax = plt.subplots(1, figsize=figsize)
        ax.imshow(image)

        # Group by type for legend
        type_counts = {}

        for block in layout:
            x1, y1, x2, y2 = block.coordinates
            width = x2 - x1
            height = y2 - y1

            color = self.color_map.get(block.type, "yellow")

            # Draw bounding box
            rect = patches.Rectangle(
                (x1, y1),
                width,
                height,
                linewidth=2,
                edgecolor=color,
                facecolor="none",
                linestyle="-",
                alpha=0.8,
            )
            ax.add_patch(rect)

            # Add label
            score_text = (
                f" ({block.score:.2f})"
                if show_scores and hasattr(block, "score")
                else ""
            )
            label = f"{block.type}{score_text}"

            ax.text(
                x1,
                y1 - 5,
                label,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7),
                fontsize=9,
                color="white",
                weight="bold",
            )

            # Count types for summary
            type_counts[block.type] = type_counts.get(block.type, 0) + 1

        ax.axis("off")

        # Create title based on models used
        models_used = []
        if self.use_yolo:
            models_used.append("YOLO11")
        if self.use_maskrcnn:
            models_used.append("Mask R-CNN")
        title = f"Document Layout Analysis ({' + '.join(models_used)} Ensemble)"

        plt.title(title, fontsize=14, weight="bold", pad=20)

        # Add summary text
        summary = "Detected: " + ", ".join(
            [f"{k}: {v}" for k, v in type_counts.items()]
        )
        plt.figtext(
            0.5,
            0.02,
            summary,
            ha="center",
            fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5),
        )

        plt.tight_layout()
        plt.show()

    def get_layout_summary(self, layout: lp.Layout) -> Dict:
        """
        Get summary statistics of detected layout.

        Returns:
            Dictionary with layout statistics
        """
        summary = {"total_elements": len(layout), "by_type": {}, "avg_scores": {}}

        for block in layout:
            block_type = block.type
            summary["by_type"][block_type] = summary["by_type"].get(block_type, 0) + 1

            if hasattr(block, "score") and block.score is not None:
                if block_type not in summary["avg_scores"]:
                    summary["avg_scores"][block_type] = []
                summary["avg_scores"][block_type].append(block.score)

        # Calculate average scores
        for block_type, scores in summary["avg_scores"].items():
            summary["avg_scores"][block_type] = np.mean(scores)

        return summary


def save_layout_regions(
    image: np.ndarray, layout: lp.Layout, output_dir: str, prefix: str = "region"
):
    """
    Save each detected layout region as a separate JPEG file.

    Args:
        image: Document image (RGB format)
        layout: Detected layout with regions
        output_dir: Directory to save region images
        prefix: Prefix for saved filenames (default: "region")
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Sort blocks by reading order (top to bottom, left to right)
    sorted_blocks = sorted(layout, key=lambda b: (b.coordinates[1], b.coordinates[0]))

    # Counter for each region type
    type_counters = {}

    print(f"\nSaving {len(sorted_blocks)} regions to: {output_dir}")

    for idx, block in enumerate(sorted_blocks):
        # Get coordinates
        x1, y1, x2, y2 = map(int, block.coordinates)

        # Add padding (optional, helps with edge cases)
        padding = 5
        x1 = max(0, x1 - padding)
        y1 = max(0, y1 - padding)
        x2 = min(image.shape[1], x2 + padding)
        y2 = min(image.shape[0], y2 + padding)

        # Extract region
        region = image[y1:y2, x1:x2]

        # Skip empty regions
        if region.size == 0:
            print(f"  Skipping empty region {idx}")
            continue

        # Update counter for this type
        block_type = block.type.lower().replace(" ", "_")
        type_counters[block_type] = type_counters.get(block_type, 0) + 1

        # Create filename
        # Format: region_000_text_1.jpg, region_001_title_1.jpg, etc.
        filename = f"{prefix}_{idx:03d}_{block_type}_{type_counters[block_type]}.jpg"
        filepath = os.path.join(output_dir, filename)

        # Convert RGB to BGR for OpenCV
        region_bgr = cv2.cvtColor(region, cv2.COLOR_RGB2BGR)

        # Save with high quality
        cv2.imwrite(filepath, region_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])

        # Print info
        score_info = f" (score: {block.score:.2f})" if hasattr(block, "score") else ""
        text_preview = ""
        if hasattr(block, "text") and block.text:
            preview = block.text[:50].replace("\n", " ")
            text_preview = (
                f' - "{preview}..."' if len(block.text) > 50 else f' - "{preview}"'
            )

        print(f"  {filename}: {block.type}{score_info}{text_preview}")

    # Print summary
    print(f"\n✓ Saved {len(sorted_blocks)} regions to {output_dir}")
    print(f"  Types: {dict(type_counters)}")

    return len(sorted_blocks)


def parse_arguments():
    """Parse command line arguments with comprehensive help."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Document Layout Extraction using Ensemble Models (YOLO11 + Mask R-CNN)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with YOLO11 + Mask R-CNN ensemble + OCR
  python ensemble.py --input document.jpg

  # Disable OCR
  python ensemble.py --input document.jpg --no-ocr

  # Multi-language OCR (English + German)
  python ensemble.py --input document.jpg --ocr-lang eng+deu

  # Save extracted text to file
  python ensemble.py --input document.jpg --text-output extracted.txt

  # Use only YOLO11
  python ensemble.py --input document.jpg --only-yolo

  # Use custom YOLO11 model with OCR
  python ensemble.py --input document.jpg --yolo-model path/to/yolo11_publaynet.pt

  # Custom Tesseract path
  python ensemble.py --input document.jpg --tesseract-cmd "C:\\Program Files\\Tesseract-OCR\\tesseract.exe"

  # Adjust OCR preprocessing
  python ensemble.py --input document.jpg --ocr-preprocessing threshold

  # Save both JSON and text output
  python ensemble.py --input document.jpg --json-output layout.json --text-output text.txt

  # Full customization
  python ensemble.py --input document.jpg --score-threshold 0.6 \\
      --nms-threshold 0.45 --merge-iou 0.35 --ocr-lang eng+fra \\
      --output layout.png --text-output extracted.txt -v

Installation Requirements:
  pip install layoutparser detectron2 opencv-python matplotlib torch torchvision ultralytics pytesseract pillow

  # Install Tesseract OCR:
  # Ubuntu/Debian: sudo apt-get install tesseract-ocr
  # MacOS: brew install tesseract
  # Windows: Download from https://github.com/UB-Mannheim/tesseract/wiki

  # For additional languages:
  # Ubuntu/Debian: sudo apt-get install tesseract-ocr-[lang]
  # Example: sudo apt-get install tesseract-ocr-deu tesseract-ocr-fra

Training YOLO11 on PubLayNet:
  1. Download PubLayNet dataset
  2. Convert to YOLO format
  3. Train: yolo train model=yolo11n.pt data=publaynet.yaml epochs=100
        """,
    )

    # Required arguments
    parser.add_argument(
        "--input",
        "-i",
        type=str,
        required=True,
        help="Path to input document image (jpg, png, pdf, etc.)",
    )

    # Model selection
    model_select = parser.add_argument_group("Model Selection")
    model_select.add_argument(
        "--yolo-model",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to YOLO11 model (default: YOLO11 document-layout model in Models/)",
    )
    model_select.add_argument(
        "--only-yolo", action="store_true", help="Use only YOLO11 model (no Mask R-CNN)"
    )
    model_select.add_argument(
        "--only-maskrcnn",
        action="store_true",
        help="Use only Mask R-CNN model (no YOLO11)",
    )

    # OCR configuration
    ocr_group = parser.add_argument_group("OCR Configuration")
    ocr_group.add_argument(
        "--no-ocr", action="store_true", help="Disable OCR text extraction"
    )
    ocr_group.add_argument(
        "--ocr-lang",
        type=str,
        default="eng+deu",
        metavar="LANG",
        help="Tesseract language(s) (default: eng+deu, examples: eng+deu, fra, chi_sim)",
    )
    ocr_group.add_argument(
        "--ocr-preprocessing",
        type=str,
        choices=["auto", "grayscale", "threshold", "denoise", "none"],
        default="auto",
        help="OCR image preprocessing method (default: auto)",
    )
    ocr_group.add_argument(
        "--tesseract-cmd",
        type=str,
        default=None,
        metavar="PATH",
        help="Path to tesseract executable (auto-detect if not specified)",
    )
    ocr_group.add_argument(
        "--ocr-config",
        type=str,
        default="--oem 3 --psm 6",
        metavar="CONFIG",
        help='Tesseract configuration string (default: "--oem 3 --psm 6")',
    )

    # Model configuration
    model_group = parser.add_argument_group("Model Configuration")
    model_group.add_argument(
        "--score-threshold",
        "-s",
        type=float,
        default=0.1,
        metavar="FLOAT",
        help="Minimum confidence score for detections (default: 0.1, range: 0.0-1.0)",
    )
    model_group.add_argument(
        "--nms-threshold",
        "-n",
        type=float,
        default=0.1,
        metavar="FLOAT",
        help="Non-Maximum Suppression threshold (default: 0.1, range: 0.0-1.0)",
    )
    model_group.add_argument(
        "--no-ensemble",
        action="store_true",
        help="Disable ensemble mode (use single model only)",
    )

    # Merging configuration
    merge_group = parser.add_argument_group("Overlap Merging Configuration")
    merge_group.add_argument(
        "--merge-iou",
        "-m",
        type=float,
        default=0.7,
        metavar="FLOAT",
        help="IoU threshold for merging overlapping detections (default: 0.7, range: 0.0-1.0)",
    )

    # Visualization configuration
    viz_group = parser.add_argument_group("Visualization Configuration")
    viz_group.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        metavar="PATH",
        help="Output directory to save cropped region images as separate JPEG files",
    )

    viz_group.add_argument(
        "--figsize",
        type=int,
        nargs=2,
        default=[15, 10],
        metavar=("WIDTH", "HEIGHT"),
        help="Figure size in inches (default: 15 10)",
    )
    viz_group.add_argument(
        "--no-scores",
        action="store_true",
        help="Hide confidence scores in visualization",
    )
    viz_group.add_argument(
        "--no-display",
        action="store_true",
        help="Do not display the visualization (only save if --output is specified)",
    )

    # Output configuration
    output_group = parser.add_argument_group("Output Configuration")
    output_group.add_argument(
        "--json-output",
        type=str,
        default=None,
        metavar="PATH",
        help="Save layout data as JSON file (includes OCR text if enabled)",
    )
    output_group.add_argument(
        "--text-output",
        type=str,
        default=None,
        metavar="PATH",
        help="Save extracted text to a text file",
    )
    output_group.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Print detailed information during processing",
    )

    args = parser.parse_args()

    # Validate arguments
    if args.score_threshold < 0 or args.score_threshold > 1:
        parser.error("--score-threshold must be between 0.0 and 1.0")
    if args.nms_threshold < 0 or args.nms_threshold > 1:
        parser.error("--nms-threshold must be between 0.0 and 1.0")
    if args.merge_iou < 0 or args.merge_iou > 1:
        parser.error("--merge-iou must be between 0.0 and 1.0")
    if args.only_yolo and args.only_maskrcnn:
        parser.error("Cannot use both --only-yolo and --only-maskrcnn")

    return args


def save_layout_json(layout: lp.Layout, output_path: str, include_ocr: bool = True):
    """Save layout data to JSON file with optional OCR text."""
    import json

    layout_data = {"total_elements": len(layout), "elements": []}

    for idx, block in enumerate(layout):
        element = {
            "id": idx,
            "type": block.type,
            "bbox": {
                "x1": float(block.coordinates[0]),
                "y1": float(block.coordinates[1]),
                "x2": float(block.coordinates[2]),
                "y2": float(block.coordinates[3]),
            },
            "score": float(block.score) if hasattr(block, "score") else None,
        }

        # Add OCR data if available
        if include_ocr and hasattr(block, "text"):
            element["text"] = block.text
            element["ocr_confidence"] = (
                float(block.ocr_confidence)
                if hasattr(block, "ocr_confidence")
                else None
            )
            if hasattr(block, "ocr_words"):
                element["words"] = block.ocr_words

        layout_data["elements"].append(element)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(layout_data, f, indent=2, ensure_ascii=False)

    print(f"Layout data saved to: {output_path}")


def save_text_output(layout: lp.Layout, output_path: str):
    """
    Save extracted text to a text file in reading order.

    Args:
        layout: Layout with OCR text
        output_path: Path to output text file
    """
    # Sort blocks by reading order (top to bottom, left to right)
    text_blocks = [b for b in layout if hasattr(b, "text") and b.text]
    text_blocks.sort(key=lambda b: (b.coordinates[1], b.coordinates[0]))

    with open(output_path, "w", encoding="utf-8") as f:
        for block in text_blocks:
            f.write(f"[{block.type}]\n")
            f.write(f"{block.text}\n")
            if hasattr(block, "ocr_confidence"):
                f.write(f"(Confidence: {block.ocr_confidence:.1f}%)\n")
            f.write("\n" + "=" * 80 + "\n\n")

    print(f"Text output saved to: {output_path}")


# Main execution
if __name__ == "__main__":
    import sys

    # Parse arguments
    args = parse_arguments()

    if args.verbose:
        print("=== Document Layout Extraction ===")
        print(f"Input: {args.input}")
        print(f"Score Threshold: {args.score_threshold}")
        print(f"NMS Threshold: {args.nms_threshold}")
        print(f"Merge IoU: {args.merge_iou}")

        if args.only_yolo:
            print("Mode: YOLO11 only")
        elif args.only_maskrcnn:
            print("Mode: Mask R-CNN only")
        else:
            print("Mode: YOLO11 + Mask R-CNN Ensemble")
        print()

    try:
        # Determine which models to use
        use_yolo = not args.only_maskrcnn
        use_maskrcnn = not args.only_yolo

        # Initialize extractor
        if args.verbose:
            print("Initializing models...")

        extractor = DocumentLayoutExtractor(
            score_threshold=args.score_threshold,
            nms_threshold=args.nms_threshold,
            yolo_model_path=args.yolo_model or str(find_yolo11_weights()),
            use_yolo=use_yolo,
            use_maskrcnn=use_maskrcnn,
            tesseract_cmd=args.tesseract_cmd,
            ocr_lang=args.ocr_lang,
            ocr_config=args.ocr_config,
        )

        # Extract layout
        if args.verbose:
            print(f"Processing image: {args.input}")

        image, layout = extractor.extract_layout(
            args.input,
            use_ensemble=not args.no_ensemble,
            merge_iou_threshold=args.merge_iou,
            perform_ocr=not args.no_ocr,
            ocr_preprocessing=args.ocr_preprocessing,
        )

        # Get and print summary
        summary = extractor.get_layout_summary(layout)
        print("\n=== Layout Summary ===")
        print(f"Total elements: {summary['total_elements']}")
        print(f"By type: {summary['by_type']}")
        if args.verbose and summary["avg_scores"]:
            print(f"Average scores by type:")
            for block_type, score in summary["avg_scores"].items():
                print(f"  {block_type}: {score:.3f}")

        # Save JSON if requested
        if args.json_output:
            save_layout_json(layout, args.json_output, include_ocr=not args.no_ocr)

        # Save text output if requested
        if args.text_output and not args.no_ocr:
            save_text_output(layout, args.text_output)

        # Visualize
        if not args.no_display or args.output:
            extractor.visualize_layout(
                image,
                layout,
                figsize=tuple(args.figsize),
                show_scores=not args.no_scores,
            )

            # Save output
            if args.output:
                save_layout_regions(image, layout, args.output, prefix="region")

            # Display
            if not args.no_display:
                plt.show()
            else:
                plt.close()

        print("\n✓ Processing completed successfully!")

    except FileNotFoundError:
        print(f"Error: Image file not found: {args.input}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        if args.verbose:
            import traceback

            traceback.print_exc()
        print("\nMake sure to:")
        print(
            "1. Install: pip install layoutparser detectron2 opencv-python matplotlib ultralytics pytesseract pillow"
        )
        print("2. Install Tesseract OCR:")
        print("   - Ubuntu/Debian: sudo apt-get install tesseract-ocr")
        print("   - MacOS: brew install tesseract")
        print("   - Windows: https://github.com/UB-Mannheim/tesseract/wiki")
        print("3. Provide a valid document image path")
        print("4. For YOLO11: Fine-tune on PubLayNet for best results")
        print("5. For custom YOLO: Use --yolo-model path/to/model.pt")
        sys.exit(1)
