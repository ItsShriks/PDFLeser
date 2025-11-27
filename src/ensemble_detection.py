"""
document_layout_ensemble.py

Ensemble layout detection using LayoutParser + Tesseract + OpenCV.

Functions:
- ensemble_detection(image): combine Detectron2 mask and faster models
- comprehensive_layout_detection(image): adds OCR fallback and gap detection
- detect_text_regions(image): Tesseract-based text block detection -> lp.Layout
- detect_gaps(layout, image_shape): find large blank regions as candidate blocks
- remove_overlapping_boxes(layout, iou_threshold=0.5): NMS on layoutparser.Layout
- compute_iou(box1, box2): IoU between two layout blocks

Requirements:
pip install layoutparser[detectron2] pytesseract opencv-python-headless numpy
Tesseract binary must be installed and in PATH.
"""

import logging
from typing import List, Optional, Tuple

import cv2
import layoutparser as lp
import numpy as np
import pytesseract

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Preset configurations
PRESETS = {
    "default": {
        "score_thresh": 0.2,
        "nms_thresh": 0.1,
        "iou_threshold": 0.5,
        "min_gap_size": 50,
        "psm": 6,
        "min_conf": 0.0,
        "description": "Default balanced settings",
    },
    "clean": {
        "score_thresh": 0.35,
        "nms_thresh": 0.15,
        "iou_threshold": 0.4,
        "min_gap_size": 60,
        "psm": 6,
        "min_conf": 0.0,
        "description": "For clean documents (papers, reports)",
    },
    "complex": {
        "score_thresh": 0.2,
        "nms_thresh": 0.25,
        "iou_threshold": 0.6,
        "min_gap_size": 30,
        "psm": 3,
        "min_conf": 0.0,
        "description": "For complex/dense layouts (magazines, flyers)",
    },
    "forms": {
        "score_thresh": 0.25,
        "nms_thresh": 0.2,
        "iou_threshold": 0.5,
        "min_gap_size": 40,
        "psm": 11,
        "min_conf": 30.0,
        "description": "For forms and sparse text",
    },
    "accurate": {
        "score_thresh": 0.3,
        "nms_thresh": 0.15,
        "iou_threshold": 0.35,
        "min_gap_size": 35,
        "psm": 3,
        "min_conf": 0.0,
        "description": "Maximum accuracy (slower)",
    },
}


from pathlib import Path

# Resolve local config paths
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
MASK_CONFIG_PATH = PROJECT_ROOT / "Models" / "config_mask_rcnn_R_50_FPN_3x.yml"
FAST_CONFIG_PATH = PROJECT_ROOT / "Models" / "config_faster_rcnn_R_50_FPN_3x.yml"

def ensemble_detection(
    image: np.ndarray,
    mask_config: str = str(MASK_CONFIG_PATH),
    fast_config: str = str(FAST_CONFIG_PATH),
    score_thresh: float = 0.2,
    nms_thresh: float = 0.1,
    label_map: Optional[dict] = None,
    iou_threshold: float = 0.5,
) -> lp.Layout:
    """
    Run two Detectron2 models (mask & faster) and combine results.

    Args:
        image: RGB numpy image (H,W,3)
        mask_config: layoutparser config path for mask model
        fast_config: layoutparser config path for faster model
        score_thresh: detection score threshold to set in extra_config
        nms_thresh: NMS threshold for detections
        label_map: optional label map dict
        iou_threshold: IoU threshold for final deduplication

    Returns:
        lp.Layout with combined detections.
    """
    if label_map is None:
        label_map = {0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"}

    extra_cfg = [
        "MODEL.ROI_HEADS.SCORE_THRESH_TEST",
        score_thresh,
        "MODEL.ROI_HEADS.NMS_THRESH_TEST",
        nms_thresh,
    ]
    # Initialize models
    mask_model = lp.Detectron2LayoutModel(
        config_path=mask_config, extra_config=extra_cfg, label_map=label_map
    )

    fast_model = lp.Detectron2LayoutModel(
        config_path=fast_config, extra_config=extra_cfg, label_map=label_map
    )
    # Get predictions (layoutparser returns lp.Layout)
    mask_layout: lp.Layout = mask_model.detect(image)
    fast_layout: lp.Layout = fast_model.detect(image)

    combined: List[lp.LayoutElement] = []

    # Ensure every element has a 'score' attribute
    for ele in [*mask_layout, *fast_layout]:
        if not hasattr(ele, "score") or ele.score is None:
            ele.score = 0.5  # default if missing
        combined.append(ele)

    combined_layout = lp.Layout(combined)
    # Quick dedupe with a lenient IoU threshold then return
    return remove_overlapping_boxes(combined_layout, iou_threshold=iou_threshold)


def comprehensive_layout_detection(
    image: np.ndarray,
    score_thresh: float = 0.2,
    nms_thresh: float = 0.1,
    iou_threshold: float = 0.5,
    min_gap_size: int = 50,
    psm: int = 6,
    min_conf: float = 0.0,
) -> lp.Layout:
    """
    Combine ensemble detections with OCR-based text blocks and gap detection,
    then remove overlaps via NMS and return final layout.

    Args:
        image: Input image (BGR or RGB numpy array)
        score_thresh: Detection score threshold for models (0.1-0.5)
        nms_thresh: NMS threshold for initial detections (0.05-0.3)
        iou_threshold: IoU threshold for final overlap removal (0.3-0.7)
        min_gap_size: Minimum gap size in pixels to detect (20-100)
        psm: Tesseract page segmentation mode (3, 6, 11, etc.)
        min_conf: Minimum OCR confidence to accept (0-100)

    Returns:
        lp.Layout with final detected regions
    """
    # Ensure image is RGB for layoutparser
    if image.ndim == 3 and image.shape[2] == 3:
        rgb_image = image
    else:
        # Try to convert BGR->RGB (common with cv2.imread)
        rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 1) Ensemble detection (Detectron2)
    ensemble_layout = ensemble_detection(
        rgb_image,
        score_thresh=score_thresh,
        nms_thresh=nms_thresh,
        iou_threshold=iou_threshold,
    )

    # 2) OCR fallback: detect text regions
    text_layout = detect_text_regions(rgb_image, psm=psm, min_conf=min_conf)
    # Give OCR blocks a lower default score
    for ele in text_layout:
        ele.score = getattr(ele, "score", 0.3)

    # 3) Combine
    combined = lp.Layout([*ensemble_layout, *text_layout])

    # 4) Gap detection on the combined map (use original image shape)
    gap_blocks = detect_gaps(combined, rgb_image.shape, min_gap_size=min_gap_size)
    for b in gap_blocks:
        b.score = getattr(b, "score", 0.2)

    combined_all = lp.Layout([*combined, *gap_blocks])

    # 5) Final cleanup (NMS)
    final = remove_overlapping_boxes(combined_all, iou_threshold=iou_threshold)

    return final


def detect_text_regions(
    image: np.ndarray, oem: int = 3, psm: int = 6, min_conf: float = 0.0
) -> lp.Layout:
    """
    Use pytesseract to detect words, group them into blocks and return lp.Layout.

    Args:
        image: Input image (RGB)
        oem: OCR Engine Mode (0-3)
        psm: Page Segmentation Mode (0-13)
        min_conf: Minimum confidence threshold (0-100)

    Returns:
        lp.Layout of lp.TextBlock elements with block coordinates and optional scores.
    """
    # pytesseract expects RGB
    if image.ndim == 3 and image.shape[2] == 3:
        rgb = image
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    custom_oem_psm = f"--oem {oem} --psm {psm}"
    data = pytesseract.image_to_data(
        rgb, output_type=pytesseract.Output.DICT, config=custom_oem_psm
    )

    n = len(data["text"])
    blocks: List[dict] = []
    current = None

    for i in range(n):
        text = data["text"][i].strip()
        if text == "":
            # End current block (if any)
            if current is not None:
                blocks.append(current)
                current = None
            continue

        x = int(data["left"][i])
        y = int(data["top"][i])
        w = int(data["width"][i])
        h = int(data["height"][i])

        # Handle conf as either int or string
        conf_val = data["conf"][i]
        if isinstance(conf_val, (int, float)):
            conf = float(conf_val)
        elif isinstance(conf_val, str):
            conf = (
                float(conf_val)
                if conf_val.replace(".", "", 1).lstrip("-").isdigit()
                else 0.0
            )
        else:
            conf = 0.0

        # Filter by minimum confidence
        if conf < min_conf:
            continue

        # Start new block if none
        if current is None:
            current = {"x1": x, "y1": y, "x2": x + w, "y2": y + h, "conf": conf}
        else:
            # If the new box is close horizontally/vertically, expand current block.
            # A simple heuristic: if vertically overlapping or within a small y-gap
            vert_overlap = not (y > current["y2"] + 20 or (y + h) < current["y1"] - 20)
            if vert_overlap:
                current["x1"] = min(current["x1"], x)
                current["y1"] = min(current["y1"], y)
                current["x2"] = max(current["x2"], x + w)
                current["y2"] = max(current["y2"], y + h)
                current["conf"] = max(current["conf"], conf)
            else:
                blocks.append(current)
                current = {"x1": x, "y1": y, "x2": x + w, "y2": y + h, "conf": conf}

    if current is not None:
        blocks.append(current)

    layout_blocks: List[lp.TextBlock] = []
    for b in blocks:
        rect = lp.Rectangle(b["x1"], b["y1"], b["x2"], b["y2"])
        tb = lp.TextBlock(block=rect, type="Text")
        tb.score = max(
            0.0, min(1.0, b.get("conf", 0.3) / 100.0)
        )  # normalize conf if present
        layout_blocks.append(tb)

    return lp.Layout(layout_blocks)


def detect_gaps(
    layout: lp.Layout,
    image_shape: Tuple[int, int, Optional[int]],
    min_gap_size: int = 50,
) -> List[lp.TextBlock]:
    """
    Detect large empty regions (gaps) in the image given current layout blocks.

    Args:
        layout: lp.Layout of detected regions
        image_shape: (H,W,...) of the image
        min_gap_size: minimum width AND height to consider a gap valid

    Returns:
        List of lp.TextBlock representing gaps/empty areas.
    """
    height, width = image_shape[0], image_shape[1]

    mask = np.zeros((height, width), dtype=np.uint8)

    for box in layout:
        x1, y1, x2, y2 = map(
            int, [box.block.x_1, box.block.y_1, box.block.x_2, box.block.y_2]
        )
        # Clip coordinates
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    inv_mask = cv2.bitwise_not(mask)
    contours, _ = cv2.findContours(inv_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    gap_blocks: List[lp.TextBlock] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w >= min_gap_size and h >= min_gap_size:
            rect = lp.Rectangle(x, y, x + w, y + h)
            tb = lp.TextBlock(block=rect, type="Text")
            gap_blocks.append(tb)

    return gap_blocks


def remove_overlapping_boxes(
    layout: lp.Layout, iou_threshold: float = 0.5
) -> lp.Layout:
    """
    Simple NMS: keep highest-score boxes and remove boxes with IoU > threshold.
    """
    boxes = list(layout)  # copy
    # Sort by score (missing/None -> 0.0)
    boxes_sorted = sorted(
        boxes, key=lambda x: float(getattr(x, "score", 0.0) or 0.0), reverse=True
    )

    filtered: List[lp.LayoutElement] = []
    while boxes_sorted:
        current = boxes_sorted.pop(0)
        filtered.append(current)
        keep = []
        for other in boxes_sorted:
            if compute_iou(current, other) < iou_threshold:
                keep.append(other)
        boxes_sorted = keep

    return lp.Layout(filtered)


def compute_iou(box1, box2) -> float:
    x1 = max(box1.block.x_1, box2.block.x_1)
    y1 = max(box1.block.y_1, box2.block.y_1)
    x2 = min(box1.block.x_2, box2.block.x_2)
    y2 = min(box1.block.y_2, box2.block.y_2)

    if x2 <= x1 or y2 <= y1:
        return 0.0

    intersection = (x2 - x1) * (y2 - y1)
    area1 = (box1.block.x_2 - box1.block.x_1) * (box1.block.y_2 - box1.block.y_1)
    area2 = (box2.block.x_2 - box2.block.x_1) * (box2.block.y_2 - box2.block.y_1)

    union = area1 + area2 - intersection
    return intersection / union if union > 0 else 0.0


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run comprehensive layout detection on an image.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Available Presets:
  default  - Default balanced settings
  clean    - For clean documents (papers, reports)
  complex  - For complex/dense layouts (magazines, flyers)
  forms    - For forms and sparse text
  accurate - Maximum accuracy (slower)

Examples:
  python ensemble_detection.py image.jpg --preset clean --save output.jpg
  python ensemble_detection.py image.jpg --score-thresh 0.3 --iou-threshold 0.4
  python ensemble_detection.py image.jpg --preset forms --psm 11
        """,
    )

    parser.add_argument("image_path", help="Path to the image file")
    parser.add_argument("--save", help="Save drawn result to this path", default=None)

    # Preset selection
    parser.add_argument(
        "--preset",
        choices=list(PRESETS.keys()),
        default="default",
        help="Use a predefined configuration preset (default: default)",
    )

    # Individual parameter overrides
    parser.add_argument(
        "--score-thresh",
        type=float,
        help="Detection score threshold (0.1-0.5). Overrides preset.",
    )
    parser.add_argument(
        "--nms-thresh", type=float, help="NMS threshold (0.05-0.3). Overrides preset."
    )
    parser.add_argument(
        "--iou-threshold",
        type=float,
        help="IoU threshold for overlap removal (0.3-0.7). Overrides preset.",
    )
    parser.add_argument(
        "--min-gap-size",
        type=int,
        help="Minimum gap size in pixels (20-100). Overrides preset.",
    )
    parser.add_argument(
        "--psm",
        type=int,
        choices=[0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
        help="Tesseract page segmentation mode. Overrides preset.",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        help="Minimum OCR confidence (0-100). Overrides preset.",
    )

    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="List all available presets and exit",
    )

    args = parser.parse_args()

    # List presets if requested
    if args.list_presets:
        print("\nAvailable Presets:\n")
        for name, config in PRESETS.items():
            print(f"{name:10s} - {config['description']}")
            print(
                f"           score_thresh={config['score_thresh']}, "
                f"nms_thresh={config['nms_thresh']}, "
                f"iou_threshold={config['iou_threshold']}"
            )
            print(
                f"           min_gap_size={config['min_gap_size']}, "
                f"psm={config['psm']}, "
                f"min_conf={config['min_conf']}\n"
            )
        exit(0)

    # Load preset configuration
    config = PRESETS[args.preset].copy()
    logger.info(f"Using preset: {args.preset} - {config['description']}")

    # Override with command-line arguments if provided
    if args.score_thresh is not None:
        config["score_thresh"] = args.score_thresh
        logger.info(f"Overriding score_thresh: {args.score_thresh}")
    if args.nms_thresh is not None:
        config["nms_thresh"] = args.nms_thresh
        logger.info(f"Overriding nms_thresh: {args.nms_thresh}")
    if args.iou_threshold is not None:
        config["iou_threshold"] = args.iou_threshold
        logger.info(f"Overriding iou_threshold: {args.iou_threshold}")
    if args.min_gap_size is not None:
        config["min_gap_size"] = args.min_gap_size
        logger.info(f"Overriding min_gap_size: {args.min_gap_size}")
    if args.psm is not None:
        config["psm"] = args.psm
        logger.info(f"Overriding psm: {args.psm}")
    if args.min_conf is not None:
        config["min_conf"] = args.min_conf
        logger.info(f"Overriding min_conf: {args.min_conf}")

    # Load image
    img_bgr = cv2.imread(args.image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Could not read image: {args.image_path}")

    logger.info(f"Processing image: {args.image_path}")
    logger.info(f"Configuration: {config}")

    # Run detection with configuration
    final_layout = comprehensive_layout_detection(
        img_bgr,
        score_thresh=config["score_thresh"],
        nms_thresh=config["nms_thresh"],
        iou_threshold=config["iou_threshold"],
        min_gap_size=config["min_gap_size"],
        psm=config["psm"],
        min_conf=config["min_conf"],
    )

    logger.info(f"Detected {len(final_layout)} regions")

    # Draw boxes on a copy of original (BGR)
    out = img_bgr.copy()
    for el in final_layout:
        x1, y1, x2, y2 = map(
            int, [el.block.x_1, el.block.y_1, el.block.x_2, el.block.y_2]
        )
        # Safely handle None scores
        score = getattr(el, "score", 0.0)
        score = 0.0 if score is None else float(score)
        caption = f"{getattr(el, 'type', '')}:{round(score, 2)}"
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            out,
            caption,
            (x1, max(10, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )

    if args.save:
        cv2.imwrite(args.save, out)
        logger.info("Saved visualization to %s", args.save)
    else:
        # Show in a window (if available)
        cv2.imshow("layout", out)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
