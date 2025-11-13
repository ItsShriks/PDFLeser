import argparse
from pathlib import Path

import cv2
import numpy as np
from paddleocr import PaddleOCR

BOX_COLOR = (0, 255, 0)
LINE_THICKNESS = 2


def perform_ocr_detection(ocr_engine, input_path: Path) -> list:
    if ocr_engine is None:
        print("ERROR: PaddleOCR engine not initialized.")
        return []
    print(f"Running detection using PaddleOCR on {input_path.name}...")
    try:
        results = ocr_engine.ocr(str(input_path), det=True, rec=False, cls=False)
    except Exception as e:
        print(f"Error during PaddleOCR detection: {e}")
        return []
    pixel_boxes = []
    if not results or not results[0]:
        print("Detection completed. Found 0 text sections.")
        return []
    for item in results[0]:
        polygon = np.array(item[0], dtype=np.int32)
        x_min, y_min = np.min(polygon[:, 0]), np.min(polygon[:, 1])
        x_max, y_max = np.max(polygon[:, 0]), np.max(polygon[:, 1])
        pixel_boxes.append([int(x_min), int(y_min), int(x_max), int(y_max)])
    print(f"Detection completed. Found {len(pixel_boxes)} text sections.")
    return pixel_boxes


def draw_boxes(image: np.ndarray, boxes: list) -> np.ndarray:
    output = image.copy()
    for x_min, y_min, x_max, y_max in boxes:
        cv2.rectangle(output, (x_min, y_min), (x_max, y_max), BOX_COLOR, LINE_THICKNESS)
    return output


def main():
    parser = argparse.ArgumentParser(description="PaddleOCR Text Detection Script.")
    parser.add_argument(
        "-i", "--input", required=True, type=str, help="Input image path."
    )
    parser.add_argument(
        "-o", "--output", required=True, type=str, help="Output directory."
    )
    args = parser.parse_args()

    try:
        ocr_engine = PaddleOCR(use_textline_orientation=False, lang="en")
        print(
            "✅ PaddleOCR initialized successfully (auto-downloading official models if missing)."
        )
    except Exception as e:
        print(f"❌ FATAL ERROR: Failed to initialize PaddleOCR engine.\nError: {e}")
        return

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found: {input_path}")
        return

    output_path = output_dir / f"{input_path.stem}_paddle{input_path.suffix}"
    boxes = perform_ocr_detection(ocr_engine, input_path)

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        print(f"Error reading image at {input_path}")
        return

    if not boxes:
        print("No text detected — saving original image.")
        output_path = output_dir / f"{input_path.stem}_no_det{input_path.suffix}"
        output_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        print(f"Saved: {output_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_image = draw_boxes(image, boxes)
    if cv2.imwrite(str(output_path), output_image):
        print(f"✅ Saved image with {len(boxes)} boxes: {output_path}")
    else:
        print("❌ Failed to save output image.")


if __name__ == "__main__":
    main()
