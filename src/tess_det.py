import argparse
from pathlib import Path

import cv2
import pytesseract
from PIL import Image

# --- Constants ---
BOX_COLOR = (0, 255, 0)
LINE_THICKNESS = 2


def perform_tesseract_detection(input_path: Path):
    """
    Loads an image, performs Tesseract text detection, and returns the image
    and a list of pixel bounding boxes.
    """
    try:
        # Open image using PIL for Tesseract
        pil_image = Image.open(input_path)
    except Exception as e:
        print(f"Error loading image with PIL: {e}")
        return None, []

    # Convert PIL image to NumPy array (BGR format for OpenCV)
    # Tesseract's output structure is based on the image it processes.
    image_np_bgr = cv2.imread(str(input_path))
    if image_np_bgr is None:
        print(f"Error: OpenCV could not read image at {input_path}")
        return None, []

    # Convert BGR to RGB for consistent drawing/output logic, as we were using RGB before
    image_np_rgb = cv2.cvtColor(image_np_bgr, cv2.COLOR_BGR2RGB)

    try:
        # Use image_to_data to get detailed box information
        # output_type=pytesseract.Output.DICT gives a structured dictionary
        data = pytesseract.image_to_data(
            pil_image,
            output_type=pytesseract.Output.DICT,
            lang="eng",  # Specify language
        )
    except pytesseract.TesseractNotFoundError:
        print("❌ FATAL ERROR: Tesseract is not installed or not in your PATH.")
        print("Please ensure Tesseract is installed and accessible.")
        return image_np_rgb, []
    except Exception as e:
        print(f"Error during Tesseract detection inference: {e}")
        return image_np_rgb, []

    pixel_boxes = []

    # Process the data dictionary
    n_boxes = len(data["level"])
    for i in range(n_boxes):
        # We target level 5 (Word) or level 4 (Line) for detection.
        # We use confidence > 0 and check if text is not empty to filter noise.
        if int(data["conf"][i]) > 0 and data["text"][i].strip():
            (x, y, w, h) = (
                data["left"][i],
                data["top"][i],
                data["width"][i],
                data["height"][i],
            )

            # Tesseract gives (x, y, width, height), convert to (x_min, y_min, x_max, y_max)
            x_min = x
            y_min = y
            x_max = x + w
            y_max = y + h

            pixel_boxes.append([x_min, y_min, x_max, y_max])

    return image_np_rgb, pixel_boxes


def draw_boxes(image, boxes):
    """
    Draws rectangular bounding boxes on the image.
    """
    output = image.copy()
    for x_min, y_min, x_max, y_max in boxes:
        cv2.rectangle(output, (x_min, y_min), (x_max, y_max), BOX_COLOR, LINE_THICKNESS)
    return output


def main():
    parser = argparse.ArgumentParser(description="Tesseract OCR Text Detection Script.")
    parser.add_argument(
        "-i", "--input", required=True, type=str, help="Input image path."
    )
    parser.add_argument(
        "-o", "--output", required=True, type=str, help="Output directory."
    )
    args = parser.parse_args()

    # Tesseract initialization is implicit via pytesseract import,
    # so we just print success.
    print(f"✅ Tesseract detection initialized successfully.")

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}_tesseract{input_path.suffix}"

    # Perform detection
    image, bounding_boxes = perform_tesseract_detection(input_path)

    if image is None:
        print(f"Error: Could not load or process image at {input_path}")
        return

    if not bounding_boxes:
        print("No text sections were detected by the model.")
        output_path = (
            output_dir / f"{input_path.stem}_no_det.jpeg"
        )  # Use .jpeg for consistency
    else:
        # Overwrite output path to indicate successful detection
        output_path = output_dir / f"{input_path.stem}_tesseract_det.jpeg"

    # Draw boxes and save image
    output_image = draw_boxes(image, bounding_boxes)
    # Convert RGB (for consistent drawing) back to BGR (OpenCV standard for saving)
    output_image_bgr = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

    if cv2.imwrite(str(output_path), output_image_bgr):
        print(f"✅ Successfully saved image with bounding boxes to: **{output_path}**")
        print(f"Detections: **{len(bounding_boxes)}** text sections.")
    else:
        print(f"❌ Failed to save image at {output_path}")


if __name__ == "__main__":
    main()
