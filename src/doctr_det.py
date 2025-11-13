import argparse
from pathlib import Path

import cv2
import torch
from doctr.io import DocumentFile
from doctr.models.detection import db_resnet50
from doctr.models.preprocessor import PreProcessor

BOX_COLOR = (0, 255, 0)
LINE_THICKNESS = 2
DET_MODEL_NAME = "db_resnet50"
DEFAULT_INPUT_SIZE = (1024, 1024)

PREPROCESSOR = PreProcessor(output_size=DEFAULT_INPUT_SIZE, batch_size=1)


def perform_doctr_detection(detector, input_path: Path):
    try:
        doc = DocumentFile.from_images(str(input_path))
    except Exception as e:
        print(f"Error loading image with DocTR DocumentFile: {e}")
        return None, []

    try:
        input_tensor_list = PREPROCESSOR(doc)

        prediction = detector(input_tensor_list[0])

    except Exception as e:
        print(f"Error during DocTR detection inference: {e}")
        return doc[0], []

    image_np = doc[0]
    pixel_boxes = []
    height, width = image_np.shape[:2]

    preds_tensor = None

    if isinstance(prediction, torch.Tensor):
        preds_tensor = prediction
    elif (
        isinstance(prediction, list)
        and len(prediction) > 0
        and isinstance(prediction[0], torch.Tensor)
    ):
        preds_tensor = prediction[0]
    elif isinstance(prediction, dict) and any(
        isinstance(v, torch.Tensor) for v in prediction.values()
    ):
        if "preds" in prediction:
            preds_tensor = prediction["preds"]
        elif "out" in prediction:
            preds_tensor = prediction["out"]
        else:
            preds_tensor = next(
                (v for v in prediction.values() if isinstance(v, torch.Tensor)), None
            )

    if preds_tensor is not None:
        norm_boxes_np = preds_tensor.cpu().numpy()[:, :4]

        for box in norm_boxes_np:
            x_min = int(box[0] * width)
            y_min = int(box[1] * height)
            x_max = int(box[2] * width)
            y_max = int(box[3] * height)
            pixel_boxes.append([x_min, y_min, x_max, y_max])

    elif hasattr(prediction, "pages") and prediction.pages:
        try:
            page = prediction.pages[0]
            for block in page.blocks:
                for line in block.lines:
                    for word in line.words:
                        norm_box = word.geometry
                        x_min = int(norm_box[0][0] * width)
                        y_min = int(norm_box[0][1] * height)
                        x_max = int(norm_box[1][0] * width)
                        y_max = int(norm_box[1][1] * height)
                        pixel_boxes.append([x_min, y_min, x_max, y_max])
        except IndexError:
            pass

    return image_np, pixel_boxes


def draw_boxes(image, boxes):
    output = image.copy()
    for x_min, y_min, x_max, y_max in boxes:
        cv2.rectangle(output, (x_min, y_min), (x_max, y_max), BOX_COLOR, LINE_THICKNESS)
    return output


def main():
    parser = argparse.ArgumentParser(
        description="DocTR Text Detection Script using db_resnet50."
    )
    parser.add_argument(
        "-i", "--input", required=True, type=str, help="Input image path."
    )
    parser.add_argument(
        "-o", "--output", required=True, type=str, help="Output directory."
    )
    args = parser.parse_args()

    try:
        detector = db_resnet50(pretrained=True).eval()
        print(
            f"✅ DocTR detector initialized successfully with model: **{DET_MODEL_NAME}**"
        )
    except Exception as e:
        print(
            f"❌ FATAL ERROR: Failed to initialize DocTR detector ({DET_MODEL_NAME})."
        )
        print(f"Error: {e}")
        return

    input_path = Path(args.input)
    output_dir = Path(args.output)

    if not input_path.exists():
        print(f"Error: Input file not found at {input_path}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{input_path.stem}_doctr{input_path.suffix}"

    image, bounding_boxes = perform_doctr_detection(detector, input_path)

    if image is None:
        print(f"Error: Could not load or process image at {input_path}")
        return

    if not bounding_boxes:
        print("No text sections were detected by the model.")
        output_path = output_dir / f"{input_path.stem}_no_det{input_path.suffix}"

    output_image = draw_boxes(image, bounding_boxes)
    output_image_bgr = cv2.cvtColor(output_image, cv2.COLOR_RGB2BGR)

    if cv2.imwrite(str(output_path), output_image_bgr):
        print(f"✅ Successfully saved image with bounding boxes to: **{output_path}**")
        print(f"Detections: **{len(bounding_boxes)}** text sections.")
    else:
        print(f"❌ Failed to save image at {output_path}")


if __name__ == "__main__":
    main()
