import easyocr
import argparse
import os
import logging
import time
import cv2
import numpy as np
from PIL import Image
import csv
import re


def setup_logger(output_dir):
    log_path = (
        os.path.join(output_dir, "ocr_process.log") if output_dir else "ocr_process.log"
    )
    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    console.setFormatter(formatter)
    logging.getLogger("").addHandler(console)


def compress_image(input_path, compressed_path, max_dpi=72, scale_factor=0.6):
    image = Image.open(input_path)
    new_size = (int(image.width * scale_factor), int(image.height * scale_factor))
    resized_image = image.resize(new_size, Image.Resampling.LANCZOS)
    resized_image.save(compressed_path, dpi=(max_dpi, max_dpi))
    logging.info(f"Compressed image saved to {compressed_path} with dpi={max_dpi}")
    return compressed_path


def draw_bboxes(image_path, result, output_path):
    image = cv2.imread(image_path)
    if image is None:
        logging.error(f"Failed to load image {image_path} for bbox drawing")
        return

    for detection in result:
        bbox, text, conf = detection
        bbox = np.array(bbox).astype(int)
        cv2.polylines(image, [bbox], isClosed=True, color=(0, 255, 0), thickness=2)
        text_pos = (bbox[0][0], bbox[0][1] - 10 if bbox[0][1] > 20 else bbox[0][1] + 20)
        cv2.putText(
            image,
            text,
            text_pos,
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=0.5,
            color=(0, 0, 255),
            thickness=1,
            lineType=cv2.LINE_AA,
        )
    cv2.imwrite(output_path, image)
    logging.info(f"Saved bbox image with text to {output_path}")


def apply_otsu_threshold(image_path, otsu_path):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        logging.error(f"Failed to load image {image_path} for OTSU thresholding")
        return None
    _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imwrite(otsu_path, thresh)
    logging.info(f"Saved OTSU thresholded image to {otsu_path}")
    return otsu_path


def process_file(
    reader, input_path, output_path, bbox_dir=None, compress=True, otsu=False
):
    logging.info(f"Started processing {input_path}")
    start_time = time.time()

    image_for_ocr = input_path

    if compress:
        base_name = os.path.basename(input_path)
        temp_compressed_path = os.path.join(
            os.path.dirname(output_path), "compressed_" + base_name
        )
        compress_image(input_path, temp_compressed_path)
        image_for_ocr = temp_compressed_path

    if otsu:
        base_name = os.path.basename(image_for_ocr)
        temp_otsu_path = os.path.join(os.path.dirname(output_path), "otsu_" + base_name)
        otsu_path = apply_otsu_threshold(image_for_ocr, temp_otsu_path)
        if otsu_path:
            if compress and os.path.exists(temp_compressed_path):
                os.remove(
                    temp_compressed_path
                )  # remove compressed if otsu overrides it
            image_for_ocr = otsu_path

    result = reader.readtext(image_for_ocr, detail=1)
    with open(output_path, "w", encoding="utf-8") as f:
        for _, text, _ in result:
            f.write(text + "\n")

    if bbox_dir:
        os.makedirs(bbox_dir, exist_ok=True)
        base_name = os.path.basename(input_path)
        bbox_output_path = os.path.join(bbox_dir, base_name)
        draw_bboxes(image_for_ocr, result, bbox_output_path)

    elapsed = time.time() - start_time
    logging.info(f"Finished processing {input_path} in {elapsed:.2f} seconds")

    # Clean up temporary files
    if compress and os.path.exists(temp_compressed_path):
        os.remove(temp_compressed_path)
    if otsu and os.path.exists(temp_otsu_path):
        os.remove(temp_otsu_path)

    return elapsed


def write_index_csv(output_dir, notes=None):
    files = [f for f in os.listdir(output_dir) if f.lower().endswith(".txt")]
    index_path = os.path.join(output_dir, "index.csv")
    with open(index_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Filename", "No. Recognised Objects/items", "Notes"])
        for fname in files:
            txt_path = os.path.join(output_dir, fname)
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f.readlines() if line.strip()]
            num_items = len(lines)
            note = notes.get(fname, "") if notes else ""
            writer.writerow([fname, num_items, note])


def main():
    parser = argparse.ArgumentParser(
        description="EasyOCR text extraction with bbox image saving and image compression",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default="de",
        help="Language(s) for OCR as comma-separated codes (e.g. en,de,fr). Default is 'de'",
    )
    parser.add_argument(
        "-i", "--input_directory", type=str, help="Path to input images directory"
    )
    parser.add_argument(
        "-o", "--output_directory", type=str, help="Path to output text files directory"
    )
    parser.add_argument(
        "-s", "--single_file", type=str, help="Path to single image file for OCR"
    )
    parser.add_argument(
        "--bbox",
        type=str,
        help="Directory to save images with bounding boxes and recognized text",
    )
    parser.add_argument(
        "--no_compress",
        action="store_true",
        help="Disable image compression before OCR",
    )

    # Add new optional argument --index to trigger CSV index creation after processing
    parser.add_argument(
        "--index",
        action="store_true",
        help="Create index.csv with summary of OCR results",
    )

    # Add new optional argument --verbose to enable verbose logging
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )

    parser.add_argument(
        "--otsu",
        action="store_true",
        help="Apply OTSU thresholding preprocessing to images before OCR",
    )

    args = parser.parse_args()

    if args.single_file:
        if args.input_directory or args.output_directory:
            parser.error(
                "Cannot use --single_file with --input_directory or --output_directory"
            )
        bbox_dir = args.bbox if args.bbox else None
        output_dir = os.path.dirname(args.single_file) or "."
        setup_logger(output_dir)
        reader = easyocr.Reader(args.language.split(","))
        base_name = os.path.basename(args.single_file)
        output_path = os.path.join(output_dir, base_name + ".txt")
        process_file(
            reader,
            args.single_file,
            output_path,
            bbox_dir=bbox_dir,
            compress=not args.no_compress,
        )
        if args.index:
            write_index_csv(output_dir)
    else:
        if not (args.input_directory and args.output_directory):
            parser.error(
                "Both --input_directory and --output_directory are required if --single_file is not used"
            )
        os.makedirs(args.output_directory, exist_ok=True)
        setup_logger(args.output_directory)
        reader = easyocr.Reader(args.language.split(","))
        total_files = 0
        total_time = 0.0
        bbox_dir = args.bbox if args.bbox else None
        if bbox_dir:
            os.makedirs(bbox_dir, exist_ok=True)
        for filename in os.listdir(args.input_directory):
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                input_path = os.path.join(args.input_directory, filename)
                output_path = os.path.join(args.output_directory, filename + ".txt")
                elapsed = process_file(
                    reader,
                    input_path,
                    output_path,
                    bbox_dir=bbox_dir,
                    compress=not args.no_compress,
                )
                total_files += 1
                total_time += elapsed
        logging.info(f"Processed {total_files} files in {total_time:.2f} seconds total")
        if args.index:
            write_index_csv(args.output_directory)


if __name__ == "__main__":
    main()
