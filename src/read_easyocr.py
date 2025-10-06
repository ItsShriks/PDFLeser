import argparse
import csv
import logging
import os
import threading
import time
import psutil
import cv2
import numpy as np
from PIL import Image
import easyocr


# ===============================
# Logger Setup
# ===============================
def setup_logger(output_dir, verbose=False):
    """Configure logging for both console and file."""
    log_path = os.path.join(output_dir or ".", "ocr_process.log")

    logging.basicConfig(
        filename=log_path,
        filemode="w",
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
    )

    console = logging.StreamHandler()
    console.setLevel(logging.DEBUG if verbose else logging.INFO)
    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
    console.setFormatter(formatter)
    logging.getLogger("").addHandler(console)


# ===============================
# Network Monitoring
# ===============================
def monitor_network_activity(interval=0.001, stop_event=None):
    """Continuously monitor active network connections for this process."""
    while not stop_event.is_set():
        conns = psutil.net_connections(kind="inet")
        active = [c for c in conns if c.pid == os.getpid()]

        if active:
            for conn in active:
                laddr = f"{conn.laddr.ip}:{conn.laddr.port}" if conn.laddr else "?"
                raddr = f"{conn.raddr.ip}:{conn.raddr.port}" if conn.raddr else "?"
                logging.warning(f"🔴 Active network: {conn.status} | {laddr} → {raddr}")
        else:
            logging.debug("✅ No network activity detected")

        stop_event.wait(interval)


def log_network_activity():
    """Check for any network connections used by this process."""
    conns = psutil.net_connections(kind="inet")
    found = False
    for conn in conns:
        if conn.pid == os.getpid():
            logging.warning(f"Network activity detected: {conn}")
            found = True
    if not found:
        logging.info("✅ No network activity detected.")


# ===============================
# Image Processing
# ===============================
def compress_image(input_path, compressed_path, max_dpi=72, scale_factor=0.6):
    """Compress image to reduce size for faster OCR."""
    image = Image.open(input_path)
    new_size = (int(image.width * scale_factor), int(image.height * scale_factor))
    resized_image = image.resize(new_size, Image.Resampling.LANCZOS)
    resized_image.save(compressed_path, dpi=(max_dpi, max_dpi))

    logging.debug(f"Image compressed from {image.size} to {new_size}")
    logging.info(f"Compressed image saved to {compressed_path} (DPI={max_dpi})")
    return compressed_path


def apply_otsu_threshold(image_path, otsu_path):
    """Apply OTSU thresholding for better OCR contrast."""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if image is None:
        logging.error(f"Failed to load image for OTSU thresholding: {image_path}")
        return None

    _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cv2.imwrite(otsu_path, thresh)
    logging.info(f"OTSU thresholded image saved to {otsu_path}")
    return otsu_path


def draw_bboxes(image_path, result, output_path):
    """Draw bounding boxes and recognized text on image."""
    image = cv2.imread(image_path)
    if image is None:
        logging.error(f"Failed to load image for bbox drawing: {image_path}")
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

        logging.debug(f"Drew bbox for text='{text}' (conf={conf:.2f})")

    cv2.imwrite(output_path, image)
    logging.info(f"Saved image with bounding boxes to {output_path}")


# ===============================
# OCR Processing
# ===============================
def process_file(
    reader, input_path, output_path, bbox_dir=None, compress=True, otsu=False
):
    """Perform OCR on a single file with preprocessing and network monitoring."""
    logging.info(f"Processing {input_path}")
    start_time = time.time()

    image_for_ocr = input_path
    temp_compressed_path = temp_otsu_path = None

    # Compress image if enabled
    if compress:
        base_name = os.path.basename(input_path)
        temp_compressed_path = os.path.join(
            os.path.dirname(output_path), f"compressed_{base_name}"
        )
        image_for_ocr = compress_image(input_path, temp_compressed_path)

    # Apply OTSU threshold if enabled
    if otsu:
        base_name = os.path.basename(image_for_ocr)
        temp_otsu_path = os.path.join(os.path.dirname(output_path), f"otsu_{base_name}")
        image_for_ocr = (
            apply_otsu_threshold(image_for_ocr, temp_otsu_path) or image_for_ocr
        )

    # Start live network monitoring
    stop_event = threading.Event()
    monitor_thread = threading.Thread(
        target=monitor_network_activity, args=(0.001, stop_event)
    )
    monitor_thread.start()

    # Run OCR
    result = reader.readtext(image_for_ocr, detail=1)

    # Stop monitoring
    stop_event.set()
    monitor_thread.join()

    # Write OCR text output
    with open(output_path, "w", encoding="utf-8") as f:
        for _, text, _ in result:
            f.write(text + "\n")

    # Draw bounding boxes
    if bbox_dir:
        os.makedirs(bbox_dir, exist_ok=True)
        bbox_output_path = os.path.join(bbox_dir, os.path.basename(input_path))
        draw_bboxes(image_for_ocr, result, bbox_output_path)

    elapsed = time.time() - start_time
    logging.info(f"Finished {input_path} in {elapsed:.2f}s")

    # Cleanup
    for temp in [temp_compressed_path, temp_otsu_path]:
        if temp and os.path.exists(temp):
            os.remove(temp)

    return elapsed


# ===============================
# CSV Index Generation
# ===============================
def write_index_csv(output_dir, notes=None):
    """Generate a CSV summary of OCR text outputs."""
    files = [f for f in os.listdir(output_dir) if f.lower().endswith(".txt")]
    index_path = os.path.join(output_dir, "index.csv")

    with open(index_path, "w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["Filename", "Recognized Items", "Notes"])

        for fname in files:
            txt_path = os.path.join(output_dir, fname)
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = [line.strip() for line in f if line.strip()]
            note = notes.get(fname, "") if notes else ""
            writer.writerow([fname, len(lines), note])

    logging.info(f"Index CSV created at {index_path}")


# ===============================
# Main
# ===============================
def main():
    parser = argparse.ArgumentParser(
        description="EasyOCR text extraction with bounding boxes, compression, and network monitoring",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "-l",
        "--language",
        type=str,
        default="de",
        help="Language(s) for OCR as comma-separated codes (default: de)",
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
        "--bbox", type=str, help="Directory to save images with bounding boxes"
    )
    parser.add_argument(
        "--no_compress", action="store_true", help="Disable image compression"
    )
    parser.add_argument(
        "--index", action="store_true", help="Create index.csv after processing"
    )
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--otsu", action="store_true", help="Apply OTSU preprocessing")

    args = parser.parse_args()

    # --- Single file mode ---
    if args.single_file:
        if args.input_directory or args.output_directory:
            parser.error(
                "Cannot use --single_file with --input_directory/output_directory"
            )

        output_dir = os.path.dirname(args.single_file) or "."
        setup_logger(output_dir, verbose=args.verbose)

        reader = easyocr.Reader(args.language.split(","))
        log_network_activity()

        output_path = os.path.join(
            output_dir, os.path.basename(args.single_file) + ".txt"
        )
        process_file(
            reader,
            args.single_file,
            output_path,
            bbox_dir=args.bbox,
            compress=not args.no_compress,
            otsu=args.otsu,
        )

        if args.index:
            write_index_csv(output_dir)

    # --- Directory mode ---
    else:
        if not (args.input_directory and args.output_directory):
            parser.error(
                "Both --input_directory and --output_directory are required if not using --single_file"
            )

        os.makedirs(args.output_directory, exist_ok=True)
        setup_logger(args.output_directory, verbose=args.verbose)

        reader = easyocr.Reader(args.language.split(","))
        log_network_activity()

        total_files = 0
        total_time = 0.0
        if args.bbox:
            os.makedirs(args.bbox, exist_ok=True)

        for filename in os.listdir(args.input_directory):
            if filename.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                input_path = os.path.join(args.input_directory, filename)
                output_path = os.path.join(args.output_directory, filename + ".txt")
                elapsed = process_file(
                    reader,
                    input_path,
                    output_path,
                    bbox_dir=args.bbox,
                    compress=not args.no_compress,
                    otsu=args.otsu,
                )
                total_files += 1
                total_time += elapsed

        logging.info(f"Processed {total_files} files in {total_time:.2f}s total")

        if args.index:
            write_index_csv(args.output_directory)


if __name__ == "__main__":
    main()
