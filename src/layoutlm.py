import argparse
import os
import warnings

import torch
from layoutparser.visualization import draw_box
from PIL import Image
from transformers import (
    AutoModelForTokenClassification,
    AutoProcessor,  # Keep AutoProcessor for the combination step
    LayoutLMv3FeatureExtractor,
    LayoutLMv3Tokenizer,
)

# Suppress warnings from Hugging Face for cleaner output
warnings.filterwarnings("ignore")

# --- Configuration ---
# Use the CORRECT model ID for PubLayNet fine-tuning
MODEL_NAME = "HYPJUDY/layoutlmv3-base-finetuned-publaynet"

# Layout elements detectable by the PubLayNet model
ID2LABEL = {
    0: "TextSection",
    1: "Title",
    2: "List",
    3: "Table",
    4: "Figure/Image",
}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}


# --------------------------------------------------------------------------
# 1. ARGPARSE FUNCTION
# --------------------------------------------------------------------------
def parse_args():
    """Parses command-line arguments."""
    parser = argparse.ArgumentParser(
        description="LayoutLMv3 Document Layout Detection Script."
    )
    parser.add_argument(
        "-i",
        "--image_path",
        type=str,
        required=True,
        help="Path to the input document image (e.g., /path/to/document.jpg)",
    )
    parser.add_argument(
        "-o",
        "--output",
        action="store_true",
        help="If set, save the output image as 'detected_layout_output.jpg'.",
    )
    return parser.parse_args()


# --------------------------------------------------------------------------
# 2. MAIN DETECTION FUNCTION
# --------------------------------------------------------------------------
def detect_document_layout(image_path: str, save_output: bool):
    """
    Performs document layout detection using LayoutLMv3, visualizes the output,
    and conditionally saves it.
    """
    if not os.path.exists(image_path):
        print(
            f"Error: Image not found at **{image_path}**. Please check the path and try again."
        )
        return

    # A. Load the Model and Processor
    print(f"Loading model from Hugging Face: **{MODEL_NAME}**...")

    try:
        # FIX: Load Feature Extractor and Tokenizer separately to avoid missing preprocessor_config.json
        feature_extractor = LayoutLMv3FeatureExtractor.from_pretrained(MODEL_NAME)
        tokenizer = LayoutLMv3Tokenizer.from_pretrained(MODEL_NAME)

        # Combine them into the processor
        processor = AutoProcessor(
            feature_extractor=feature_extractor, tokenizer=tokenizer, apply_ocr=True
        )

        # Load the model weights
        model = AutoModelForTokenClassification.from_pretrained(
            MODEL_NAME, dtype="auto"
        )
        model.eval()
    except Exception as e:
        print("\n--- MODEL LOADING ERROR ---")
        print("Failed to load model from Hugging Face.")
        print(
            "Check your internet connection and ensure the required libraries are installed."
        )
        print(f"Original error: {e}")
        return

    # B. Setup Device (MPS for macOS acceleration)
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print(f"Using Apple Silicon GPU acceleration: **{device}**")
    else:
        device = torch.device("cpu")
        print(f"Using **CPU**: {device}")
    model.to(device)

    # C. Load Image and Prepare Inputs
    try:
        image = Image.open(image_path).convert("RGB")
    except Exception as e:
        print(f"Error opening image: {e}")
        return

    print("Processing image and running OCR...")
    encoding = processor(image, return_tensors="pt")

    # Move input tensors to the selected device
    for k, v in encoding.items():
        if isinstance(v, torch.Tensor):
            encoding[k] = v.to(device)

    # D. Model Inference
    print("Running LayoutLMv3 inference...")
    with torch.no_grad():
        outputs = model(**encoding)

    # E. Process Outputs
    predictions = outputs.logits.argmax(-1).squeeze().tolist()
    predicted_labels = [ID2LABEL[p] for p in predictions]

    words = encoding.words[0]
    boxes = encoding.bboxes[0]

    final_predictions = []
    final_boxes = []

    # Filter for real word tokens
    for word, box, pred in zip(words, boxes, predicted_labels):
        if word is not None and not word.startswith("##"):
            final_predictions.append(pred)
            final_boxes.append(box)

    # F. Visualize and Display Results
    print(f"Found **{len(final_boxes)}** elements. Generating visualization...")

    viz_img = image.copy()

    for box, label in zip(final_boxes, final_predictions):
        # Convert 0-1000 normalized box to actual pixel coordinates
        box_tuple = (
            box[0] * image.width // 1000,
            box[1] * image.height // 1000,
            box[2] * image.width // 1000,
            box[3] * image.height // 1000,
        )
        # Draw the bounding box and label
        viz_img = draw_box(
            viz_img,
            box_tuple,
            text=label,
            color="blue",
            box_width=3,
            text_color="red",
            text_size=12,
        )

    print("Displaying output image...")
    viz_img.show()

    # G. Conditionally Save Output
    if save_output:
        output_path = "detected_layout_output.jpg"
        viz_img.save(output_path)
        print(f"Output image saved to: **{output_path}**")

    print(f"--- COMPLETE ---")


# --------------------------------------------------------------------------
# 3. MAIN EXECUTION BLOCK
# --------------------------------------------------------------------------
if __name__ == "__main__":
    args = parse_args()
    detect_document_layout(image_path=args.image_path, save_output=args.output)
