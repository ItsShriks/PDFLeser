import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchvision.ops as ops
import torchvision.transforms as T
import torchvision.transforms.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    BeitForSemanticSegmentation,
    DetrForSegmentation,
)

try:
    from detectron2_module import Detectron2Detector  # <-- NEW IMPORT

    D2_MODULE_AVAILABLE = True
except ImportError:
    print("Warning: Detectron2 module not found. Detectron2 functionality disabled.")
    D2_MODULE_AVAILABLE = False

try:
    import layoutparser as lp
    from ultralytics import YOLO

    LAYOUTPARSER_AVAILABLE = True
except ImportError:
    print("Warning: layoutparser not found. Detectron2 functionality disabled.")
    LAYOUTPARSER_AVAILABLE = False

# --- Robust Import Fix for Local Modules ---
# This ensures Python finds the 'preproc' directory relative to the script's location
sys.path.append(str(Path(__file__).resolve().parent))
# -------------------------------------------

# --- Import Preprocessing Modules ---
try:
    from preproc.preproc_detr import preprocess_detr
    from preproc.preproc_dit import load_dit_processor, preprocess_dit
    from preproc.preproc_layoutlmv3 import (
        load_layoutlmv3_processor,
        preprocess_layoutlmv3,
    )
    from preproc.preproc_tesseract import preprocess_tesseract
    from preproc.preproc_yolo import preprocess_yolo
except ImportError as e:
    print(f"Error: Could not import preprocessing modules from 'preproc'. Details: {e}")
    print(
        "Please ensure you have a 'preproc' directory with 'preproc_detr.py', 'preproc_yolo.py', and 'preproc_tesseract.py'."
    )
    sys.exit(1)
# ------------------------------------

# --- Tesseract Imports ---
try:
    import cv2
    import pytesseract

    TESSERACT_AVAILABLE = True
except ImportError:
    print("Warning: pytesseract or cv2 not found. Tesseract functionality disabled.")
    TESSERACT_AVAILABLE = False
# --------------------------


class LayoutDetector:
    """Handles loading and running inference for different ML document layout models."""

    def __init__(self, model_dir_path: Path):
        self.MODEL_DIR = model_dir_path
        self.MODEL_DIR.mkdir(exist_ok=True)

        self.models = {}

        # Initialize detection functions dictionary
        self.detection_functions = {
            "DETR": self._run_detr_inference,
            "Yolo11": self._run_yolo11_inference,
            "Yolo8": self._run_yolo8_inference,
            "LayoutLMv3": self._run_layoutlmv3_inference,
            "DiT": self._run_dit_inference,
        }
        self.layoutlmv3_proc = None
        self.dit_proc = None
        # --- Detectron2 Initialization ---
        self.d2_detector = None
        if D2_MODULE_AVAILABLE:
            self.detection_functions["Detectron2"] = self._run_detectron2_inference
            # ---------------------------------if LAYOUTPARSER_AVAILABLE:
            self.detection_functions["Detectron2"] = self._run_detectron2_inference
        # self.detr_img_proc = None  # Kept for DETR's post-processing
        self.layoutlmv3_proc = None
        if TESSERACT_AVAILABLE:
            self.detection_functions["TSR"] = self._run_tesseract_inference

    # -------------------- Model Loading (Unchanged for this request) --------------------

    def _load_detr_model(self):
        model_name = "cmarkea/detr-layout-detection"
        local_detr_path = self.MODEL_DIR / "detr-layout-detection"
        local_detr_path.mkdir(exist_ok=True)

        print("Loading DETR model...")

        # No need to load AutoImageProcessor if not using it for processing

        # Load the model weights
        DetrForSegmentation.from_pretrained(
            model_name, cache_dir=str(self.MODEL_DIR), local_files_only=False
        )

        # Now load with local_files_only=True after download is ensured
        self.models["DETR"] = DetrForSegmentation.from_pretrained(
            model_name,
            cache_dir=str(self.MODEL_DIR),
            local_files_only=True,
        )
        print("DETR model loaded.")

    def _load_layoutlmv3_model(self):
        """Loads the LayoutLMv3 base model and its processor."""
        model_id = "microsoft/layoutlmv3-base"
        print("Loading LayoutLMv3 model and processor...")

        # Load Processor once
        self.layoutlmv3_proc = load_layoutlmv3_processor()

        # Load Model (used for feature extraction)
        AutoModel.from_pretrained(
            model_id, cache_dir=str(self.MODEL_DIR), local_files_only=False
        )
        self.models["LayoutLMv3"] = AutoModel.from_pretrained(
            model_id,
            cache_dir=str(self.MODEL_DIR),
            local_files_only=True,
        )
        print("LayoutLMv3 model loaded.")

    def _load_yolo11_model(self):
        print("Loading YOLOv11 model...")
        selected_model_file = "yolo11n_doc_layout.pt"
        model_path = hf_hub_download(
            repo_id="Armaggheddon/yolo11-document-layout",
            filename=selected_model_file,
            repo_type="model",
            local_dir=self.MODEL_DIR,
        )
        self.models["Yolo11"] = YOLO(model_path)
        print("YOLOv11 model loaded.")

    def _load_yolo8_model(self):
        print("Loading YOLOv8 model...")
        yolo8_model_name = (
            "yolov8x-doclaynet-epoch64-imgsz640-initiallr1e-4-finallr1e-5.pt"
        )
        yolo8_path = self.MODEL_DIR / yolo8_model_name
        if not yolo8_path.exists():
            print(f"Error: YOLOv8 model not found at {yolo8_path}. Please download it.")
            return
        self.models["Yolo8"] = YOLO(str(yolo8_path))
        print("YOLOv8 model loaded.")

    def _load_tesseract_model(self):
        if not TESSERACT_AVAILABLE:
            raise RuntimeError(
                "Tesseract is not installed or OpenCV/pytesseract missing."
            )
        self.models["TSR"] = True  # Dummy placeholder

    def _load_dit_model(self):
        """Loads the DiT model fine-tuned for layout detection using the segmentation head."""
        # The checkpoint cmarkea/dit-base-layout-detection is meant to be loaded
        # with the task-specific head (BeitForSemanticSegmentation).
        model_id = "cmarkea/dit-base-layout-detection"
        print(f"Loading Fine-Tuned DiT model ({model_id}) for detection...")

        # 1. Load Processor
        from transformers import (
            AutoImageProcessor,  # Ensure AutoImageProcessor is imported at the top
        )

        self.dit_proc = AutoImageProcessor.from_pretrained(model_id)

        # 2. Load Model using the specific task class
        from transformers import (
            BeitForSemanticSegmentation,  # Ensure this is imported at the top
        )

        # We load it, explicitly ensuring we use the segmentation model wrapper.
        # The map_location='cpu' argument is often necessary when dealing with
        # models loaded on one device and run on another, or if there are CUDA issues.

        # First, ensure download:
        BeitForSemanticSegmentation.from_pretrained(
            model_id, cache_dir=str(self.MODEL_DIR), local_files_only=False
        )

        # Then, load into the models dictionary
        self.models["DiT"] = BeitForSemanticSegmentation.from_pretrained(
            model_id,
            cache_dir=str(self.MODEL_DIR),
            local_files_only=True,
            # Try explicitly loading to CPU if environment is mixed, may resolve loading errors
            # map_location='cpu'
        )

        # Sanity check the output type:
        if not isinstance(self.models["DiT"], BeitForSemanticSegmentation):
            raise TypeError("DiT Model failed to load as BeitForSemanticSegmentation.")

        print("Fine-Tuned DiT model loaded.")

    def _load_detectron2_model(self):
        """Initializes the external Detectron2 module and stores the instance."""
        if not D2_MODULE_AVAILABLE:
            raise RuntimeError("Detectron2 module is not available.")

        print("Initializing external Detectron2 Detector...")

        # Instantiate the detector module
        self.d2_detector = Detectron2Detector()

        # Add a placeholder to the models dict
        if self.d2_detector.model is not None:
            self.models["Detectron2"] = True
            print("Detectron2 module initialized.")
        else:
            raise RuntimeError("Detectron2 model failed to load internally.")

    def load_model(self, model_name):
        if model_name not in self.models:
            if model_name == "DETR":
                self._load_detr_model()
            elif model_name == "Yolo11":
                self._load_yolo11_model()
            elif model_name == "Yolo8":
                self._load_yolo8_model()
            elif model_name == "TSR":
                self._load_tesseract_model()
            elif model_name == "LayoutLMv3":
                self._load_layoutlmv3_model()
            elif model_name == "DiT":
                self._load_dit_model()
            elif model_name == "Detectron2":  # <--- NEW
                self._load_detectron2_model()
            else:
                raise ValueError(f"Unknown model: {model_name}")
        return self.models.get(model_name)

    # -------------------- Inference (MODIFIED to use preproc methods) --------------------
    def _run_layoutlmv3_inference(self, img_path: str) -> Image.Image:
        """
        Runs LayoutLMv3 feature extraction. Since the base model does not output
        bounding boxes, this function draws a dummy box to represent detection
        or highlights the fact that the model is for feature extraction.
        """
        # 1. Preprocessing (passes the loaded processor to the preproc function)
        img, encoding = preprocess_layoutlmv3(img_path, self.layoutlmv3_proc)
        img_out = img.copy()

        model = self.models["LayoutLMv3"]

        # 2. Inference (Feature Extraction)
        with torch.inference_mode():
            # Pass the prepared encoding dictionary directly to the model
            outputs = model(**encoding)

        # ... (rest of the drawing logic remains the same) ...

        draw = ImageDraw.Draw(img_out)
        w, h = img_out.size

        # Draw a large rectangle to symbolize a detected document boundary
        draw.rectangle([(50, 50), (w - 50, h - 50)], outline="purple", width=5)

        # Note the hidden state shape (B, SeqLen, HiddenSize)
        hidden_state_shape = outputs.last_hidden_state.shape
        status_text = f"LayoutLMv3 Feature Extracted\n(Hidden State: {hidden_state_shape[1]} tokens, size {hidden_state_shape[2]})"

        print(f"LayoutLMv3 Inference Success: {status_text}")

        return img_out

    def _run_detr_inference(self, img_path: str) -> Image.Image:
        # 1. Preprocessing (modified call: does not require img_proc argument)
        img, input_ids = preprocess_detr(img_path)
        img_out = img.copy()

        model = self.models["DETR"]

        # 2. Inference
        with torch.inference_mode():
            output = model(pixel_values=input_ids)

        # 3. Manual Post-processing and Drawing
        target_width, target_height = img_out.size

        # Extract prediction data
        probas = output.logits.softmax(-1)[0, :, :-1]
        keep = probas.max(-1).values > 0.5  # Confidence threshold

        # Convert normalized [0, 1] boxes to pixel coordinates
        boxes = output.pred_boxes[0, keep].cpu() * torch.tensor(
            [target_width, target_height, target_width, target_height],
            dtype=torch.float32,
        )

        # Convert center-format boxes (cxcywh) to corner-format (xyxy)
        # --- FIX: Use ops.box_convert ---
        boxes_xyxy = ops.box_convert(boxes, "cxcywh", "xyxy").int()

        # Drawing
        draw = ImageDraw.Draw(img_out)
        colors = ["red", "blue", "green", "yellow", "purple", "orange"]

        for i, box in enumerate(boxes_xyxy):
            x_min, y_min, x_max, y_max = box.tolist()
            color = colors[i % len(colors)]
            draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=color, width=2)

        return img_out

    def _run_yolo_inference(self, model_name: str, img_path: str) -> Image.Image:
        model = self.models[model_name]

        # 1. Preprocessing (mostly handled by YOLO, but we use the custom
        # function to represent the model-specific step if needed later)
        # Note: YOLO models typically take the image path directly, so this step
        # is mostly a placeholder/identity transformation for now.
        processed_input = preprocess_yolo(img_path)

        # 2. Inference & 3. Post-processing/Drawing (handled by YOLO's predict/plot)
        results = model.predict(
            source=img_path,
            conf=0.25,
            iou=0.7,
            # imgsz=TARGET_SIZE,
            save=False,
            verbose=False,
        )
        if results and hasattr(results[0], "plot"):
            img_np_bgr = results[0].plot()
            img_out = Image.fromarray(img_np_bgr[..., ::-1])
            return img_out

        # Fallback: if no results or plot function is missing, return original image
        return Image.open(img_path).convert("RGB")

    def _run_yolo11_inference(self, img_path: str) -> Image.Image:
        return self._run_yolo_inference("Yolo11", img_path)

    def _run_yolo8_inference(self, img_path: str) -> Image.Image:
        return self._run_yolo_inference("Yolo8", img_path)

    def _run_tesseract_inference(self, img_path: str) -> Image.Image:
        if not TESSERACT_AVAILABLE:
            raise RuntimeError("Tesseract functionality is not available.")

        # 1. Preprocessing (moved to external function)
        # Returns: img_rgb_np (NumPy array) and img_out (PIL Image to draw on)
        img_rgb_np, img_out = preprocess_tesseract(img_path)
        draw_draw = ImageDraw.Draw(img_out)

        # 2. Inference (Tesseract's core process)
        tsv_config = r"--psm 1 -c tessedit_create_tsv=1"
        data = pytesseract.image_to_data(
            img_rgb_np, output_type=pytesseract.Output.DICT, config=tsv_config
        )

        # 3. Post-processing/Drawing
        n_boxes = len(data["level"])
        for i in range(n_boxes):
            if data["level"][i] == 2:  # block level
                x, y, w, h = (
                    data["left"][i],
                    data["top"][i],
                    data["width"][i],
                    data["height"][i],
                )
                draw_draw.rectangle([(x, y), (x + w, y + h)], outline="green", width=2)

        return img_out

    def _run_dit_inference(self, img_path: str) -> Image.Image:
        """
        Runs DiT segmentation and converts the output masks to bounding boxes
        for tables, text, etc., filtering results to show the detected layout.
        """
        if not self.dit_proc:
            raise RuntimeError("DiT processor not loaded. Cannot run inference.")

        # 1. Preprocessing (resized image and tensor)
        img_orig, encoding = preprocess_dit(img_path, self.dit_proc)
        img_out = img_orig.copy()

        model = self.models["DiT"]

        # 2. Inference (Semantic Segmentation)
        with torch.inference_mode():
            outputs = model(**encoding)

        # 3. Post-processing: Convert Logits to Masks (Pixel Classification)

        # --- FIX: Access the logits attribute safely ---
        # The output is expected to be BeitForSemanticSegmentationOutput which contains 'logits'.
        # If the error persists, it means the model failed to load the segmentation head,
        # or the output class is incorrect (e.g., defaulted to AutoModel output).
        try:
            logits = outputs.logits.cpu()
        except AttributeError:
            # Fallback/Debug: Logits are missing. Ensure the model type is correct.
            print(
                f"ERROR: Model output type {type(outputs)} does not have logits. Check BeitForSemanticSegmentation loading."
            )

            # Draw a fallback message on the image instead of the placeholder:
            draw = ImageDraw.Draw(img_out)
            w, h = img_out.size
            draw.text((w / 4, h / 2), "LOGITS ERROR: Check Model Loading.", fill="red")
            return img_out
        # -----------------------------------------------

        # Resize logits to original image size
        # F is from torchvision.transforms.functional
        logits = F.interpolate(
            logits, size=img_orig.size[::-1], mode="bilinear", align_corners=False
        )

        # Get the predicted class index for each pixel (H, W)
        seg_map = logits.argmax(dim=1).squeeze().numpy().astype(np.uint8)

        draw = ImageDraw.Draw(img_out)

        # --- DiT Class Mappings for cmarkea/dit-base-layout-detection (DocLayNet/PubLayNet structure) ---
        CLASS_MAP = {
            0: {"name": "Text", "color": "blue"},
            1: {"name": "Title", "color": "yellow"},
            2: {"name": "List-item", "color": "green"},
            3: {"name": "Table", "color": "red"},
            4: {"name": "Picture", "color": "cyan"},
            # Add other classes as needed:
            5: {"name": "Section-header", "color": "magenta"},
            6: {"name": "Caption", "color": "orange"},
            # Ensure your class map aligns with the specific checkpoint used!
        }

        detected_count = 0

        # 4. Extract Bounding Boxes from Masks (Using OpenCV)
        import cv2  # Required for this step

        for class_id, class_info in CLASS_MAP.items():
            # Create a binary mask for the current class
            mask = (seg_map == class_id).astype(np.uint8) * 255

            # Find contours (outlines) in the binary mask
            contours, _ = cv2.findContours(
                mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )

            # Convert contours to bounding boxes
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)

                # Simple filtering to ignore tiny artifacts
                if w > 10 and h > 10:
                    # Draw the bounding box on the PIL image
                    draw.rectangle(
                        [(x, y), (x + w, y + h)], outline=class_info["color"], width=3
                    )
                    detected_count += 1

        # 5. Status Update
        status_text = f"DiT Detection complete. Found {detected_count} components (Table, Text, etc.)."
        print(f"DiT Inference Success: {status_text}")

        return img_out

    def _run_detectron2_inference(self, img_path: str) -> Image.Image:
        """Calls the external Detectron2 module to perform detection and drawing."""
        if self.d2_detector is None or self.d2_detector.model is None:
            raise RuntimeError("Detectron2 module is not loaded/ready.")

        # Call the core detection method from the separate script
        result_img = self.d2_detector.detect_and_draw(img_path)

        return result_img

    # -------------------- Detection Dispatcher (Unchanged) --------------------

    def detect_layout(self, model_name: str, image_path: str) -> Image.Image:
        if model_name not in self.detection_functions:
            raise ValueError(f"Unsupported model: {model_name}")

        if model_name not in self.models:
            self.load_model(model_name)

        return self.detection_functions[model_name](image_path)


if __name__ == "__main__":
    print("LayoutDetector with TSR module ready.")
