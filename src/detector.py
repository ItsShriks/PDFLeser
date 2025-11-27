# detector.py
import os
import warnings
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, DetrForSegmentation
from ultralytics import YOLO

warnings.filterwarnings("ignore", category=UserWarning, module="torch")

# --------------------------

CLASS_COLOR_MAP = {
    "Text": "blue",
    "Title": "red",
    "List": "green",
    "Table": "orange",
    "Figure": "magenta",
    "Header": "brown",
    "Footer": "brown",
    "Equation": "purple",
    "Caption": "cyan",
    "Section-header": "red",
    "Page-header": "brown",
    "Page-footer": "brown",
}

DEFAULT_COLOR = "black"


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
        }

        self.detr_img_proc = None

        # --- Detectron2 Integration ---
        try:
            from detectron2_module import Detectron2Detector

            self.detectron2_available = True
            self.detection_functions["Detectron2"] = self._run_detectron2_inference
        except ImportError:
            print(
                "Warning: Detectron2 dependencies not found. Detectron2 functionality disabled."
            )
            self.detectron2_available = False

    # -------------------- Model Loading --------------------

    # def _load_detr_model(self):
    #     model_name = "cmarkea/detr-layout-detection"
    #     local_detr_path = self.MODEL_DIR / "detr-layout-detection"
    #     local_detr_path.mkdir(exist_ok=True)

    #     print("Loading DETR model...")

    #     AutoImageProcessor.from_pretrained(
    #         model_name, cache_dir=str(self.MODEL_DIR), local_files_only=False
    #     )

    #     DetrForSegmentation.from_pretrained(
    #         model_name, cache_dir=str(self.MODEL_DIR), local_files_only=False
    #     )

    #     self.detr_img_proc = AutoImageProcessor.from_pretrained(
    #         model_name,
    #         cache_dir=str(self.MODEL_DIR),
    #         local_files_only=True,
    #     )
    #     self.models["DETR"] = DetrForSegmentation.from_pretrained(
    #         model_name,
    #         cache_dir=str(self.MODEL_DIR),
    #         local_files_only=True,
    #     )
    #     print("DETR model loaded.")
    def _load_detr_model(self):
        # 1. Define the local model path where the files reside
        # Assuming 'detr' is the subdirectory name within self.MODEL_DIR (e.g., Models/detr)
        local_detr_path = self.MODEL_DIR / "detr"

        if not local_detr_path.exists():
            # This check is just a safeguard; based on your prompt, it exists.
            print(f"Error: DETR local directory not found at {local_detr_path}")
            return

        print("Loading DETR model from: ", local_detr_path)

        # 2. Load the Image Processor (preprocessor_config.json)
        # We pass the local path and enforce local loading.
        self.detr_img_proc = AutoImageProcessor.from_pretrained(
            str(local_detr_path),
            local_files_only=True,
            use_fast=False,
        )

        # 3. Load the Model (config.json and model.safetensors)
        # We pass the local path and enforce local loading.
        self.models["DETR"] = DetrForSegmentation.from_pretrained(
            str(local_detr_path),
            local_files_only=True,
        )

        print("DETR model loaded. ")

    def _load_yolo11_model(self):
        yolo11_model_name = "yolo11n_doc_layout.pt"
        yolo11_path = self.MODEL_DIR / yolo11_model_name
        print("Loading YOLOv11 model from:", yolo11_path)

        if not yolo11_path.exists():
            print(
                f"Error: YOLOv11 model not found at {yolo11_path}. Please download it."
            )
            return
        self.models["Yolo11"] = YOLO(str(yolo11_path))
        print("YOLOv11 model loaded.")

    def _load_yolo8_model(self):
        yolo8_model_name = (
            "yolov8x-doclaynet-epoch64-imgsz640-initiallr1e-4-finallr1e-5.pt"
        )
        yolo8_path = self.MODEL_DIR / yolo8_model_name
        print("Loading YOLOv8 model from:", yolo8_path)

        if not yolo8_path.exists():
            print(f"Error: YOLOv8 model not found at {yolo8_path}. Please download it.")
            return
        self.models["Yolo8"] = YOLO(str(yolo8_path))
        print("YOLOv8 model loaded.")

    def _load_detectron2_model(self):
        self.models["Detectron2"] = True
        print("Ensemble detection ready.")

    # -------------------- Public Model Loader --------------------

    def load_model(self, model_name):
        if model_name not in self.models:
            if model_name == "DETR":
                self._load_detr_model()
            elif model_name == "Yolo11":
                self._load_yolo11_model()
            elif model_name == "Yolo8":
                self._load_yolo8_model()
            elif model_name == "Detectron2":
                self._load_detectron2_model()
            else:
                raise ValueError(f"Unknown model: {model_name}")
        return self.models.get(model_name)

    # -------------------- Inference --------------------

    def _run_detr_inference(self, img_path: str) -> tuple[Image.Image, dict, list]:
        img = Image.open(img_path).convert("RGB")
        model = self.models["DETR"]
        img_proc = self.detr_img_proc

        # Run inference
        with torch.inference_mode():
            input_ids = img_proc(img, return_tensors="pt")
            output = model(**input_ids)

        threshold = 0.5
        bbox_pred = img_proc.post_process_object_detection(
            output, threshold=threshold, target_sizes=[img.size[::-1]]
        )

        draw = ImageDraw.Draw(img)

        # Get class names (assuming model.config.id2label exists)
        id2label = model.config.id2label
        detected_counts = {}
        detections = []

        for i, (box, label) in enumerate(
            zip(bbox_pred[0]["boxes"], bbox_pred[0]["labels"])
        ):
            x_min, y_min, x_max, y_max = [int(v.item()) for v in box]
            label_text = id2label[label.item()]

            # Update counts
            detected_counts[label_text] = detected_counts.get(label_text, 0) + 1

            # Store detection
            detections.append(
                {"label": label_text, "box": [x_min, y_min, x_max, y_max]}
            )

            color = CLASS_COLOR_MAP.get(label_text, DEFAULT_COLOR)

            # Draw bounding box ONLY (no text)
            draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=color, width=3)

        # Build stats dict
        stats = {}
        for cls, count in detected_counts.items():
            stats[cls] = {
                "color": CLASS_COLOR_MAP.get(cls, DEFAULT_COLOR),
                "count": count,
            }

        return img, stats, detections

    def _run_yolo_inference(
        self, model_name: str, img_path: str
    ) -> tuple[Image.Image, dict, list]:
        model = self.models[model_name]

        results = model.predict(
            source=img_path, conf=0.25, iou=0.7, save=False, verbose=False
        )

        img = Image.open(img_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        detected_counts = {}
        detections = []

        if results:
            result = results[0]
            # Iterate over boxes
            for box in result.boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # Get class
                cls_id = int(box.cls[0].item())
                label_text = result.names[cls_id]

                # Update counts
                detected_counts[label_text] = detected_counts.get(label_text, 0) + 1

                # Store detection
                detections.append({"label": label_text, "box": [x1, y1, x2, y2]})

                color = CLASS_COLOR_MAP.get(label_text, DEFAULT_COLOR)

                # Draw bounding box ONLY
                draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=3)

        # Build stats dict
        stats = {}
        for cls, count in detected_counts.items():
            stats[cls] = {
                "color": CLASS_COLOR_MAP.get(cls, DEFAULT_COLOR),
                "count": count,
            }
        return img, stats, detections

    def _run_yolo11_inference(self, img_path: str) -> tuple[Image.Image, dict, list]:
        return self._run_yolo_inference("Yolo11", img_path)

    def _run_yolo8_inference(self, img_path: str) -> tuple[Image.Image, dict, list]:
        return self._run_yolo_inference("Yolo8", img_path)

    def _run_detectron2_inference(
        self, img_path: str
    ) -> tuple[Image.Image, dict, list]:
        try:
            import cv2

            from ensemble_detection import comprehensive_layout_detection
        except ImportError:
            raise RuntimeError("Ensemble detection dependencies missing.")

        # Load image
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            raise FileNotFoundError(f"Image not found: {img_path}")

        # Run ensemble detection
        final_layout = comprehensive_layout_detection(
            img_bgr,
            score_thresh=0.35,
            nms_thresh=0.15,
            iou_threshold=0.4,
            min_gap_size=60,
            psm=6,
        )

        # Draw results
        out = img_bgr.copy()
        detected_counts = {}
        detections = []

        for el in final_layout:
            x1, y1, x2, y2 = map(
                int, [el.block.x_1, el.block.y_1, el.block.x_2, el.block.y_2]
            )
            label_text = getattr(el, "type", "Unknown")

            # Update counts
            detected_counts[label_text] = detected_counts.get(label_text, 0) + 1

            # Store detection
            detections.append({"label": label_text, "box": [x1, y1, x2, y2]})

            # Map color name to BGR tuple for OpenCV
            color_name = CLASS_COLOR_MAP.get(label_text, DEFAULT_COLOR)
            # Simple mapping for common colors to BGR
            # You might want a better helper for this, but for now:
            bgr_map = {
                "blue": (255, 0, 0),
                "red": (0, 0, 255),
                "green": (0, 255, 0),
                "orange": (0, 165, 255),
                "magenta": (255, 0, 255),
                "brown": (42, 42, 165),
                "purple": (128, 0, 128),
                "cyan": (255, 255, 0),
                "black": (0, 0, 0),
            }
            bgr_color = bgr_map.get(color_name, (0, 255, 0))  # Default green if unknown

            cv2.rectangle(out, (x1, y1), (x2, y2), bgr_color, 3)
            # No text

        # Convert back to PIL for GUI
        img_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)

        # Build stats dict
        stats = {}
        for cls, count in detected_counts.items():
            stats[cls] = {
                "color": CLASS_COLOR_MAP.get(cls, DEFAULT_COLOR),
                "count": count,
            }
        return Image.fromarray(img_rgb), stats, detections

    # -------------------- Detection Dispatcher --------------------

    def detect_layout(
        self, model_name: str, image_path: str
    ) -> tuple[Image.Image, dict, list]:
        if model_name not in self.detection_functions:
            raise ValueError(f"Unsupported model: {model_name}")

        if model_name not in self.models:
            self.load_model(model_name)

        # Run inference
        # All inference methods now return (Image, StatsDict, DetectionsList)
        return self.detection_functions[model_name](image_path)


if __name__ == "__main__":
    print("LayoutDetector with TSR module ready.")
