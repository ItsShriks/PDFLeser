import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageDraw
from transformers import AutoImageProcessor, DetrForSegmentation
from ultralytics import YOLO


class LayoutDetector:
    """Handles loading and running inference for different ML document layout models."""

    def __init__(self, model_dir_path: Path):
        # Accept the project-relative path passed from the GUI
        self.MODEL_DIR = model_dir_path
        self.MODEL_DIR.mkdir(exist_ok=True)

        self.models = {}
        self.detection_functions = {
            "DETR": self._run_detr_inference,
            "Yolo11": self._run_yolo11_inference,
            "Yolo8": self._run_yolo8_inference,
        }
        self.detr_img_proc = None

    def _load_detr_model(self):
        """
        Loads the DETR model and processor, caching weights locally in self.MODEL_DIR.
        """
        model_name = "cmarkea/detr-layout-detection"
        local_detr_path = self.MODEL_DIR / "detr-layout-detection"
        local_detr_path.mkdir(exist_ok=True)

        print("Loading DETR model...")

        # 1. Download/cache all necessary files (config, preprocessor, model weights)
        # We rely on hf_hub_download to handle downloading all files related to the model ID
        # to the local directory (self.MODEL_DIR / model_name)

        # Download config and processor files
        AutoImageProcessor.from_pretrained(
            model_name, cache_dir=str(self.MODEL_DIR), local_files_only=False
        )

        # Download model weights
        DetrForSegmentation.from_pretrained(
            model_name, cache_dir=str(self.MODEL_DIR), local_files_only=False
        )

        # 2. Load the model and processor using the cached local path
        # Note: The 'from_pretrained' methods automatically find the cached files
        # if the cache_dir is specified or by checking the standard Hugging Face cache.
        # To be explicit and rely on local storage:

        self.detr_img_proc = AutoImageProcessor.from_pretrained(
            model_name,
            cache_dir=str(self.MODEL_DIR),
            local_files_only=True,  # Force loading from the local cache
        )
        self.models["DETR"] = DetrForSegmentation.from_pretrained(
            model_name,
            cache_dir=str(self.MODEL_DIR),
            local_files_only=True,  # Force loading from the local cache
        )
        print("DETR model loaded.")

    def _load_yolo11_model(self):
        """Downloads and loads the YOLOv11 nano model."""
        print("Loading YOLOv11 model...")
        selected_model_file = "yolo11n_doc_layout.pt"
        model_path = hf_hub_download(
            repo_id="Armaggheddon/yolo11-document-layout",
            filename=selected_model_file,
            repo_type="model",
            local_dir=self.MODEL_DIR,  # Uses self.MODEL_DIR correctly
        )
        self.models["Yolo11"] = YOLO(model_path)
        print("YOLOv11 model loaded.")

    def _load_yolo8_model(self):
        """Loads the YOLOv8-DocLayNet model."""
        print("Loading YOLOv8 model...")
        yolo8_model_name = (
            "yolov8x-doclaynet-epoch64-imgsz640-initiallr1e-4-finallr1e-5.pt"
        )
        yolo8_path = self.MODEL_DIR / yolo8_model_name  # Uses self.MODEL_DIR correctly

        if not yolo8_path.exists():
            print(f"Error: YOLOv8 model not found at {yolo8_path}. Please download it.")
            return

        self.models["Yolo8"] = YOLO(str(yolo8_path))
        print("YOLOv8 model loaded.")

    def load_model(self, model_name):
        """Public method to load a specific model on demand."""
        if model_name not in self.models:
            if model_name == "DETR":
                self._load_detr_model()
            elif model_name == "Yolo11":
                self._load_yolo11_model()
            elif model_name == "Yolo8":
                self._load_yolo8_model()
            else:
                raise ValueError(f"Unknown model: {model_name}")
        return self.models.get(model_name)

    # ... (rest of the inference methods remain the same) ...
    def _run_detr_inference(self, img_path: str) -> Image.Image:
        """Runs DETR inference and returns the annotated PIL Image."""
        img = Image.open(img_path).convert("RGB")
        model = self.models["DETR"]
        img_proc = self.detr_img_proc

        with torch.inference_mode():
            input_ids = img_proc(img, return_tensors="pt")
            output = model(**input_ids)

        threshold = 0.5

        bbox_pred = img_proc.post_process_object_detection(
            output, threshold=threshold, target_sizes=[img.size[::-1]]
        )

        draw = ImageDraw.Draw(img)
        colors = ["red", "blue", "green", "yellow", "purple", "orange"]

        for i, (box, label) in enumerate(
            zip(bbox_pred[0]["boxes"], bbox_pred[0]["labels"])
        ):
            x_min, y_min, x_max, y_max = [int(v.item()) for v in box]
            color = colors[i % len(colors)]
            draw.rectangle([(x_min, y_min), (x_max, y_max)], outline=color, width=2)

        return img

    def _run_yolo_inference(self, model_name: str, img_path: str) -> Image.Image:
        """Helper for YOLOv11 and YOLOv8 inference, returning a PIL Image."""
        model = self.models[model_name]

        results = model.predict(
            source=img_path, conf=0.25, iou=0.7, save=False, verbose=False
        )

        if results and hasattr(results[0], "plot"):
            # results[0].plot() returns a NumPy array (BGR format).
            img_np_bgr = results[0].plot()

            # Convert BGR NumPy array to PIL Image (RGB)
            img = Image.fromarray(img_np_bgr[..., ::-1])
            return img

        return Image.open(img_path).convert("RGB")

    def _run_yolo11_inference(self, img_path: str) -> Image.Image:
        return self._run_yolo_inference("Yolo11", img_path)

    def _run_yolo8_inference(self, img_path: str) -> Image.Image:
        return self._run_yolo_inference("Yolo8", img_path)

    def detect_layout(self, model_name: str, image_path: str) -> Image.Image:
        """Runs the layout detection for the specified model and image."""
        if model_name not in self.detection_functions:
            raise ValueError(f"Unsupported model: {model_name}")

        if model_name not in self.models:
            self.load_model(model_name)

        result_img = self.detection_functions[model_name](image_path)
        return result_img


if __name__ == "__main__":
    print("LayoutDetector module ready.")
