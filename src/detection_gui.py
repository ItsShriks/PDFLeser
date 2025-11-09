import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO

# --- Robust Import Fix for Local Modules ---
sys.path.append(str(Path(__file__).resolve().parent))
# -------------------------------------------

try:
    from layout_detector import LayoutDetector
except ImportError as e:
    print(f"Error: Could not import 'LayoutDetector'. Details: {e}")
    sys.exit(1)


# --- Configuration ---
SUPPORTED_IMAGE_EXTENSIONS = [".png", ".jpeg", ".jpg"]


class LayoutDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Document Layout Viewer")
        self.setGeometry(100, 100, 1600, 950)

        self.detector = LayoutDetector()
        self.image_files = []
        self.current_image_index = -1
        self.current_directory = None
        self.current_model_type = None

        self._create_widgets()
        self._create_layouts()
        self._connect_signals()

        self._check_run_prerequisites()

    def _create_widgets(self):
        """Initializes all necessary GUI components."""

        # --- Input Controls ---
        self.model_path_label = QLabel("Model File (.pt or Name):")
        self.model_path_edit = QLineEdit("Yolo11")
        self.model_path_edit.setPlaceholderText("Enter path or DETR/Yolo11/Yolo8")
        self.model_button = QPushButton("Browse Model")

        self.directory_label = QLabel("Image Directory:")
        self.directory_edit = QLineEdit()
        self.directory_edit.setPlaceholderText(
            "Enter path to directory containing images"
        )
        self.directory_button = QPushButton("Browse Directory")

        # Run, Navigation, and Save
        self.run_detection_button = QPushButton("Run Detection")
        self.run_detection_button.setEnabled(False)
        self.prev_button = QPushButton("<< Previous")
        self.next_button = QPushButton("Next >>")
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)
        self.save_checkbox = QCheckBox("Save Output Image")
        self.save_checkbox.setChecked(False)

        # --- Image Displays (Labels inside Scroll Areas) ---
        self.original_pixmap_label = QLabel("Original Image Placeholder")
        self.original_pixmap_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- FIX 1: Change QSizePolicy to Preferred/Expanding instead of Ignored
        # Ignored can interfere with QScrollArea's size negotiation.
        self.original_pixmap_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )

        self.detected_pixmap_label = QLabel("Detected Layout Placeholder")
        self.detected_pixmap_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # --- FIX 1: Change QSizePolicy to Preferred/Expanding instead of Ignored
        self.detected_pixmap_label.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred
        )

        # Scroll Areas
        self.original_scroll_area = QScrollArea()
        self.original_scroll_area.setWidgetResizable(True)
        # --- FIX 2 (Alignment): Center the contents of the scroll area ---
        self.original_scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_scroll_area.setWidget(self.original_pixmap_label)

        self.detected_scroll_area = QScrollArea()
        self.detected_scroll_area.setWidgetResizable(True)
        # --- FIX 2 (Alignment): Center the contents of the scroll area ---
        self.detected_scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detected_scroll_area.setWidget(self.detected_pixmap_label)

        self.status_label = QLabel("Status: Ready.")

    def _create_layouts(self):
        """Sets up the layout of the widgets."""
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)

        # 1. Input/Control Area
        control_layout = QGridLayout()
        control_layout.addWidget(self.model_path_label, 0, 0)
        control_layout.addWidget(self.model_path_edit, 0, 1, 1, 2)
        control_layout.addWidget(self.model_button, 0, 3)
        control_layout.addWidget(self.directory_label, 1, 0)
        control_layout.addWidget(self.directory_edit, 1, 1, 1, 2)
        control_layout.addWidget(self.directory_button, 1, 3)
        control_layout.addWidget(self.run_detection_button, 0, 4, 2, 1)
        main_layout.addLayout(control_layout)
        main_layout.addSpacing(15)

        # 2. Image Display Area (Scroll Areas)
        image_layout = QHBoxLayout()
        image_layout.addWidget(self.original_scroll_area)
        image_layout.addWidget(self.detected_scroll_area)
        main_layout.addLayout(image_layout)
        main_layout.addSpacing(15)

        # 3. Navigation and Save Area
        nav_layout = QHBoxLayout()
        nav_layout.addWidget(self.prev_button)
        nav_layout.addStretch(1)
        nav_layout.addWidget(self.save_checkbox)
        nav_layout.addStretch(1)
        nav_layout.addWidget(self.next_button)
        main_layout.addLayout(nav_layout)
        main_layout.addSpacing(10)

        # 4. Status Bar
        main_layout.addWidget(self.status_label)
        self.setCentralWidget(central_widget)

    def _connect_signals(self):
        self.directory_button.clicked.connect(self.select_directory)
        self.model_button.clicked.connect(self.select_model_file)
        self.directory_edit.editingFinished.connect(self.load_directory_from_path)
        self.model_path_edit.editingFinished.connect(self._check_run_prerequisites)
        self.run_detection_button.clicked.connect(self.run_detection)
        self.prev_button.clicked.connect(lambda: self.navigate_image(-1))
        self.next_button.clicked.connect(lambda: self.navigate_image(1))

    def select_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if dir_path:
            self.directory_edit.setText(dir_path)
            self.load_directory_from_path()

    def select_model_file(self):
        model_path, _ = QFileDialog.getOpenFileName(
            self, "Select Model File (.pt)", "", "Model Files (*.pt *.pth)"
        )
        if model_path:
            self.model_path_edit.setText(model_path)
            self._check_run_prerequisites()

    def load_directory_from_path(self):
        dir_path_str = self.directory_edit.text()
        if not dir_path_str:
            return

        try:
            dir_path = Path(dir_path_str)
            if not dir_path.is_dir():
                self.status_label.setText("Status: Invalid directory path.")
                self.current_directory = None
                self._check_run_prerequisites()
                return

            self.current_directory = dir_path
            self.image_files = sorted(
                [
                    f
                    for f in self.current_directory.iterdir()
                    if f.is_file() and f.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
                ]
            )

            self.current_image_index = 0 if self.image_files else -1

            self.original_pixmap_label.clear()
            self.detected_pixmap_label.clear()
            self.detected_pixmap_label.setText("Detected Layout Placeholder")

            # Reset the detected image size placeholder label
            self.detected_pixmap_label.setFixedSize(QSize(0, 0))
            self.detected_pixmap_label.setMinimumSize(QSize(0, 0))

            if self.image_files:
                self.load_current_image()
                self.status_label.setText(
                    f"Status: Directory loaded with {len(self.image_files)} images."
                )
            else:
                self.status_label.setText("Status: No supported images found.")
                self.image_files = []

            self._update_navigation_buttons()
            self._check_run_prerequisites()

        except Exception as e:
            self.status_label.setText(f"Status: Error loading directory: {e}")
            self.current_directory = None
            self._check_run_prerequisites()

    def _check_run_prerequisites(self):
        model_input = self.model_path_edit.text().strip()
        valid_predefined = model_input in ["DETR", "Yolo11", "Yolo8"]
        valid_custom_path = Path(model_input).is_file() if model_input else False

        if valid_predefined:
            self.current_model_type = model_input
        elif valid_custom_path:
            self.current_model_type = "Custom_YOLO"
        else:
            self.current_model_type = None

        is_ready = (
            self.current_directory is not None
            and self.image_files
            and self.current_model_type is not None
        )
        self.run_detection_button.setEnabled(is_ready)

    def load_current_image(self):
        """Loads and displays the current image file, scaled to fit the view."""
        if self.image_files and 0 <= self.current_image_index < len(self.image_files):
            img_path = self.image_files[self.current_image_index]
            pixmap = QPixmap(str(img_path))

            # --- Fix for Distortion: Scale Pixmap to fit ScrollArea viewport and set QLabel size ---
            viewport_size = self.original_scroll_area.viewport().size()
            scaled_pixmap = pixmap.scaled(
                viewport_size,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )

            self.original_pixmap_label.setPixmap(scaled_pixmap)
            # Set the label size to the scaled pixmap size (CRUCIAL for QScrollArea behavior)
            self.original_pixmap_label.setFixedSize(scaled_pixmap.size())
            # -----------------------------------------------------------------------------

            self.detected_pixmap_label.clear()
            self.detected_pixmap_label.setText("Detected Layout\n(Run detection first)")

            # Reset detected image size to placeholder size
            self.detected_pixmap_label.setFixedSize(QSize(0, 0))

            self._update_navigation_buttons()
            self.status_label.setText(
                f"Status: Loaded {img_path.name} ({self.current_image_index + 1}/{len(self.image_files)})"
            )
        else:
            self.original_pixmap_label.setText("No Image Loaded")
            self.detected_pixmap_label.setText("No Image Loaded")
            self._update_navigation_buttons()

    def _update_navigation_buttons(self):
        if not self.image_files:
            self.prev_button.setEnabled(False)
            self.next_button.setEnabled(False)
            return
        is_first = self.current_image_index == 0
        is_last = self.current_image_index == len(self.image_files) - 1
        self.prev_button.setEnabled(not is_first)
        self.next_button.setEnabled(not is_last)

    def navigate_image(self, direction: int):
        new_index = self.current_image_index + direction
        if 0 <= new_index < len(self.image_files):
            self.current_image_index = new_index
            self.load_current_image()

    def run_detection(self):
        if self.current_image_index == -1 or not self.current_model_type:
            self.status_label.setText("Status: Missing image or model selection.")
            return

        img_path = str(self.image_files[self.current_image_index])
        model_input = self.model_path_edit.text().strip()
        model_name_for_save = self.current_model_type

        try:
            self.status_label.setText(
                f"Status: Running {self.current_model_type} detection on {Path(img_path).name}..."
            )
            QApplication.processEvents()

            if self.current_model_type == "Custom_YOLO":
                model = YOLO(model_input)
                results = model.predict(
                    source=img_path, conf=0.25, iou=0.7, save=False, verbose=False
                )

                if results and hasattr(results[0], "plot"):
                    img_np_bgr = results[0].plot()
                    result_pil_img = Image.fromarray(img_np_bgr[..., ::-1])
                    model_name_for_save = Path(model_input).name
                else:
                    raise Exception(
                        "Custom YOLO model did not return plottable results."
                    )
            else:
                result_pil_img: Image.Image = self.detector.detect_layout(
                    self.current_model_type, img_path
                )

            self.display_detected_image(result_pil_img)

            if self.save_checkbox.isChecked():
                self.save_detected_image(result_pil_img, model_name_for_save)

            self.status_label.setText(
                f"Status: Detection complete for {Path(img_path).name} using {model_name_for_save}."
            )

        except Exception as e:
            self.status_label.setText(
                f"Status: ERROR during detection with {model_name_for_save}: {e}"
            )
            print(f"ERROR: {e}")

    def display_detected_image(self, pil_image: Image.Image):
        """Converts a PIL Image to QPixmap and displays it, scaled to fit the view."""
        data = pil_image.convert("RGB").tobytes("raw", "RGB")
        qimage = QImage(
            data, pil_image.size[0], pil_image.size[1], QImage.Format.Format_RGB888
        )
        pixmap = QPixmap.fromImage(qimage)

        # --- Fix for Distortion: Scale the Pixmap to fit the ScrollArea viewport and set QLabel size ---
        viewport_size = self.detected_scroll_area.viewport().size()
        scaled_pixmap = pixmap.scaled(
            viewport_size,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        self.detected_pixmap_label.setPixmap(scaled_pixmap)
        # Set the label size to the scaled pixmap size (CRUCIAL)
        self.detected_pixmap_label.setFixedSize(scaled_pixmap.size())
        # -------------------------------------------------------------------------------------

    def save_detected_image(self, pil_image: Image.Image, model_name: str):
        if not self.current_directory:
            return

        save_dir = self.current_directory / "output"
        save_dir.mkdir(exist_ok=True)
        original_file = self.image_files[self.current_image_index]
        model_tag = model_name.replace(".pt", "").replace("Custom_YOLO", "custom")
        save_name = f"{original_file.stem}_{model_tag}_detected{original_file.suffix}"
        save_path = save_dir / save_name

        try:
            pil_image.save(str(save_path))
            self.status_label.setText(
                self.status_label.text() + f" Output saved to {save_path.name}"
            )
        except Exception as e:
            self.status_label.setText(
                self.status_label.text() + f" ERROR saving output: {e}"
            )


if __name__ == "__main__":
    Path("./models").mkdir(exist_ok=True)
    app = QApplication(sys.argv)
    window = LayoutDetectionApp()
    window.show()
    sys.exit(app.exec())
