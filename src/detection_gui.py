import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPointF, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeySequence,
    QPixmap,
    QTransform,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from ultralytics import YOLO

# --- Robust Import Fix for Local Modules ---
sys.path.append(str(Path(__file__).resolve().parent))
# -------------------------------------------

try:
    from detector import LayoutDetector
except ImportError as e:
    # Handle the case where the detector module might not be available
    # for simple code execution, but keep the structure for a complete script.
    # We will define a dummy class to allow the GUI to run if detector.py is missing.
    class LayoutDetector:
        def __init__(self, model_dir_path):
            pass

        def detect_layout(self, model_type, img_path):
            # Dummy return values for missing detector
            print(f"Warning: LayoutDetector not found. Dummy detection running.")
            return Image.new("RGB", (100, 100), color="red"), {}, []

    print(
        f"Warning: Could not import 'LayoutDetector'. Using dummy class. Details: {e}"
    )


# --- Configuration ---
SUPPORTED_IMAGE_EXTENSIONS = [".png", ".jpeg", ".jpg"]

# Paths relative to the script's location (/Users/shrikar/Padh_Lo/src)
# Project root is '..' from the 'src' directory
MODEL_DIR_PATH = Path(__file__).resolve().parent.parent / "Models"
OUTPUT_FOLDER_NAME = (
    "output"  # This folder is created inside the selected Image Directory
)
# -------------------------


class ZoomPanViewer(QLabel):
    """A QLabel subclass to display a QPixmap with zoom and pan capabilities."""

    # Signal emitted when the scale factor changes
    zoom_changed = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.original_pixmap = QPixmap()
        self.scale_factor = 0.2
        self.pan_start_point = QPointF()
        self.is_panning = False
        self.offset = QPointF(0, 0)
        self.setText("Image Placeholder")

    def setPixmap(self, pixmap):
        self.original_pixmap = pixmap
        # Reset transforms on new image load
        self.scale_factor = 0.2
        self.offset = QPointF(0, 0)
        self.update_transform()

    def update_transform(self):
        if self.original_pixmap.isNull():
            self.clear()
            self.setFixedSize(QSize(0, 0))
            self.zoom_changed.emit(0.0)
            return

        # 1. Scaling
        scaled_width = int(self.original_pixmap.width() * self.scale_factor)
        scaled_height = int(self.original_pixmap.height() * self.scale_factor)

        scaled_pixmap = self.original_pixmap.scaled(
            scaled_width,
            scaled_height,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )

        # 2. Translation (Pan)
        transform = QTransform()
        transform.translate(self.offset.x(), self.offset.y())
        # Apply transformation to the scaled pixmap
        transformed_pixmap = scaled_pixmap.transformed(
            transform, Qt.TransformationMode.SmoothTransformation
        )

        # Update the QLabel
        super().setPixmap(transformed_pixmap)

        # Set the label size to the transformed pixmap size directly
        self.setFixedSize(transformed_pixmap.size())

        # Emit the current zoom factor
        self.zoom_changed.emit(self.scale_factor)

    def wheelEvent(self, event):
        # Zoom functionality
        zoom_in_factor = 1.25
        zoom_out_factor = 1 / zoom_in_factor

        old_scale = self.scale_factor

        if event.angleDelta().y() > 0:
            self.scale_factor *= zoom_in_factor
        else:
            self.scale_factor *= zoom_out_factor

        # Clamp scale between 0.1 and 10.0
        self.scale_factor = max(0.1, min(10.0, self.scale_factor))

        if old_scale != self.scale_factor:
            self.update_transform()
            # No need for self.adjustSize() here if setFixedSize is used,
            # but keep it if the scroll area is not updating correctly.
            # self.adjustSize()

        event.accept()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_panning = True
            self.pan_start_point = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.is_panning = False
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()

    def mouseMoveEvent(self, event):
        if self.is_panning:
            delta = event.position() - self.pan_start_point

            # Update the offset based on the mouse movement
            self.offset += delta
            self.pan_start_point = event.position()
            self.update_transform()

            # Manually adjust scrollbar positions for panning effect
            # Note: This part handles the scroll area movement when panning the image
            if (
                self.parent()
                and self.parent().parent()
                and isinstance(self.parent().parent(), QScrollArea)
            ):
                scroll_area = self.parent().parent()
                h_bar = scroll_area.horizontalScrollBar()
                v_bar = scroll_area.verticalScrollBar()

                # Move scrollbars opposite to mouse movement (panning effect)
                # We need to subtract the delta because moving the mouse right means
                # the *content* moves right, so the scrollbar position should decrease.
                h_bar.setValue(h_bar.value() - int(delta.x()))
                v_bar.setValue(v_bar.value() - int(delta.y()))
            event.accept()


class LayoutDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("ML Document Layout Viewer")
        self.setGeometry(100, 100, 1600, 950)

        # Pass the desired model directory path to the detector
        self.detector = LayoutDetector(model_dir_path=MODEL_DIR_PATH)
        self.image_files = []
        self.current_image_index = -1
        self.current_directory = None
        self.current_model_type = None
        self.last_detected_pil_image = None
        # Add a placeholder for repo_root which is used in save_crops
        # Assuming the directory edit box path is inside a larger project structure
        self.repo_root = Path(__file__).resolve().parent.parent

        self._create_widgets()
        self._create_layouts()
        self._connect_signals()

        self._check_run_prerequisites()
        # Attempt to load the default path shown in the image
        self.load_directory_from_path()

    def _create_widgets(self):
        """Initializes all necessary GUI components."""

        # --- Input Controls ---
        self.model_path_label = QLabel("Model:")
        self.model_combo = QComboBox()
        self.model_combo.addItems(["Yolo11", "Yolo8", "Detectron2", "DETR"])

        self.directory_label = QLabel("Image Directory:")
        self.directory_edit = QLineEdit(
            "/Users/shrikar/layoutdetectiontest/dataset/images"
        )
        self.directory_edit.setPlaceholderText(
            "Enter path to directory containing images"
        )
        self.directory_button = QPushButton("Browse Directory")
        self.directory_button.setShortcut(QKeySequence(Qt.Modifier.CTRL | Qt.Key.Key_D))

        # Run, Navigation, and Save
        self.run_detection_button = QPushButton("▶ Run Detection")
        self.run_detection_button.setShortcut(QKeySequence(Qt.Key.Key_Return))
        self.run_detection_button.setEnabled(False)

        self.legend_button = QPushButton("Hide Legend")
        self.legend_button.setCheckable(True)
        self.legend_button.setChecked(True)  # Initially shown

        # Navigation buttons with shortcuts
        self.prev_button = QPushButton("<< Previous")
        self.prev_button.setShortcut(QKeySequence(Qt.Key.Key_Less))
        self.next_button = QPushButton("Next >>")
        self.next_button.setShortcut(QKeySequence(Qt.Key.Key_Greater))
        self.prev_button.setEnabled(False)
        self.next_button.setEnabled(False)

        self.save_mode_label = QLabel("Save Mode:")
        self.save_mode_combo = QComboBox()
        self.save_mode_combo.addItems(["Don't Save", "Save Full Image", "Save Crops"])
        self.save_mode_combo.setToolTip(
            f"If checked, the detected image will be saved to a new '{OUTPUT_FOLDER_NAME}' subfolder inside the selected Image Directory."
        )

        # --- Zoom Level Indicators ---
        self.original_zoom_label = QLabel("Zoom: 100%")
        self.original_zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detected_zoom_label = QLabel("Zoom: 100%")
        self.detected_zoom_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # -----------------------------

        # --- Dedicated Zoom Controller Buttons for Original Image ---
        self.original_zoom_in_btn = QPushButton("Zoom In (+)")
        self.original_zoom_out_btn = QPushButton("Zoom Out (-)")
        self.original_zoom_reset_btn = QPushButton("Reset")

        # --- Dedicated Zoom Controller Buttons for Detected Image ---
        self.detected_zoom_in_btn = QPushButton("Zoom In (+)")
        self.detected_zoom_out_btn = QPushButton("Zoom Out (-)")
        self.detected_zoom_reset_btn = QPushButton("Reset")

        # --- Image Displays (Using the new ZoomPanViewer) ---
        self.original_pixmap_label = ZoomPanViewer()
        self.original_pixmap_label.setText("Original Image Placeholder")

        self.detected_pixmap_label = ZoomPanViewer()
        self.detected_pixmap_label.setText("Detected Layout Placeholder")

        # Scroll Areas (Fixed alignment)
        self.original_scroll_area = QScrollArea()
        self.original_scroll_area.setWidgetResizable(True)
        self.original_scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.original_scroll_area.setWidget(self.original_pixmap_label)

        self.detected_scroll_area = QScrollArea()
        self.detected_scroll_area.setWidgetResizable(True)
        self.detected_scroll_area.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detected_scroll_area.setWidget(self.detected_pixmap_label)

        # --- STATUS LABEL CHANGE: Added shortcut hint ---
        self.status_label = QLabel("Status: 🟢 Ready (Press Alt/Option for Info)")
        self.status_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

    def _create_layouts(self):
        """Sets up the layout of the widgets."""
        central_widget = QWidget()
        main_layout = QVBoxLayout(central_widget)

        # --- START OF MODIFIED CONTROL LAYOUT ---
        # 1. Input/Control Area using stacked Horizontal Layouts

        # Top Row Layout: Model, Save Mode, Directory Path, Browse Button
        # This creates the layout: Model: [Drop Down] Save Mode: [Drop Down] Image Directory: [Edit Box] [Browse Directory Button]
        top_control_layout = QHBoxLayout()
        top_control_layout.addWidget(self.model_path_label)
        top_control_layout.addWidget(self.model_combo)
        top_control_layout.addWidget(self.save_mode_label)
        top_control_layout.addWidget(self.save_mode_combo)
        top_control_layout.addWidget(self.directory_label)
        # Give the directory edit box a stretch factor to take up more space
        top_control_layout.addWidget(self.directory_edit, 1)
        top_control_layout.addWidget(self.directory_button)

        # Bottom Row Layout: Legend and Run Buttons
        # This creates the layout: [Legend Button] [Run Detection Button] (Pushed right)
        bottom_control_layout = QHBoxLayout()
        bottom_control_layout.addWidget(self.legend_button)
        # Add a stretch to push the Run Detection button to the right
        bottom_control_layout.addStretch(1)
        bottom_control_layout.addWidget(self.run_detection_button)

        # Stack the two horizontal layouts vertically
        control_stack_layout = QVBoxLayout()
        control_stack_layout.addLayout(top_control_layout)
        control_stack_layout.addLayout(bottom_control_layout)

        main_layout.addLayout(control_stack_layout)
        main_layout.addSpacing(15)
        # --- END OF MODIFIED CONTROL LAYOUT ---

        # 2. Image Display Area (Scroll Areas)
        image_views_layout = QHBoxLayout()
        image_views_layout.addWidget(self.original_scroll_area, 1)
        image_views_layout.addWidget(self.detected_scroll_area, 1)
        main_layout.addLayout(image_views_layout)

        # 3. Dedicated Zoom Controllers and Labels at the bottom

        # Left Panel (Original Image) Controls
        original_controls_layout = QHBoxLayout()
        original_controls_layout.addWidget(self.original_zoom_label)
        original_controls_layout.addWidget(self.original_zoom_in_btn)
        original_controls_layout.addWidget(self.original_zoom_out_btn)
        original_controls_layout.addWidget(self.original_zoom_reset_btn)

        # Right Panel (Detected Image) Controls
        detected_controls_layout = QHBoxLayout()
        detected_controls_layout.addWidget(self.detected_zoom_label)
        detected_controls_layout.addWidget(self.detected_zoom_in_btn)
        detected_controls_layout.addWidget(self.detected_zoom_out_btn)
        detected_controls_layout.addWidget(self.detected_zoom_reset_btn)

        # Combine the two control strips
        bottom_controls_layout = QHBoxLayout()
        bottom_controls_layout.addLayout(original_controls_layout, 1)
        bottom_controls_layout.addLayout(detected_controls_layout, 1)

        main_layout.addLayout(bottom_controls_layout)
        main_layout.addSpacing(15)

        # 4. Navigation and Save Area
        nav_layout = QHBoxLayout()
        nav_layout.addWidget(self.prev_button)
        nav_layout.addStretch(1)
        # save_checkbox removed, handled by save_mode_combo now
        nav_layout.addStretch(1)
        nav_layout.addWidget(self.next_button)
        main_layout.addLayout(nav_layout)
        main_layout.addSpacing(10)

        # 5. Status Bar
        main_layout.addWidget(self.status_label)
        # Create central widget
        central_widget.setLayout(main_layout)
        self.setCentralWidget(central_widget)

        # --- Legend Dock Widget ---
        self.legend_dock = QDockWidget("Legend & Statistics", self)
        self.legend_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )

        self.legend_table = QTableWidget()
        self.legend_table.setColumnCount(3)
        self.legend_table.setHorizontalHeaderLabels(["Color", "Class", "Count"])
        self.legend_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.legend_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.legend_table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        self.legend_dock.setWidget(self.legend_table)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.legend_dock)

        # Connect dock visibility change to button state
        self.legend_dock.visibilityChanged.connect(self._on_dock_visibility_changed)

    def _on_dock_visibility_changed(self, visible):
        self.legend_button.setChecked(visible)
        self.legend_button.setText("Hide Legend" if visible else "Show Legend")

    def _connect_signals(self):
        self.directory_button.clicked.connect(self.select_directory)
        self.directory_edit.editingFinished.connect(self.load_directory_from_path)
        self.model_combo.currentTextChanged.connect(self._check_run_prerequisites)
        self.run_detection_button.clicked.connect(self.run_detection)
        self.legend_button.clicked.connect(self.toggle_legend)
        self.prev_button.clicked.connect(lambda: self.navigate_image(-1))
        self.next_button.clicked.connect(lambda: self.navigate_image(1))

        # Connect ZoomPanViewer signals to update the zoom labels
        self.original_pixmap_label.zoom_changed.connect(
            lambda factor: self._update_zoom_label(self.original_zoom_label, factor)
        )
        self.detected_pixmap_label.zoom_changed.connect(
            lambda factor: self._update_zoom_label(self.detected_zoom_label, factor)
        )

        # Connect dedicated zoom controller buttons
        self.original_zoom_in_btn.clicked.connect(
            lambda: self._adjust_single_zoom(self.original_pixmap_label, 1.25)
        )
        self.original_zoom_out_btn.clicked.connect(
            lambda: self._adjust_single_zoom(self.original_pixmap_label, 1 / 1.25)
        )
        self.original_zoom_reset_btn.clicked.connect(
            lambda: self._adjust_single_zoom(
                self.original_pixmap_label, 1.0, reset=True
            )
        )

        self.detected_zoom_in_btn.clicked.connect(
            lambda: self._adjust_single_zoom(self.detected_pixmap_label, 1.25)
        )
        self.detected_zoom_out_btn.clicked.connect(
            lambda: self._adjust_single_zoom(self.detected_pixmap_label, 1 / 1.25)
        )
        self.detected_zoom_reset_btn.clicked.connect(
            lambda: self._adjust_single_zoom(
                self.detected_pixmap_label, 1.0, reset=True
            )
        )

        # Connect main window events
        self.keyPressEvent = self._key_press_handler

    def _adjust_single_zoom(self, viewer: ZoomPanViewer, factor: float, reset=False):
        """Applies zoom to a single viewer panel."""
        if not viewer.original_pixmap.isNull():
            if reset:
                viewer.scale_factor = 0.2  # Reset to the initial scale
                viewer.offset = QPointF(0, 0)  # Also reset pan offset
            else:
                viewer.scale_factor *= factor

            # Clamp scale
            viewer.scale_factor = max(0.1, min(10.0, viewer.scale_factor))
            viewer.update_transform()
            # viewer.adjustSize() # Removed, as setFixedSize in update_transform should suffice

    def _update_zoom_label(self, label: QLabel, factor: float):
        if factor == 0.0:
            label.setText("Zoom: N/A")
        else:
            label.setText(f"Zoom: {factor * 100:.0f}%")

    def _show_shortcuts_dialog(self):
        # UPDATED dialog text to include DocTR_DB
        shortcut_text = f"""
        <html>
        <head><style>
            h3 {{ margin-top: 5px; margin-bottom: 5px; color: #333; }}
            ul {{ margin-top: 5px; padding-left: 20px; }}
            li {{ margin-bottom: 5px; }}
            .shortcut {{ font-weight: bold; color: #1e88e5; }}
            .desc {{ font-style: italic; color: #555; }}
            .models {{ font-weight: bold; color: #d84315; }}
        </style></head>
        <body>
        <h2>⌨️ <b>Keyboard Shortcuts & Usage Directions</b></h2>

        <h3>General Actions</h3>
        <ul>
            <li><b>Run Detection:</b> <span class="shortcut">Enter</span></li>
            <li><b>Next Image:</b> <span class="shortcut">&gt;</span> (<span class="desc">Shift + .</span>)</li>
            <li><b>Previous Image:</b> <span class="shortcut">&lt;</span> (<span class="desc">Shift + ,</span>)</li>
            <li><b>Browse Directory:</b> <span class="shortcut">Cmd/Ctrl + D</span></li>
            <li><b>Show This Dialog:</b> <span class="shortcut">Alt</span> (<span class="desc">Option </span>)</li>
             <li><b>Zoom In/Out:</b> <span class="shortcut">Mouse Wheel</span> (<span class="desc">over image</span>)</li>
            <li><b>Pan/Move Image:</b> <span class="shortcut">Click and Drag</span> (<span class="desc">Left Mouse Button</span>)</li>
        </ul>

        <h3>Model Configuration Directions</h3>
        <p>Select a model from the dropdown menu:</p>
        <ul>
            <li>
                <b>Available Models:</b>
                <span class="models">Yolo11</span>, <span class="models">Yolo8</span>, <span class="models">Detectron2</span>, <span class="models">DETR</span>.
            </li>
        </ul>
        <p>Output images will be saved in the <code>{OUTPUT_FOLDER_NAME}</code> subfolder within your repo.</p>

        </body>
        </html>
        """
        msg = QMessageBox()
        msg.setWindowTitle("Keyboard Shortcuts & Model Info")
        msg.setTextFormat(Qt.TextFormat.RichText)
        msg.setText(shortcut_text)
        msg.exec()

    def _key_press_handler(self, event):
        # Detect Alt (Option) key press to show shortcuts
        if event.key() == Qt.Key.Key_Alt or event.key() == Qt.Key.Key_AltGr:
            self._show_shortcuts_dialog()
            event.accept()
        else:
            super().keyPressEvent(event)

    def on_resize(self, event):
        # When the window resizes, manually trigger transform updates
        # This is often needed with QScrollArea and manual QLabel sizing
        if not self.original_pixmap_label.original_pixmap.isNull():
            self.original_pixmap_label.update_transform()
        if not self.detected_pixmap_label.original_pixmap.isNull():
            self.detected_pixmap_label.update_transform()

        super().resizeEvent(event)

    def select_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Image Directory")
        if dir_path:
            self.directory_edit.setText(dir_path)
            self.load_directory_from_path()

    def load_directory_from_path(self):
        dir_path_str = self.directory_edit.text()
        if not dir_path_str:
            return

        try:
            dir_path = Path(dir_path_str)
            if not dir_path.is_dir():
                self.status_label.setText("Status: 🔴 Invalid directory path")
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

            # Clear and reset transform/zoom on image placeholders
            # Setting a new empty pixmap automatically calls update_transform() inside ZoomPanViewer
            self.original_pixmap_label.setPixmap(QPixmap())
            self.detected_pixmap_label.setPixmap(QPixmap())
            self.detected_pixmap_label.setText("Detected Layout Placeholder")
            self.last_detected_pil_image = None  # Reset detected image

            # The ZoomPanViewer emits a signal upon setPixmap, which updates the zoom label.
            # No manual update here is needed if ZoomPanViewer is configured correctly.

            if self.image_files:
                self.load_current_image()
                self.status_label.setText(
                    f"Status: Directory loaded with {len(self.image_files)} images."
                )
            else:
                self.status_label.setText("Status: 🟡 No supported images found.")
                self.image_files = []

            self._update_navigation_buttons()
            self._check_run_prerequisites()

        except Exception as e:
            self.status_label.setText(f"Status: 🔴 Error loading directory: {e}")
            self.current_directory = None
            self._check_run_prerequisites()

    def _check_run_prerequisites(self):
        # Dropdown always has a valid selection from our list
        self.current_model_type = self.model_combo.currentText()

        is_ready = (
            self.current_directory is not None
            and self.image_files
            and self.current_model_type is not None
        )
        self.run_detection_button.setEnabled(is_ready)
        self.run_detection_button.setText(
            "▶ Run Detection" if is_ready else "▶ Run Detection (Disabled)"
        )

    def load_current_image(self):
        """Loads and displays the current image file."""
        if not self.image_files or not (
            0 <= self.current_image_index < len(self.image_files)
        ):
            self.original_pixmap_label.setText("No Image Loaded")
            self.detected_pixmap_label.setText("No Image Loaded")
            self._update_navigation_buttons()
            return

        img_path = self.image_files[self.current_image_index]
        pixmap = QPixmap(str(img_path))

        # Reset and set pixmap (resets zoom/pan)
        self.original_pixmap_label.setPixmap(pixmap)

        self.detected_pixmap_label.setPixmap(QPixmap())  # Clears and resets transform
        self.detected_pixmap_label.setText("Detected Layout\n(Run detection first)")
        self.last_detected_pil_image = None  # Reset detected image

        # Clear the legend when loading a new image
        self.update_legend({})

        self._update_navigation_buttons()
        self.status_label.setText(
            f"Status: Loaded {img_path.name} ({self.current_image_index + 1}/{len(self.image_files)})"
        )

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
        model_name_for_save = self.current_model_type

        try:
            self.status_label.setText(
                f"Status: Running {self.current_model_type} detection on {Path(img_path).name}..."
            )
            QApplication.processEvents()

            # --- Perform Detection ---
            # This calls your layout_detector.py function
            result_pil_img, stats_dict, detections = self.detector.detect_layout(
                self.current_model_type, img_path
            )
            # --- End Detection ---

            # --- Store the correct PIL image result and display it immediately ---
            self.last_detected_pil_image = result_pil_img
            self.display_detected_image(result_pil_img)

            # Update Legend
            self.update_legend(stats_dict)

            # --- Handle Saving ---
            save_mode = self.save_mode_combo.currentText()

            if save_mode == "Save Full Image":
                self.save_detected_image(result_pil_img, model_name_for_save)
            elif save_mode == "Save Crops":
                self.save_crops(img_path, detections, model_name_for_save)

            self.status_label.setText(
                f"Status: Detection complete for {Path(img_path).name} using {model_name_for_save}."
            )

        except Exception as e:
            self.status_label.setText(
                f"Status: 🔴 ERROR during detection with {model_name_for_save}: {e}"
            )
            print(f"ERROR: {e}")

    def display_detected_image(self, pil_image: Image.Image):
        """Converts a PIL Image to QPixmap and displays it in the detected viewer."""
        # Ensure image is in RGB format for consistent QImage conversion
        rgb_image = pil_image.convert("RGB")
        data = rgb_image.tobytes("raw", "RGB")

        # Create QImage directly from the raw data buffer, explicitly setting bytesPerLine (stride)
        qimage = QImage(
            data,
            rgb_image.size[0],
            rgb_image.size[1],
            rgb_image.size[0] * 3,  # Stride: width * 3 bytes (RGB)
            QImage.Format.Format_RGB888,
        )

        pixmap = QPixmap.fromImage(qimage)

        # Set new image in the ZoomPanViewer, which handles display and resets zoom/pan
        self.detected_pixmap_label.setPixmap(pixmap)

    def save_detected_image(self, pil_image: Image.Image, model_name: str):
        # We rely on pil_image being the correct, current result passed from run_detection
        if not pil_image:
            self.status_label.setText(
                self.status_label.text()
                + " 🔴 ERROR: No detected image available to save."
            )
            return

        if not self.current_directory:
            return

        # Use the configured output folder name
        save_dir = self.current_directory / OUTPUT_FOLDER_NAME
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
                self.status_label.text() + f" 🔴 ERROR saving output: {e}"
            )

    def save_crops(self, original_img_path: str, detections: list, model_name: str):
        """Saves cropped images for each detection."""
        try:
            # Create output directory: repo_root/output/<FILENAME>/
            original_path = Path(original_img_path)
            # This path is relative to the directory containing the script's parent folder.
            base_output_dir = self.repo_root / OUTPUT_FOLDER_NAME

            # Create a subfolder inside the output folder named after the original image file
            image_output_dir = base_output_dir / original_path.stem
            image_output_dir.mkdir(parents=True, exist_ok=True)

            # Load original image for cropping (clean, no boxes)
            img = Image.open(original_img_path).convert("RGB")

            # Counter for unique filenames
            counts = {}

            for det in detections:
                label = det["label"]
                # Ensure 'box' is a list/tuple of (x1, y1, x2, y2)
                box = det["box"]

                # Increment count for this label
                counts[label] = counts.get(label, 0) + 1
                idx = counts[label]

                # Crop
                # PIL crop expects (left, top, right, bottom) which corresponds to (x1, y1, x2, y2)
                crop = img.crop(box)

                # Save: <class>_<id>.png
                filename = f"{label}_{idx}.png"
                save_path = image_output_dir / filename
                crop.save(save_path)

            self.status_label.setText(
                self.status_label.text()
                + f" | Saved {len(detections)} crops to {image_output_dir.name}/"
            )

        except Exception as e:
            print(f"Error saving crops: {e}")
            self.status_label.setText(
                self.status_label.text() + f" 🔴 ERROR saving crops: {e}"
            )

    def update_legend(self, stats_dict: dict):
        """Updates the dock widget table with legend and statistics."""
        if not stats_dict:
            self.legend_table.setRowCount(0)
            return

        self.legend_table.setRowCount(len(stats_dict))

        for row, (label, data) in enumerate(stats_dict.items()):
            color_val = data.get("color", "black")
            count_val = data.get("count", 0)

            # Color Item
            color_item = QTableWidgetItem()
            # We assume color_val is a valid color string (e.g., "#RRGGBB" or "red")
            color_item.setBackground(QColor(color_val))
            self.legend_table.setItem(row, 0, color_item)

            # Class Item
            class_item = QTableWidgetItem(label)
            class_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.legend_table.setItem(row, 1, class_item)

            # Count Item
            count_item = QTableWidgetItem(str(count_val))
            count_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.legend_table.setItem(row, 2, count_item)

    def toggle_legend(self):
        """Toggles the visibility of the legend dock."""
        if self.legend_dock.isVisible():
            self.legend_dock.close()
            self.legend_button.setText("Show Legend")
            self.legend_button.setChecked(False)
        else:
            self.legend_dock.show()
            self.legend_button.setText("Hide Legend")
            self.legend_button.setChecked(True)


if __name__ == "__main__":
    # Create the custom models directory at the specified path
    MODEL_DIR_PATH.mkdir(exist_ok=True)

    # Environment variable setting is helpful for PySide/Qt on macOS
    if sys.platform == "darwin":
        base_path = os.path.dirname(os.path.abspath(sys.executable))
        # Adjust path dynamically to find plugins, which fixes the cocoa error
        plugin_path = str(Path(base_path).parent / "lib/PySide6/plugins/platforms")
        if Path(plugin_path).is_dir():
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = plugin_path
        # Note: If running from an IDE/virtual environment, this setting might not be needed
        # or might require different path adjustments.

    app = QApplication(sys.argv)
    window = LayoutDetectionApp()
    window.show()
    sys.exit(app.exec())
