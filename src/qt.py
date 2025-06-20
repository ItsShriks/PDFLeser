import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QWidget, QPushButton, QLabel, QFileDialog, QVBoxLayout, QMessageBox
)
from doctr.models import ocr_predictor
from doctr.io import DocumentFile

class OCRApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("PDF OCR Extractor")
        self.setGeometry(100, 100, 400, 150)

        self.init_ui()

        # Load the model once
        self.model = ocr_predictor(pretrained=True)

    def init_ui(self):
        layout = QVBoxLayout()

        self.label = QLabel("Select a PDF to extract text", self)
        layout.addWidget(self.label)

        self.button = QPushButton("Choose PDF", self)
        self.button.clicked.connect(self.choose_file)
        layout.addWidget(self.button)

        self.setLayout(layout)

    def choose_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open PDF", "", "PDF Files (*.pdf)")

        if file_path:
            self.label.setText(f"Selected: {os.path.basename(file_path)}")
            self.run_ocr(file_path)

    def run_ocr(self, pdf_path):
        try:
            doc = DocumentFile.from_pdf(pdf_path)
            result = self.model(doc)

            output_dir = "../output"
            os.makedirs(output_dir, exist_ok=True)
            base_name = os.path.splitext(os.path.basename(pdf_path))[0]
            output_path = os.path.join(output_dir, f"{base_name}.txt")

            with open(output_path, "w", encoding="utf-8") as f:
                for i, page in enumerate(result.pages):
                    f.write(f"\n--- Page {i+1} ---\n")
                    for block in page.blocks:
                        for line in block.lines:
                            line_text = " ".join(word.value for word in line.words)
                            f.write(line_text + "\n")

            QMessageBox.information(self, "Success", f"Text extracted to {output_path}")
        except Exception as e:
            QMessageBox.critical(self, "Error", str(e))

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = OCRApp()
    window.show()
    sys.exit(app.exec_())
