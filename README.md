# Padh_Lo
🚧 _This project is currently under active development._

## Dummy Invoice Generation

Python script designed to **automatically generate PDF/.png invoices** from HTML templates. It allows you to create multiple invoices with randomized data for companies, customers, and materials, which is useful for testing, demos, or generating sample datasets.

### Dependencies

**Using conda:**
```bash
conda env create -f Essentials/environment.yml
conda activate padh_lo
```
**Using pip:**
```bash
pip install -r Essentials/requirements.txt
```

### Example Usage
```bash
python src/generate_invoices.py -h
```
---

## YOLOv11 Model Training and Export
This project supports training a YOLOv11 object detection model on custom invoice datasets to detect annotated fields.
**Using conda:**
```bash
conda env create -f Essentials/yolo.yml
conda activate yolo
```
**Using pip:**
```bash
pip install -r Essentials/requirements_yolo.txt
```


1.	Prepare your dataset folder with this structure:
```
dataset/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
└── Project.yaml
```

2. Edit  Project.yaml  to point to your dataset image folders:
```bash
train: path/to/images/train
val: path/to/images/val
nc: <int>                     # number of classes
names: ['Class1', 'Class2', 'Class3', ...]  # class names
```

3. Train

```bash
python src/train_yolo.py -h
```

4. Inference Script in Progress 🚧

---
## EasyOCR Batch Extraction & Indexing
A utility script lets you batch extract text from invoice images using EasyOCR (supports PNG, JPEG, BMP, TIFF). The script features image compression, bounding box visualization, and now also automatic generation of an index.csv file.
Postprocessing Index Feature:
After OCR runs (single file or directory), use the  --index  option to create an index CSV file for summary and dataset analysis.
Example
```bash
python src/easyocr_extract.py \
    --input_directory dataset/images/val \
    --output_directory results/ocr_text \
    --bbox results/bbox \
    --index
```
The resulting index.csv (created in your output directory) contains columns:
	•	Filename
	•	No. Recognised Objects/items
	•	Notes
Let this help summarize and navigate your OCR outputs – useful for verification or dataset curation.

## 👨‍💻 Author

Shrikar Nakhye

Masters in Autonomous Systems, Hochschule Bonn-Rhein-Sieg

📧 nakhyeshrikar@icloud.com

📍 Bonn, Germany

## 🙏 Acknowledgment
Inspired by [Navilan Solutions, Bonn](https://navilansolutions.de)
