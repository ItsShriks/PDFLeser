# PDFLeser

**PDFLeser** (German for "PDF reader") extracts text and layout from German invoices, in PDF or image form.

It reads the text with OCR and uses a fine-tuned YOLO11 model or an ensemble of layout models to find sections and tables. It also includes the tools used to generate the synthetic training invoices. Text extraction works on PDFs and images; layout detection works on images.

> 🚧 This project is under active development.

**Contents:** [Results](#results) · [Ensemble model](#ensemble-model) · [Setup](#setup) · [Usage](#usage) · [Dataset](#dataset) · [Project structure](#project-structure) · [Known limitations](#known-limitations)

## Highlights

- **Text extraction:** reads German invoices from PDF, PNG or JPEG files and saves the text
- **Synthetic data:** 500 annotated invoices from 50 HTML templates
- **Fine-tuned YOLO11n:** 0.977 mAP@50 on invoice templates it never saw in training
- **Ensemble detection:** YOLO11, Mask R-CNN and Faster R-CNN, with Tesseract as a text fallback
- **Batch OCR:** whole folders of images with EasyOCR, plus Tesseract, docTR and PaddleOCR scripts
- **Desktop viewer:** a PySide6 app for comparing models side by side

## Results

### Layout detection on the invoice dataset

YOLO11n, fine-tuned at 640 px with batch size 8 on a CPU. It was evaluated on 150 validation invoices from 15 templates, none of which appear in the training set.

| Run | Epochs | Precision | Recall | mAP@50 | mAP@50-95 |
|---|---:|---:|---:|---:|---:|
| [`template_v13`](output/runs/detect/template_v13) (best) | 150 | 0.948 | 0.938 | **0.977** | **0.798** |
| [`template_v1`](output/runs/detect/template_v1) | 60 | 0.908 | 0.922 | 0.967 | 0.788 |

Each row shows the run's best epoch: 150 for `template_v13` and 57 for `template_v1`.

Results per class for `template_v13`:

| Class | Labelled | Found | Missed | False detections | AP@50 |
|---|---:|---:|---:|---:|---:|
| Section | 1,403 | 1,352 | 51 | 131 | 0.960 |
| Table | 200 | 200 | 0 | 50 | 0.995 |

The counts come from the [confusion matrix](output/runs/detect/template_v13/confusion_matrix.png). The model finds every table; most of its errors are extra boxes.

**Predictions on validation invoices**

<img src="output/runs/detect/template_v13/val_batch0_pred.jpg" alt="Predicted sections and tables on 16 validation invoices" width="650">

<details>
<summary>Training curves</summary>

![Loss, precision, recall and mAP over 150 epochs](output/runs/detect/template_v13/results.png)

</details>

### Pretrained models on a Swiss QR invoice

These models were trained on general documents, not on this dataset. The images show a single example, not a benchmark.

| YOLO11 | YOLOv8x | DETR |
|:---:|:---:|:---:|
| <img src="output/swiss21_Yolo11_detected.png" alt="YOLO11 detections on a Swiss invoice" width="270"> | <img src="output/swiss21_Yolo8_detected.png" alt="YOLOv8x detections on a Swiss invoice" width="270"> | <img src="output/swiss21_DETR_detected.png" alt="DETR detections on a Swiss invoice" width="270"> |
| Finds the logo, header text and item table, but nothing in the payment slip | Also finds the QR code and parts of the payment slip | Covers most of the page, with more overlapping boxes |

No single model handles the whole page well, which is the reason for the ensemble.

### OCR on the invoice dataset

EasyOCR was run on all 500 invoices and recognised 27,141 text regions, about 54 per invoice. The text is in [`output/txt`](output/txt) and the annotated images are in [`output/img`](output/img).

<img src="output/img/Client_46_invoice_33.png" alt="EasyOCR text regions on a generated invoice" width="450">

OCR accuracy has not been measured yet. Common errors include text over logos or coloured headers, and missing single digits.

## Ensemble model

The ensemble runs several detectors on the same page and merges their boxes, so one model can cover what another misses.

**What it can do**

- **Find page elements:** text, titles, lists, tables and figures
- **Combine models:** merge overlapping boxes from different detectors into one result
- **Read the text:** run Tesseract on the detected regions, in German and English by default
- **Fill gaps:** use OCR and gap detection to add areas the detectors missed
- **Adapt to the document:** choose a preset for clean, complex or form-like pages, or set the thresholds yourself
- **Export results:** save JSON with positions, scores and text, a plain text file, cropped regions or an annotated image
- **Use your own model:** plug in custom YOLO weights, or run a single detector on its own

These features are split across two versions:

| | [`ensemble.py`](src/ensemble.py) | [`ensemble_detection.py`](src/ensemble_detection.py) |
|---|---|---|
| **Detectors** | YOLO11 + Mask R-CNN | Mask R-CNN + Faster R-CNN |
| **Merging** | Averages overlapping boxes of the same class, weighted by confidence | Keeps the most confident box and drops overlapping ones (NMS) |
| **Tesseract** | Reads the text inside detected regions | Adds text regions the detectors missed |
| **Extra** | JSON, text and cropped-region export | Fills large uncovered areas; presets for document types |
| **Used by** | Command line | Command line and desktop viewer ("Detectron2") |

```mermaid
flowchart LR
    A[Invoice image] --> B[YOLO11]
    A --> C[Mask R-CNN]
    B --> D[Merge overlapping<br/>boxes by class]
    C --> D
    D --> E[Tesseract OCR]
    E --> F[JSON, text<br/>and crops]
```

*How `ensemble.py` works.*

Both R-CNN models use a ResNet-50 FPN backbone trained on PubLayNet, which has five classes: text, title, list, table and figure.

## Setup

```bash
git clone https://github.com/ItsShriks/PDFLeser.git
cd PDFLeser
```

Each part of the project has its own environment:

| Task | Conda | Pip |
|---|---|---|
| Generate invoices | `Essentials/environment.yml` | `Essentials/requirements.txt` |
| Train and run YOLO | `Essentials/yolo.yml` | `Essentials/requirements_yolo.txt` |
| EasyOCR | `Essentials/easyocr.yml` | – |
| Text extraction, ensemble and desktop viewer | `Essentials/qtgui.yml` | – |

For example:

```bash
conda env create -f Essentials/yolo.yml
conda activate yolo
```

The Conda files were exported on macOS, so other systems may need different package builds. The ensemble uses Detectron2, which may not work on macOS, so Linux is recommended for it. It also needs Tesseract with German language data (on Ubuntu: `sudo apt-get install tesseract-ocr tesseract-ocr-deu`).

### Pretrained models

The ensemble and the desktop viewer look for models in a `Models/` folder. Download them from the [Layout Detection release](https://github.com/ItsShriks/PDFLeser/releases/tag/Models), for example with the GitHub CLI:

```bash
gh release download Models --repo ItsShriks/PDFLeser --dir Models
```

The Mask R-CNN and Faster R-CNN weights (about 350 MB and 330 MB) are downloaded from [LayoutParser on Hugging Face](https://huggingface.co/layoutparser/detectron2) the first time they are used.

## Usage

Run all commands from the project folder. Add `-h` to a command-line script to see its options.

### Extract text from a PDF or image

```bash
python src/extractor.py path/to/invoice.pdf
```

The text is saved in the `output/` folder. German is the default language; use `--lang` to change it. This needs Tesseract with German language data, and PDFs also need [Poppler](https://poppler.freedesktop.org/).

### Generate invoices

```bash
python src/generate_invoices.py --template_folder templates --num_invoices 10 --generate_images --output_base_folder dataset/generated
```

Leave out `--generate_images` to get PDF files instead of PNG images.

### Train YOLO11

```bash
python src/train_yolo.py --data dataset/Project.yaml --weights yolo11n.pt --epochs 150
```

The script validates the model after training and exports it to ONNX.

### Detect sections and tables

```bash
python src/infrerence_yolo.py --model output/runs/detect/template_v13/weights/best.pt --image dataset/images/val/Client_46_invoice_33.png --save
```

### Run the ensemble

YOLO11 + Mask R-CNN with OCR (add `--yolo-model` to use your own YOLO weights):

```bash
python src/ensemble.py --input dataset/swiss/swiss21.png --json-output layout.json --text-output text.txt
```

Mask R-CNN + Faster R-CNN with a preset (`default`, `clean`, `complex`, `forms` or `accurate`):

```bash
python src/ensemble_detection.py dataset/swiss/swiss21.png --preset forms --save ensemble.png
```

### Extract text with EasyOCR

```bash
python src/read_easyocr.py --input_directory dataset/images/val --output_directory results/txt --bbox results/img --index
```

`--index` also writes an `index.csv` with the number of text regions found in each file.

### Open the desktop viewer

```bash
python src/detection_gui.py
```

## Dataset

The invoices are generated from HTML templates with random companies, customers and line items. Training and validation use different templates, so the scores show how well the model handles new layouts.

| Split | Templates | Invoices | Sections | Tables |
|---|---:|---:|---:|---:|
| Train | 35 | 350 | 1,840 | 650 |
| Validation | 15 | 150 | 1,403 | 200 |

Labels are in YOLO format, and the classes are defined in [`dataset/Project.yaml`](dataset/Project.yaml). All invoices are synthetic, so results on real or scanned invoices may be lower.

## Project structure

```text
PDFLeser/
├── dataset/       Invoices, YOLO labels and Swiss invoice samples
├── Essentials/    Environment files and notes
├── output/        Training runs, OCR text and annotated images
├── References/    Reference images
├── src/           Source code
│   └── preproc/   Preprocessing for each model
└── templates/     50 HTML invoice templates
```

## Known limitations

- **Ensemble accuracy:** the ensemble has not been measured on the invoice dataset. The scores under [Results](#results) are for the fine-tuned YOLO11n alone.
- **Merged classes:** `ensemble.py` translates YOLO classes to the five PubLayNet classes so that boxes can be merged. Some detail is lost; for example, page headers, footers and captions all become "Text".
- **DETR:** the desktop viewer needs the DETR model in `Models/detr`, which is not in the release.

## Author

**Shrikar Nakhye**
Master's in Autonomous Systems, Hochschule Bonn-Rhein-Sieg
Bonn, Germany · [nakhyeshrikar@icloud.com](mailto:nakhyeshrikar@icloud.com)

## Acknowledgments

Inspired by [Navilan Solutions, Bonn](https://navilansolutions.de).
