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

Generate 10 invoices per template from a folder
```bash
python src/generate_invoices.py --template_folder templates --output_base_folder dataset --num_invoices 10
```
Save in a zip file
```bash
python src/invoice_html_gen.py --template_folder templates --output_base_folder dataset --num_invoices 10 --zip_output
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
cd src/
python train_yolo.py
```

4. Inference Script in Progress 🚧

---

## 👨‍💻 Author

Shrikar Nakhye

Masters in Autonomous Systems, Hochschule Bonn-Rhein-Sieg

📧 nakhyeshrikar@icloud.com

📍 Bonn, Germany

## 🙏 Acknowledgment
Inspired by [Navilan Solutions, Bonn](https://navilansolutions.de)
