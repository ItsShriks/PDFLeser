# Padh_Lo
🚧 _This project is currently under active development._

## Dummy Invoice Generation

Python script designed to **automatically generate PDF/.png invoices** from HTML templates. It allows you to create multiple invoices with randomized data for companies, customers, and materials, which is useful for testing, demos, or generating sample datasets.

### Dependencies

**Using conda:**
```bash
conda env create -f Essentials/environment.yml
conda activate padh_lo_env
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

## 👨‍💻 Author

Shrikar Nakhye

Masters in Autonomous Systems, Hochschule Bonn-Rhein-Sieg

📧 nakhyeshrikar@icloud.com

📍 Bonn, Germany

## 🙏 Acknowledgment
Inspired by [Navilan Solutions, Bonn](https://navilansolutions.de)
