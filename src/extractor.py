import os
import sys
import pytesseract
import cv2
from PIL import Image
from pdf2image import convert_from_path
import argparse

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def extract_text_from_image(img_path, lang='deu'):
    img = preprocess_image(img_path)
    return pytesseract.image_to_string(img, lang=lang)

def extract_text_from_pdf(pdf_path, lang='deu'):
    pages = convert_from_path(pdf_path, dpi=300)
    text = ""
    for i, page in enumerate(pages):
        temp_img_path = f'temp_page_{i}.jpg'
        page.save(temp_img_path, 'JPEG')
        text += extract_text_from_image(temp_img_path, lang=lang) + "\n"
        os.remove(temp_img_path)
    return text

def save_to_txt(text, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

def get_output_path(file_path):
    script_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = script_dir
    while os.path.basename(repo_root) != "Padh_Lo":
        parent = os.path.dirname(repo_root)
        if parent == repo_root:
            raise RuntimeError("Could not find Padh_Lo directory in path hierarchy")
        repo_root = parent
    output_dir = os.path.join(repo_root, "output")
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(file_path))[0]
    return os.path.join(output_dir, f"{base_name}.txt")

def main(file_path, lang):
    if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        text = extract_text_from_image(file_path, lang=lang)
    elif file_path.lower().endswith('.pdf'):
        text = extract_text_from_pdf(file_path, lang=lang)
    else:
        raise ValueError("Unsupported file format. Use PDF or image.")

    out_path = get_output_path(file_path)
    save_to_txt(text, out_path)
    print(f"[✅] Text saved to {out_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from an image or PDF using Tesseract OCR.")
    parser.add_argument("file_path", help="Path to the image or PDF file.")
    parser.add_argument("--lang", default="deu", help="OCR language code (default: 'deu').")
    args = parser.parse_args()

    main(args.file_path, args.lang)
