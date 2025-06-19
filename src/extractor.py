import os
import sys
import pytesseract
import cv2
from PIL import Image
from pdf2image import convert_from_path

def preprocess_image(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

def extract_text_from_image(img_path):
    img = preprocess_image(img_path)
    return pytesseract.image_to_string(img, lang='deu')

def extract_text_from_pdf(pdf_path):
    pages = convert_from_path(pdf_path, dpi=300)
    text = ""
    for i, page in enumerate(pages):
        temp_img_path = f'temp_page_{i}.jpg'
        page.save(temp_img_path, 'JPEG')
        text += extract_text_from_image(temp_img_path) + "\n"
        os.remove(temp_img_path)
    return text

def save_to_txt(text, output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(text)

def main(file_path):
    if file_path.lower().endswith(('.png', '.jpg', '.jpeg')):
        text = extract_text_from_image(file_path)
    elif file_path.lower().endswith('.pdf'):
        text = extract_text_from_pdf(file_path)
    else:
        raise ValueError("Unsupported file format. Use PDF or image.")

    # Get the absolute path to this script
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Go up to repo root folder "Padh_Lo" assuming script is inside Padh_Lo or its subfolder
    repo_root = script_dir
    while os.path.basename(repo_root) != "Padh_Lo":
        parent = os.path.dirname(repo_root)
        if parent == repo_root:  # reached root of filesystem without finding Padh_Lo
            raise RuntimeError("Could not find Padh_Lo directory in path hierarchy")
        repo_root = parent

    output_dir = os.path.join(repo_root, "output")
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(output_dir, f"{base_name}.txt")

    save_to_txt(text, out_path)
    print(f"[✓] Text extracted and saved to {out_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python ocr_extractor.py <path_to_image_or_pdf>")
    else:
        main(sys.argv[1])
