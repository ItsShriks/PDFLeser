import os
import sys
import torch
from doctr.models import ocr_predictor
from doctr.io import DocumentFile

MODEL_PATH = "../models/fast_base.pt"

def extract_text_from_pdf(pdf_path, output_dir="../output", model_path=MODEL_PATH):
    model = ocr_predictor(pretrained=False)
    model.load_state_dict(torch.load(model_path))

    doc = DocumentFile.from_pdf(pdf_path)
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_path = os.path.join(output_dir, f"doctr_{base_name}.txt")
    os.makedirs(output_dir, exist_ok=True)

    result = model(doc)

    with open(output_path, "w", encoding="utf-8") as f:
        for i, page in enumerate(result.pages):
            f.write(f"\n--- Page {i+1} ---\n")
            for block in page.blocks:
                for line in block.lines:
                    line_text = " ".join(word.value for word in line.words)
                    f.write(line_text + "\n")

    print(f"✅ Text extracted and saved to {output_path}")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("❌ Usage: python script.py <path_to_pdf>")
        sys.exit(1)

    input_pdf_path = sys.argv[1]
    extract_text_from_pdf(input_pdf_path)
