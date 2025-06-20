import os
import sys
from doctr.models import ocr_predictor
from doctr.io import DocumentFile

def extract_text_from_pdf(pdf_path, output_dir="../output"):
    # Load OCR model
    model = ocr_predictor(pretrained=True)

    # Load PDF and convert to images
    doc = DocumentFile.from_pdf(pdf_path)

    # Generate output filename
    base_name = os.path.splitext(os.path.basename(pdf_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}.txt")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Perform OCR
    result = model(doc)

    # Write results to file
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
