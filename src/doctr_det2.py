# Full DocTR Layout Detection Script (Blocks Only)

import matplotlib.pyplot as plt
from doctr.io import DocumentFile
from doctr.models import detection_predictor
from doctr.utils.visualization import visualize_page

# -----------------------------
# 1. Load the document image
# -----------------------------
# Replace 'your_image.jpg' with your actual image file path
image_path = "/Users/shrikar/layoutdetectiontest/dataset/swiss/README.jpeg"
doc = DocumentFile.from_images(image_path)

# -----------------------------
# 2. Initialize detection-only model
# -----------------------------
predictor = detection_predictor(pretrained=True)

# -----------------------------
# 3. Run layout detection
# -----------------------------
layout_result = predictor(doc)

# -----------------------------
# 4. Print detected blocks
# -----------------------------
for page_idx, page in enumerate(layout_result.pages):
    print(f"Page {page_idx + 1}:")
    for block_idx, block in enumerate(page.blocks):
        print(f"  Block {block_idx + 1}: Bounding box: {block.geometry}")

# -----------------------------
# 5. Visualize detected layout
# -----------------------------
for page_idx, page in enumerate(layout_result.pages):
    fig = plt.figure(figsize=(10, 12))
    visualize_page(page, ax=fig.gca())
    plt.title(f"Layout Detection - Page {page_idx + 1}")
    plt.show()
