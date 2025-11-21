import cv2
import pytesseract

# Load image
image_path = "/Users/shrikar/layoutdetectiontest/dataset/swiss/README.jpeg"
img = cv2.imread(image_path)

# Convert to RGB (Tesseract expects RGB)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Use Tesseract to get layout info as TSV
custom_config = r"--psm 1 -c tessedit_create_tsv=1"
data = pytesseract.image_to_data(
    img_rgb, output_type=pytesseract.Output.DICT, config=custom_config
)

# Print bounding boxes for blocks
n_boxes = len(data["level"])
for i in range(n_boxes):
    # level 1 = page, 2 = block, 3 = paragraph, 4 = line, 5 = word
    if data["level"][i] == 2:  # 2 = block level
        (x, y, w, h) = (
            data["left"][i],
            data["top"][i],
            data["width"][i],
            data["height"][i],
        )
        print(f"Block {i}: x={x}, y={y}, w={w}, h={h}")
        # Draw rectangle on image
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

# Show image with blocks
cv2.imshow("Layout Detection", img)
cv2.waitKey(0)
cv2.destroyAllWindows()
