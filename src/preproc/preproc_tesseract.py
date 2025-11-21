import cv2
from PIL import Image


def preprocess_tesseract(img_path: str):
    """
    Performs preprocessing specific to Tesseract (pytesseract/OpenCV flow).

    Args:
        img_path: Path to the input image file.

    Returns:
        A tuple: (RGB NumPy array for Tesseract, PIL Image copy for drawing)
    """
    img_cv = cv2.imread(img_path)
    if img_cv is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    # Convert to RGB numpy array, required by pytesseract
    img_rgb_np = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

    # Create a PIL image copy from the numpy array for drawing/return
    img_out = Image.fromarray(img_rgb_np)

    return img_rgb_np, img_out
