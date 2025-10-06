# EasyOCR Recognition Model Documentation

## 1. Recognition Accuracy

The OCR system implemented in this script uses **EasyOCR**, a deep learning-based optical character recognition library.

- **Model**: The recognition model used depends on the specified language(s) (e.g., German `"de"`, English `"en"`).
- **Expected Accuracy**:
  - On clean printed text, EasyOCR recognition accuracy typically ranges **85–95%**.
  - For handwritten, noisy, or low-contrast text, accuracy can drop to **60–80%**.
- **Confidence Scores**: Each detected text box comes with a confidence score (`conf`) between 0 and 1. These scores can help filter out low-confidence results.

**Note:** Accuracy is highly dependent on input image quality, preprocessing, and text orientation.

---

## 2. Preprocessing Techniques

To improve OCR accuracy, the script provides several preprocessing steps:

### Image Compression
- **Function:** `compress_image(input_path, compressed_path, max_dpi=72, scale_factor=0.6)`
- **Purpose:** Reduces image size for faster processing while maintaining reasonable quality.
- **Effect:** Slightly lower resolution may reduce OCR accuracy on very small text, but improves speed.

### OTSU Thresholding
- **Function:** `apply_otsu_threshold(image_path, otsu_path)`
- **Purpose:** Converts grayscale images to binary using OTSU’s method, enhancing contrast between text and background.
- **Effect:** Improves recognition on scanned or low-contrast images.

### Bounding Box Visualization
- **Function:** `draw_bboxes(image_path, result, output_path)`
- **Purpose:** Provides visual confirmation of detected text areas and their confidence scores.
- **Effect:** Useful for debugging and validating preprocessing effectiveness.

**Recommended Preprocessing Workflow:**
1. Convert image to grayscale.
2. Apply OTSU thresholding if text contrast is low.
3. Optionally compress or resize large images.
4. Pass the processed image to the OCR reader.

---

## 3. Postprocessing Techniques

Postprocessing can further improve result quality:

- **Confidence Thresholding:** Filter out text boxes with confidence below a threshold (e.g., `conf < 0.5`).
- **Text Cleanup:** Remove unwanted characters or whitespace using regex or string methods.
- **Language-Specific Dictionaries:** Validate recognized words against known vocabulary for error correction.
- **Merging Text Boxes:** Combine adjacent bounding boxes to reconstruct multi-line text correctly.

---

## 4. Impact of Image Size and Resolution

- **High Resolution:**
  - **Pros:** Small text is better resolved.
  - **Cons:** Increases processing time and memory usage.

- **Low Resolution:**
  - **Pros:** Faster processing.
  - **Cons:** Small text may be missed, reducing recognition accuracy.

**Rule of Thumb:**
Maintain a **DPI of at least 150–300** for scanned documents or images containing small text. Compression should not reduce text below **10–12 pixels in height** for reliable OCR.

Scaling factors in `compress_image` should be chosen carefully to balance speed vs. accuracy.

---

## 5. Network Safety

- The script monitors network activity during OCR using `psutil`.
- Observations indicate **no network connections** are initiated during OCR, ensuring offline safety.
- Model downloads occur only on first run, or can be handled manually by placing models in the local directory (`~/.EasyOCR/model/`) with `download_enabled=False`.

---

## 6. Recommendations for Improved Accuracy

| Step             | Action                                                                 |
|-----------------|------------------------------------------------------------------------|
| Preprocessing    | Use OTSU thresholding, resize large images without reducing text clarity. |
| Model Selection  | Ensure the correct language model is loaded. For mixed-language documents, include all relevant languages. |
| Postprocessing   | Filter by confidence, clean text using regex, apply dictionaries or spellcheck. |
| Image Capture    | Ensure proper lighting, minimal noise, straight alignment, sufficient resolution. |

---

## Summary

This OCR pipeline is **robust and offline-ready**, providing visual bounding boxes, configurable preprocessing, and network monitoring. Accuracy is highly dependent on image quality and preprocessing steps, and can be further enhanced using postprocessing techniques like confidence filtering and text cleanup. Proper resolution and contrast are crucial for optimal performance.
