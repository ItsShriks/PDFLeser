import os
from reportlab.pdfgen import canvas
from reportlab.lib.colors import lightgrey

# A4 at 300 DPI
A4_WIDTH_PX = 2480
A4_HEIGHT_PX = 3508
DPI = 300

PIXEL_TO_PT = 72 / DPI  # pixels to points

OUTPUT_DIR = "../output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

width_pt = A4_WIDTH_PX * PIXEL_TO_PT
height_pt = A4_HEIGHT_PX * PIXEL_TO_PT

GRID_SPACING = 200  # spacing in pixels

def create_grid_pdf(filename="grid_reference.pdf"):
    c = canvas.Canvas(os.path.join(OUTPUT_DIR, filename), pagesize=(width_pt, height_pt))

    # Draw horizontal lines and Y labels
    for y_px in range(0, A4_HEIGHT_PX + 1, GRID_SPACING):
        y_pt = height_pt - y_px * PIXEL_TO_PT
        c.setStrokeColor(lightgrey)
        c.setLineWidth(0.5)
        c.line(0, y_pt, width_pt, y_pt)
        c.setFillColorRGB(0,0,0)
        c.setFont("Helvetica", 10)
        c.drawString(5, y_pt - 10, f"Y={y_px}")

    # Draw vertical lines and X labels
    for x_px in range(0, A4_WIDTH_PX + 1, GRID_SPACING):
        x_pt = x_px * PIXEL_TO_PT
        c.setStrokeColor(lightgrey)
        c.setLineWidth(0.5)
        c.line(x_pt, 0, x_pt, height_pt)
        c.setFillColorRGB(0,0,0)
        c.setFont("Helvetica", 10)
        c.drawString(x_pt + 2, height_pt - 15, f"X={x_px}")

    c.save()
    print(f"Grid PDF saved at {os.path.join(OUTPUT_DIR, filename)}")

if __name__ == "__main__":
    create_grid_pdf()
