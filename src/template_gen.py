import os
import random
from datetime import datetime, timedelta
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle

# ==============================
# Constants
# ==============================
A4_WIDTH_PX = 2480
A4_HEIGHT_PX = 3508
DPI = 300
PIXEL_TO_PT = 72 / DPI
DEFAULT_FONT_SIZE = 48

OUTPUT_DIR = "../output/client_A"
os.makedirs(OUTPUT_DIR, exist_ok=True)

NAMES = ["Max Mustermann", "Anna Schmidt", "Peter Müller", "Max Müller"]
STREETS = ["Oppelner Str. 47, 53119 Bonn, Germany", "Am Wichelshof 32, 53111 Bonn, Germany", "Römerstr. 3, 53113 Bonn"]
DELIVERY_CONDITIONS = ["frei Haus", "Abholung", "Lieferung gegen Rechnung"]

# ==============================
# Random Value Generator
# ==============================
def random_value(field_name):
    if field_name == "Bestellnummer":
        return f"BN-{random.randint(1000, 9999)}"
    elif "Umsatzsteuer-Identifikationsnummer" in field_name:
        return f"DE{random.randint(100000000, 999999999)}"
    elif field_name == "Zeichen Nr.":
        return f"ZN-{random.randint(100,999)}"
    elif field_name == "Bearbeiter":
        return random.choice(NAMES)
    elif field_name in ["Telefon", "Telefax"]:
        return f"+49-{random.randint(160,179)}-{random.randint(1000000,9999999)}"
    elif field_name == "Lieferantennr":
        return f"LNR-{random.randint(1000,9999)}"
    elif field_name == "Datum":
        start_date = datetime.today() - timedelta(days=365)
        random_date = start_date + timedelta(days=random.randint(0, 365))
        return random_date.strftime("%d.%m.%Y")
    elif field_name == "Anlieferadresse":
        return random.choice(STREETS)
    elif field_name == "Rechnungsanschrift":
        return random.choice(STREETS)
    elif field_name == "Lieferbedingung":
        return random.choice(DELIVERY_CONDITIONS)
    elif field_name == "Gesamtnettowert ohne Mwst EUR":
        return f"{random.randint(1000,10000):,}.{random.randint(0,99):02d} EUR"
    else:
        return "________"

# ==============================
# Field definitions with adjusted y values
# ==============================
FIELDS = [
    {"name": "Bestellnummer", "x": 1100, "y": 100, "font_style": "bold"},
    {"name": "Datum", "x": 100, "y": 200, "font_style": "italic"},
    {"name": "Umsatzsteuer-Identifikationsnummer (Ust-IdNr.)", "x": 1100, "y": 300},
    {"name": "Zeichen Nr.", "x": 100, "y": 400},
    {"name": "Bearbeiter", "x": 100, "y": 500},
    {"name": "Telefon", "x": 100, "y": 600},
    {"name": "Telefax", "x": 100, "y": 700},
    {"name": "Lieferantennr", "x": 100, "y": 800},
    {"name": "Anlieferadresse", "x": 100, "y": 900},
    {"name": "Rechnungsanschrift", "x": 100, "y": 1000},
    {"name": "Lieferbedingung", "x": 100, "y": 1100},
    {"name": "Gesamtnettowert ohne Mwst EUR", "x": 100, "y": 1200, "font_style": "bold"}
]
# ==============================
# Table Data
# ==============================
TABLE_DATA = [
    ["Pos.", "Artikelnummer", "Beschreibung", "Menge", "Preis", "Gesamt"],
]
# Generate random 5 rows
for i in range(5):
    TABLE_DATA.append([
        str(i+1),
        f"ART-{random.randint(1000,9999)}",
        f"Artikelbeschreibung {i+1}",
        str(random.randint(1,20)),
        f"{random.randint(10,200)} EUR",
        f"{random.randint(100,2000)} EUR"
    ])

# ==============================
# PDF Generation
# ==============================
def create_pdf(filename="fields_with_table.pdf"):
    filepath = os.path.join(OUTPUT_DIR, filename)
    width_pt = A4_WIDTH_PX * PIXEL_TO_PT
    height_pt = A4_HEIGHT_PX * PIXEL_TO_PT

    c = canvas.Canvas(filepath, pagesize=(width_pt, height_pt))

    # Draw fields
    for field in FIELDS:
        value = random_value(field["name"])
        font_size_px = field.get("font_size", DEFAULT_FONT_SIZE)
        font_size_pt = font_size_px * PIXEL_TO_PT
        font_style = field.get("font_style")

        if font_style == "bold":
            c.setFont("Helvetica-Bold", font_size_pt)
        elif font_style == "italic":
            c.setFont("Helvetica-Oblique", font_size_pt)
        else:
            c.setFont("Helvetica", font_size_pt)

        x_pt = field["x"] * PIXEL_TO_PT
        y_pt = height_pt - field["y"] * PIXEL_TO_PT
        c.drawString(x_pt, y_pt, f"{field['name']}: {value}")

    # Draw Table below fields
    table_x = 100 * PIXEL_TO_PT
    table_y = (FIELDS[-1]["y"] - 400) * PIXEL_TO_PT  # manual offset below last field
    table_width = width_pt - 200 * PIXEL_TO_PT

    table = Table(TABLE_DATA, colWidths=[table_width*0.08, table_width*0.2, table_width*0.35, table_width*0.1, table_width*0.1, table_width*0.17])
    style = TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
        ('TEXTCOLOR',(0,0),(-1,0),colors.black),
        ('GRID', (0,0), (-1,-1), 1, colors.black),
        ('FONTNAME', (0,0), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,0), (-1,-1), 12),
        ('ALIGN',(0,0),(-1,-1),'CENTER'),
    ])
    table.setStyle(style)

    table.wrapOn(c, table_width, height_pt)
    table.drawOn(c, table_x, table_y)

    c.save()
    print(f"PDF saved at {filepath}")

# ==============================
# Main
# ==============================
if __name__ == "__main__":
    for i in range(1, 11):  # Generate 10 files
        filename = f"Invoice_{i}.pdf"
        create_pdf(filename)
