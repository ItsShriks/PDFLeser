import random
from datetime import datetime, timedelta
from pathlib import Path
from weasyprint import HTML, CSS

# Paths
template_file = Path("invoice_A.html")
output_folder = Path(f"../dataset/{template_file.stem}")
output_folder.mkdir(parents=True, exist_ok=True)

# Sample data pools
companies = [
    {"name": "Meine Firma GmbH", "address": "Musterstraße 1", "zip_city": "12345 Musterstadt"},
    {"name": "Tech Solutions AG", "address": "Technikweg 7", "zip_city": "54321 Berlin"},
    {"name": "Design & Co", "address": "Kreativstraße 9", "zip_city": "10115 Hamburg"},
]

customers = [
    {"name": "Max Mustermann", "company": "Musterfirma AG", "email": "max@muster.de"},
    {"name": "Anna Beispiel", "company": "Beispiel GmbH", "email": "anna@beispiel.de"},
    {"name": "Peter Kunde", "company": "Kunde AG", "email": "peter@kunde.de"},
]

materials = [
    {"name": "Webseitengestaltung", "me": "Stk", "price_range": (200, 500)},
    {"name": "Hosting (3 Monate)", "me": "Pauschal", "price_range": (50, 100)},
    {"name": "Domain (1 Jahr)", "me": "Jahr", "price_range": (5, 20)},
    {"name": "SEO Optimierung", "me": "Stk", "price_range": (100, 300)},
    {"name": "Grafikdesign", "me": "Stk", "price_range": (150, 400)},
]

# Read HTML template
with open(template_file, "r", encoding="utf-8") as f:
    invoice_template = f.read()

# Generate multiple invoices
for i in range(1, 11):
    invoice_number = f"INV-{1000+i}"
    invoice_date = (datetime.today() - timedelta(days=random.randint(0, 30))).strftime("%d.%m.%Y")

    # Random company and customer
    company = random.choice(companies)
    customer = random.choice(customers)

    # Random contact info
    ust_id = f"DE{random.randint(100000000, 999999999)}"
    zeichen_nr = f"ZN-{random.randint(100,999)}"
    bearbeiter = random.choice(["Herr Müller", "Frau Schmidt", "Herr Meier"])
    telefon = f"+49 221 {random.randint(100000,999999)}"
    telefax = f"+49 221 {random.randint(100000,999999)}"
    lieferant_nr = f"L-{random.randint(10000,99999)}"
    lieferadresse = f"{random.randint(1,99)} Lieferstraße, {random.randint(10000,99999)} Stadt"
    rechnungsanschrift = f"{random.randint(1,99)} Rechnungsstraße, {random.randint(10000,99999)} Stadt"
    lieferbedingung = random.choice(["Frei Haus", "DDP", "EXW"])
    logo_url = "https://via.placeholder.com/150"

    # Random items (2–4 per invoice)
    selected_items = random.sample(materials, k=random.randint(2, 4))
    items_html = ""
    total = 0
    for pos, item in enumerate(selected_items, start=1):
        quantity = random.randint(1, 5)
        price = random.uniform(*item["price_range"])
        item_total = round(price * quantity, 2)
        total += item_total
        delivery_date = (datetime.today() + timedelta(days=random.randint(1, 20))).strftime("%d.%m.%Y")
        items_html += f"""
        <tr class="item">
            <td class="center">{pos}</td>
            <td>{item['name']}</td>
            <td class="center">{delivery_date}</td>
            <td class="center">{quantity}</td>
            <td class="center">{item['me']}</td>
            <td class="right">{price:.2f}</td>
            <td class="right">{item_total:.2f}</td>
            <td class="center">-</td>
        </tr>
        """

    # Fill HTML template
    html_content = invoice_template.format(
        invoice_number=invoice_number,
        date=invoice_date,
        items=items_html,
        total=f"{total:.2f}",
        company_name=company["name"],
        company_address=company["address"],
        company_zip_city=company["zip_city"],
        customer_name=customer["name"],
        customer_contact=customer["company"],
        customer_email=customer["email"],
        ust_id=ust_id,
        zeichen_nr=zeichen_nr,
        bearbeiter=bearbeiter,
        telefon=telefon,
        telefax=telefax,
        lieferant_nr=lieferant_nr,
        lieferadresse=lieferadresse,
        rechnungsanschrift=rechnungsanschrift,
        lieferbedingung=lieferbedingung,
        logo_url=logo_url
    )

    # Save PDF
    pdf_file = output_folder / f"invoice_{i}.pdf"
    HTML(string=html_content).write_pdf(pdf_file, stylesheets=[CSS(string='@page { size: A4; margin: 20mm }')])

print("10 randomized PDF invoices generated!")
