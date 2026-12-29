import argparse
import random
from datetime import datetime, timedelta
from pathlib import Path

from pdf2image import convert_from_bytes
from weasyprint import CSS, HTML

from companies import companies
from customers import customers
from logos import logos
from materials import materials

# --- Argument parsing ---
parser = argparse.ArgumentParser(
    description="Generate PDF invoices (or images) from HTML templates",
    formatter_class=argparse.ArgumentDefaultsHelpFormatter,
)
parser.add_argument(
    "--template_folder", type=str, help="Folder containing HTML templates"
)
parser.add_argument(
    "--output_base_folder",
    type=str,
    default="dataset/",
    help="Folder to save generated files",
)
parser.add_argument(
    "--num_invoices",
    type=int,
    default=10,
    help="Number of invoices to generate per template",
)
parser.add_argument(
    "--single_template_file",
    type=str,
    help="Single HTML template file to use (ignores template_folder if provided)",
)
parser.add_argument(
    "--zip_output",
    action="store_true",
    help="Zip all generated PDFs into a single file",
)
parser.add_argument(
    "--generate_images", action="store_true", help="Generate images instead of PDFs"
)
parser.add_argument(
    "--flat_output",
    action="store_true",
    help="Save all invoices in a single folder instead of per-template subfolders",
)

args = parser.parse_args()

# --- Determine templates ---
if args.single_template_file:
    single_template_file = Path(args.single_template_file)
    html_files = [single_template_file]
else:
    if not args.template_folder:
        raise ValueError(
            "Either --template_folder or --single_template_file must be provided."
        )
    template_folder = Path(args.template_folder)
    html_files = list(template_folder.glob("*.html"))

# --- Output folder ---
output_base_folder = Path(args.output_base_folder)
output_base_folder.mkdir(parents=True, exist_ok=True)

# --- Invoice generation ---
total_generated = 0

for template_file in html_files:
    print(f"Processing template: '{template_file.name}'")

    # Decide where to save
    if args.flat_output:
        output_folder = output_base_folder
    else:
        output_folder = output_base_folder / template_file.stem
        output_folder.mkdir(parents=True, exist_ok=True)

    with open(template_file, "r", encoding="utf-8") as f:
        invoice_template = f.read()

    for _ in range(1, args.num_invoices + 1):
        invoice_number = f"INV-{1000 + total_generated + 1}"
        invoice_date = (
            datetime.today() - timedelta(days=random.randint(0, 30))
        ).strftime("%d.%m.%Y")

        company = random.choice(companies)
        customer = random.choice(customers)

        ust_id = f"DE{random.randint(100000000, 999999999)}"
        zeichen_nr = f"ZN-{random.randint(100, 999)}"
        bearbeiter = random.choice(["Herr Müller", "Frau Schmidt", "Herr Meier"])
        telefon = f"+49 221 {random.randint(100000, 999999)}"
        telefax = f"+49 221 {random.randint(100000, 999999)}"
        lieferant_nr = f"L-{random.randint(10000, 99999)}"
        lieferadresse = f"{random.randint(1, 99)} Lieferstraße, {random.randint(10000, 99999)} Stadt"
        rechnungsanschrift = f"{random.randint(1, 99)} Rechnungsstraße, {random.randint(10000, 99999)} Stadt"
        lieferbedingung = random.choice(["Frei Haus", "DDP", "EXW"])
        logo_url = random.choice(logos)

        selected_items = random.sample(materials, k=random.randint(2, 4))
        items_html = ""
        total = 0
        for pos, item in enumerate(selected_items, start=1):
            quantity = random.randint(1, 5)
            price = random.uniform(*item["price_range"])
            item_total = round(price * quantity, 2)
            total += item_total
            delivery_date = (
                datetime.today() + timedelta(days=random.randint(1, 20))
            ).strftime("%d.%m.%Y")
            items_html += f"""
            <tr class="item">
                <td class="center">{pos}</td>
                <td>{item["name"]}</td>
                <td class="center">{delivery_date}</td>
                <td class="center">{quantity}</td>
                <td class="center">{item["me"]}</td>
                <td class="right">{price:.2f}</td>
                <td class="right">{item_total:.2f}</td>
                <td class="center">-</td>
            </tr>
            """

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
            logo_url=logo_url,
        )

        # Continuous numbering across all templates
        file_index = total_generated + 1

        if args.generate_images:
            # Render PDF in memory, then convert to image(s)
            pdf_bytes = HTML(string=html_content).write_pdf(
                stylesheets=[CSS(string="@page { size: A4; margin: 20mm }")]
            )
            images = convert_from_bytes(pdf_bytes, dpi=150)
            for page_num, img in enumerate(images, start=1):
                # img_file = output_folder / f"invoice_{file_index}.png"
                img_file = (
                    output_folder / f"{template_file.stem}_invoice_{file_index}.png"
                )
                img.save(img_file, "PNG")
        else:
            # Generate normal PDF
            # pdf_file = output_folder / f"invoice_{file_index}.pdf"
            pdf_file = output_folder / f"{template_file.stem}_invoice_{file_index}.pdf"
            HTML(string=html_content).write_pdf(
                pdf_file, stylesheets=[CSS(string="@page { size: A4; margin: 20mm }")]
            )

        total_generated += 1

    print(f"{args.num_invoices} invoices generated for template '{template_file.name}'")

print(f"\nTotal invoices generated across all templates: {total_generated}")

if args.zip_output and not args.generate_images:
    import zipfile

    zip_file_path = output_base_folder / "invoices.zip"
    with zipfile.ZipFile(zip_file_path, "w", zipfile.ZIP_DEFLATED) as zipf:
        for pdf_path in output_base_folder.rglob("*.pdf"):
            zipf.write(pdf_path, pdf_path.relative_to(output_base_folder))
    print(f"All PDFs have been zipped into '{zip_file_path.resolve()}'")
