
from pathlib import Path
import pymupdf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "data/pdf/archive/attention_is_all_you_need.pdf"

with pymupdf.open(PDF_PATH) as pdf:
    print("Nombre de pages :", len(pdf))
    print("\n=== INVENTAIRE DES IMAGES ===")

    total = 0
    seen_xrefs = set()

    for page_number, page in enumerate(pdf, start=1):
        images = page.get_images(full=True)

        if images:
            print(f"\nPage {page_number} : {len(images)} image(s)")

        for image_info in images:
            xref = image_info[0]

            if xref in seen_xrefs:
                continue

            seen_xrefs.add(xref)

            image_data = pdf.extract_image(xref)

            print(
                f"  XREF={xref} | "
                f"{image_data['width']}x{image_data['height']} | "
                f"Format={image_data['ext']} | "
                f"Taille={len(image_data['image'])} octets"
            )

            total += 1

    print("\n=== RÉSUMÉ ===")
    print("Images uniques :", total)
