
import json
from pathlib import Path

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PDF_PATH = PROJECT_ROOT / "data/pdf/archive/attention_is_all_you_need.pdf"
OUTPUT_DIR = PROJECT_ROOT / "data/images"


def extract_images():
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"PDF introuvable : {PDF_PATH}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metadata = []
    seen_xrefs = set()

    with pymupdf.open(PDF_PATH) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            for image_info in page.get_images(full=True):
                xref = image_info[0]

                if xref in seen_xrefs:
                    continue

                seen_xrefs.add(xref)

                image_data = pdf.extract_image(xref)

                extension = image_data["ext"]
                filename = f"page_{page_number:03d}_image_{xref}.{extension}"
                image_path = OUTPUT_DIR / filename

                image_path.write_bytes(image_data["image"])

                rectangles = page.get_image_rects(xref)

                metadata.append({
                    "filename": filename,
                    "path": f"data/images/{filename}",
                    "page": page_number,
                    "xref": xref,
                    "width": image_data["width"],
                    "height": image_data["height"],
                    "format": extension,
                    "size_bytes": len(image_data["image"]),
                    "locations": [
                        {
                            "x0": round(rect.x0, 2),
                            "y0": round(rect.y0, 2),
                            "x1": round(rect.x1, 2),
                            "y1": round(rect.y1, 2),
                        }
                        for rect in rectangles
                    ],
                })

    metadata_path = OUTPUT_DIR / "images_metadata.json"

    metadata_path.write_text(
        json.dumps(metadata, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )

    print("Extraction des images terminée.")
    print("Nombre d'images :", len(metadata))
    print("Dossier :", OUTPUT_DIR)
    print("Métadonnées :", metadata_path)

    for image in metadata:
        print(
            f"Page {image['page']} | "
            f"{image['filename']} | "
            f"{image['width']}x{image['height']}"
        )


if __name__ == "__main__":
    extract_images()
