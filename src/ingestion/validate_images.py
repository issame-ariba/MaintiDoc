import json
from pathlib import Path
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGES_DIR = PROJECT_ROOT / "data" / "images"
METADATA_FILE = IMAGES_DIR / "images_metadata.json"


def validate_images():
    metadata = json.loads(
        METADATA_FILE.read_text(encoding="utf-8")
    )

    print("=== VALIDATION DES IMAGES ===")

    valid_count = 0

    for item in metadata:
        image_path = IMAGES_DIR / item["filename"]

        if not image_path.exists():
            print(f"ERREUR : fichier absent - {item['filename']}")
            continue

        try:
            with Image.open(image_path) as image:
                image.verify()

            with Image.open(image_path) as image:
                width, height = image.size

            dimensions_ok = (
                width == item["width"]
                and height == item["height"]
            )

            if dimensions_ok:
                print(
                    f"OK : {item['filename']} "
                    f"| {width}x{height}"
                )
                valid_count += 1
            else:
                print(f"ERREUR : dimensions incorrectes - {item['filename']}")

        except Exception as error:
            print(f"ERREUR : {item['filename']} - {error}")

    print("\n=== RÉSULTAT ===")
    print(f"Images valides : {valid_count}/{len(metadata)}")


if __name__ == "__main__":
    validate_images()