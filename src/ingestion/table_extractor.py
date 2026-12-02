
import csv
import json
from pathlib import Path

import pdfplumber


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = PROJECT_ROOT / "data/pdf/attention_is_all_you_need.pdf"
OUTPUT_DIR = PROJECT_ROOT / "data/tables"

# Positions horizontales des colonnes
COLUMNS = {
    "N": (140, 160),
    "d_model": (160, 195),
    "d_ff": (195, 230),
    "h": (230, 255),
    "d_k": (255, 280),
    "d_v": (280, 305),
    "P_drop": (305, 340),
    "epsilon_ls": (340, 365),
    "train_steps": (365, 400),
    "PPL": (400, 430),
    "BLEU": (430, 470),
    "params_millions": (470, 510),
}


def get_group(y):
    if 160 <= y <= 205:
        return "A"
    if 206 <= y <= 230:
        return "B"
    if 231 <= y <= 305:
        return "C"
    if 306 <= y <= 355:
        return "D"
    if 356 <= y <= 365:
        return "E"
    return None


def extract_table():
    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    extracted_rows = []

    with pdfplumber.open(PDF_PATH) as pdf:
        page = pdf.pages[8]

        words = page.extract_words(
            x_tolerance=2,
            y_tolerance=3
        )

        words = [
            word for word in words
            if 145 <= word["top"] <= 390
        ]

        # Regroupement des mots par ligne
        rows = []

        for word in sorted(words, key=lambda w: w["top"]):
            if (
                not rows
                or word["top"] - rows[-1]["y"] > 2
            ):
                rows.append({
                    "y": word["top"],
                    "words": [word]
                })
            else:
                rows[-1]["words"].append(word)

        for row in rows:
            y = row["y"]
            row_words = row["words"]

            values = {
                column: None
                for column in COLUMNS
            }

            # Nom éventuel de la configuration
            label = " ".join(
                w["text"]
                for w in row_words
                if w["x0"] < 140
            )

            # Extraction des colonnes numériques
            for column, (xmin, xmax) in COLUMNS.items():
                selected = [
                    w["text"]
                    for w in row_words
                    if xmin <= (
                        (w["x0"] + w["x1"]) / 2
                    ) < xmax
                ]

                if selected:
                    values[column] = " ".join(selected)

            # Description spéciale de la variante E
            description = None

            if 356 <= y <= 365:
                description_words = [
                    w["text"]
                    for w in row_words
                    if 140 <= w["x0"] < 400
                ]
                description = " ".join(description_words)

            # Éviter les lignes sans données
            has_values = any(
                value is not None
                for value in values.values()
            )

            if not has_values:
                continue

            if label.strip() == "base":
                group = "base"
            elif label.strip() == "big":
                group = "big"
            else:
                group = get_group(y)

            if group is None:
                continue

            extracted_rows.append({
                "group": group,
                "label": label or None,
                "description": description,
                "y_coordinate": round(y, 2),
                **values
            })

    # Export JSON
    json_path = OUTPUT_DIR / "table_3.json"

    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(
            extracted_rows,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Export CSV
    csv_path = OUTPUT_DIR / "table_3.csv"

    fieldnames = [
        "group",
        "label",
        "description",
        "y_coordinate",
        *COLUMNS.keys()
    ]

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )
        writer.writeheader()
        writer.writerows(extracted_rows)

    print("Extraction terminée.")
    print("Nombre de lignes :", len(extracted_rows))
    print("JSON :", json_path)
    print("CSV :", csv_path)

    for row in extracted_rows:
        print(
            f"Groupe {row['group']} | "
            f"Y={row['y_coordinate']} | "
            f"PPL={row['PPL']} | "
            f"BLEU={row['BLEU']}"
        )


if __name__ == "__main__":
    extract_table()
