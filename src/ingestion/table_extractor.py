
import csv
import json
from pathlib import Path

import pdfplumber


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PDF_PATH = PROJECT_ROOT / "data/pdf/archive/attention_is_all_you_need.pdf"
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


def extract_table_2():
    """Extraire proprement le Tableau 2 (scores BLEU et coût d'entraînement, page 8)."""
    if not PDF_PATH.exists():
        raise FileNotFoundError(PDF_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with pdfplumber.open(PDF_PATH) as pdf:
        page = pdf.pages[7]
        words = [
            w for w in page.extract_words(x_tolerance=2, y_tolerance=3)
            if 122 <= w["top"] <= 240
        ]

    rows = []
    for w in sorted(words, key=lambda x: x["top"]):
        if not rows or abs(w["top"] - rows[-1]["y"]) > 4.0:
            rows.append({"y": w["top"], "words": [w]})
        else:
            rows[-1]["words"].append(w)

    def _fmt_flops(tokens: list[str]) -> str | None:
        if not tokens:
            return None
        joined = " ".join(tokens).replace("1018", "10^18").replace("1019", "10^19")
        joined = joined.replace("1020", "10^20").replace("1021", "10^21")
        return joined

    extracted = []
    for r in rows:
        ws = sorted(r["words"], key=lambda x: x["x0"])
        model = " ".join(w["text"] for w in ws if w["x0"] < 280).strip()
        bleu_en_de = " ".join(w["text"] for w in ws if 285 <= w["x0"] < 325).strip() or None
        bleu_en_fr = " ".join(w["text"] for w in ws if 325 <= w["x0"] < 375).strip() or None
        flops_en_de = _fmt_flops([w["text"] for w in ws if 375 <= w["x0"] < 428])
        flops_en_fr = _fmt_flops([w["text"] for w in ws if 428 <= w["x0"] < 480])

        # Sur les deux dernières lignes du Tableau 2, le coût FLOPs est centré (x0 ~ 407..430)
        training_cost = None
        if model.startswith("Transformer"):
            training_cost = _fmt_flops([w["text"] for w in ws if 380 <= w["x0"] < 475])
            flops_en_de = None
            flops_en_fr = None

        if model:
            row_dict = {
                "model": model,
                "BLEU_EN_DE": bleu_en_de,
                "BLEU_EN_FR": bleu_en_fr,
                "Training_Cost_FLOPs_EN_DE": flops_en_de,
                "Training_Cost_FLOPs_EN_FR": flops_en_fr,
            }
            if training_cost is not None:
                row_dict["Training_Cost_FLOPs"] = training_cost
            extracted.append(row_dict)

    json_path = OUTPUT_DIR / "table_2.json"
    json_path.write_text(json.dumps(extracted, indent=4, ensure_ascii=False), encoding="utf-8")
    return extracted


if __name__ == "__main__":
    extract_table_2()
    extract_table()
