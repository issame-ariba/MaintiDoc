
import pdfplumber

PDF_PATH = "data/pdf/archive/attention_is_all_you_need.pdf"

# Positions horizontales approximatives des colonnes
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

with pdfplumber.open(PDF_PATH) as pdf:
    page = pdf.pages[8]

    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3
    )

    # On conserve uniquement la zone du tableau
    words = [
        word for word in words
        if 145 <= word["top"] <= 390
    ]

    # Regroupement des mots par hauteur
    rows = {}

    for word in words:
        y = round(word["top"], 1)
        rows.setdefault(y, []).append(word)

    print("=== TABLEAU 3 : EXTRACTION PAR COLONNES ===")

    for y, row_words in sorted(rows.items()):
        values = {}

        for column, (xmin, xmax) in COLUMNS.items():
            selected = [
                word["text"]
                for word in row_words
                if xmin <= (word["x0"] + word["x1"]) / 2 < xmax
            ]

            values[column] = " ".join(selected)

        print(f"\nLigne y={y}:")
        for column, value in values.items():
            if value:
                print(f"  {column}: {value}")
