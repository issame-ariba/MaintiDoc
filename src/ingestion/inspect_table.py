
import pdfplumber

pdf_path = "data/pdf/archive/attention_is_all_you_need.pdf"

with pdfplumber.open(pdf_path) as pdf:
    page = pdf.pages[8]

    print("Dimensions :", page.width, "x", page.height)
    print("\nMots détectés dans la zone du tableau :\n")

    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3
    )

    for word in words:
        if 100 < word["top"] < 450:
            print(
                f"x0={word['x0']:.1f}, "
                f"x1={word['x1']:.1f}, "
                f"top={word['top']:.1f} : "
                f"{word['text']}"
            )
