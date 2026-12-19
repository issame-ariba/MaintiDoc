import hashlib

import pymupdf

from src.corpus import corpus_pdf_path, load_active_documents


def test_manifest_contains_only_verified_unique_maintenance_pdfs():
    documents = load_active_documents()
    assert 0 < len(documents) <= 3

    digests = set()
    filenames = set()
    for entry in documents:
        pdf_path = corpus_pdf_path(entry)
        digest = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        assert digest not in digests
        assert entry["filename"] not in filenames
        assert entry["verification_status"] == "verified"
        assert entry["manufacturer"]
        assert entry["source_url"].startswith("https://")
        with pymupdf.open(pdf_path) as pdf:
            assert len(pdf) == entry["page_count"]
            assert len(pdf) > 1
        digests.add(digest)
        filenames.add(entry["filename"])

    assert "attention_is_all_you_need.pdf" not in filenames


def test_verified_manuals_cover_compressors_and_bearing_maintenance():
    documents = load_active_documents()
    families = {entry["equipment_family"] for entry in documents}
    assert "compressors" in families
    assert "bearings" in families

    text_by_manufacturer = {}
    for entry in documents:
        with pymupdf.open(corpus_pdf_path(entry)) as pdf:
            text_by_manufacturer[entry["manufacturer"]] = "\n".join(
                page.get_text() for page in pdf
            ).lower()

    assert "atlas copco" in text_by_manufacturer["Atlas Copco"]
    assert all(term in text_by_manufacturer["Atlas Copco"] for term in ("maintenance", "filter", "oil", "pressure"))
    assert all(term in text_by_manufacturer["SKF"] for term in ("mounting", "dismounting", "lubrication", "inspection"))
    assert all(
        term in text_by_manufacturer["Grundfos"]
        for term in ("centrifugal", "maintenance", "fault finding", "bearing", "shaft seal")
    )
