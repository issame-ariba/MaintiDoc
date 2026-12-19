"""Tests unitaires et d'intégration du pipeline MaintiDoc.

Exécution :
    python -m unittest src.evaluation.test_pipeline -v
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.config import DEFAULT_PDF
from src.database.models import (
    confirm_ticket,
    create_ticket_draft,
    list_interventions,
    list_machines,
)
from src.embeddings.clip_embedder import get_embedder
from src.ingestion.extract_pdf import extract_pdf
from src.ingestion.pdf_loader import load_pdf_documents
from src.multimodal.image_describer import CACHE_FILE, cache_key, vlm_status
from src.retrieval.search import rechercher
from src.vectorstore.stores import PGVectorStore, get_active_backend, get_store, set_active_backend


class TestMaintiDocPipeline(unittest.TestCase):
    def test_01_llamaindex_ingestion_and_manifest(self):
        docs = load_pdf_documents(DEFAULT_PDF)
        self.assertEqual(len(docs), 11)
        self.assertEqual(docs[0].metadata.get("loader"), "llama_index.readers.file.PDFReader")

        with tempfile.TemporaryDirectory() as tmp:
            manifest = extract_pdf(DEFAULT_PDF, output_dir=Path(tmp))
            self.assertEqual(manifest["loader"], "llama_index.readers.file.PDFReader")
            self.assertEqual(manifest["llamaindex_documents"], 11)
            self.assertEqual(len(manifest["pages"]), 11)
            self.assertEqual(len(manifest["images"]), 3)
            self.assertEqual(len(manifest["tables"]), 3)

    def test_02_pgvector_persistence_across_new_instance(self):
        # Simule un redémarrage en ouvrant une nouvelle instance PGVectorStore
        fresh_store = PGVectorStore()
        try:
            self.assertEqual(fresh_store.backend, "PGVector")
            self.assertGreaterEqual(fresh_store.count(), 248)
            docs = fresh_store.list_documents()
            self.assertTrue(any(d["pdf"] == "attention_is_all_you_need.pdf" for d in docs))
        finally:
            fresh_store.close()

    def test_03_multimodal_clip_and_vlm_descriptions_in_pgvector(self):
        # Vérifie que les descriptions VLM existent en cache et en base PGVector
        self.assertTrue(CACHE_FILE.is_file())
        cache = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(cache), 3)

        # Vérifie que les 3 images extraites possèdent une description non vide
        img_dir = Path("data/processed/attention_is_all_you_need/images")
        for img_path in sorted(img_dir.glob("page_*.png")):
            desc = cache.get(cache_key(img_path), "")
            self.assertTrue(len(desc) > 50, f"Description manquante pour {img_path}")

        # Vérifie le statut VLM Ollama
        ok, msg = vlm_status()
        self.assertTrue(ok, msg)

        # Recherche texte -> image et image -> image dans PGVector
        prev = get_active_backend()
        try:
            set_active_backend("pgvector")
            text_to_img = rechercher(texte="Scaled Dot-Product Attention diagram", type_resultat="image", k=2)
            self.assertTrue(any(r["page"] == 4 and r["type"] == "image" for r in text_to_img))

            fig1 = img_dir / "page_003_image_94.png"
            img_to_img = rechercher(image=fig1, type_resultat="image", k=2)
            self.assertEqual(img_to_img[0]["page"], 3)
            self.assertGreater(img_to_img[0]["similarity"], 0.99)
        finally:
            set_active_backend(prev)

    def test_04_retrieval_text_and_table_with_citations(self):
        prev = get_active_backend()
        try:
            set_active_backend("pgvector")
            txt_res = rechercher(texte="why divide dot product by sqrt dk", type_resultat="texte", k=4)
            self.assertTrue(any(r["page"] == 4 for r in txt_res))

            tbl_res = rechercher(texte="BLEU scores Transformer big WMT 2014", type_resultat="tableau", k=4)
            self.assertTrue(any(r["page"] == 8 for r in tbl_res))
        finally:
            set_active_backend(prev)

    def test_05_maintenance_history_and_human_ticket_validation(self):
        machines = list_machines()
        self.assertGreaterEqual(len(machines), 3)
        interventions = list_interventions(limit=5)
        self.assertGreaterEqual(len(interventions), 3)

        draft = create_ticket_draft(
            "PMP-101",
            "Test audit maintenance",
            "Contrôle pression huile suite test d'intégration",
            "moyenne",
        )
        self.assertEqual(draft["statut"], "draft")
        confirmed = confirm_ticket(draft["id"], "Test Technicien")
        self.assertEqual(confirmed["statut"], "confirmed")

        # Nettoyage du ticket de test
        from src.database.connection import get_connection
        with get_connection() as conn:
            conn.autocommit = True
            conn.execute("DELETE FROM maintenance_tickets WHERE id = %s", (draft["id"],))


if __name__ == "__main__":
    unittest.main(verbosity=2)
