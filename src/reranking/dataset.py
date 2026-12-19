"""
Jeu d'adaptation du reranker (Étape 2 — L2.3), 800 à 1 500 exemples.

Construction (reproductible, graine fixe) :
  1. Faits de référence : paramètres utilisés pour générer le corpus
     (scripts/build_demo_corpus.py) — valeur exacte + document attendu.
  2. Requêtes : plusieurs formulations FR/EN par fait (gabarits).
  3. Positif : passage indexé du document attendu CONTENANT la valeur attendue.
     Vérification automatique : si aucun passage ne la contient, l'exemple est
     rejeté (aucun exemple non vérifiable n'est conservé).
  4. Négatifs difficiles : meilleurs passages BGE-M3 qui ne contiennent PAS la
     valeur attendue et proviennent d'un autre document.
  5. Séparation PAR ÉQUIPEMENT (aucun document partagé entre ensembles) :
       train : PMP-101, PMP-102, CMP-204, CMP-205
       val   : 10 % des faits d'entraînement (regroupés par fait)
       test  : PMP-103, PMP-104, CMP-206, CMP-207

Limite assumée : vérification automatique (provenance + présence de la
réponse), pas d'annotation humaine ; le corpus est fictif.

Usage : python -m src.reranking.dataset
"""

from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from pathlib import Path

from src.config import PROJECT_ROOT

OUT_DIR = PROJECT_ROOT / "data" / "reranking" / "v2"
DATASET_FILE = OUT_DIR / "dataset.jsonl"
STATS_FILE = OUT_DIR / "dataset_stats.json"
TRAIN_EQ = {"PMP-101", "PMP-102", "CMP-204", "CMP-205"}
TEST_EQ = {"PMP-103", "PMP-104", "CMP-206", "CMP-207"}
N_NEG = 4


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return " ".join(s.replace(",", ".").split())


def contains(text: str, expected: str) -> bool:
    t = norm(text).replace(" ", "")
    return norm(expected).replace(" ", "") in t


def facts() -> list[dict]:
    """(équipement, document, valeur attendue, formulations)."""
    from scripts.build_demo_corpus import COMPRESSORS, PUMPS

    out = []

    def add(eq, doc, expected, queries):
        out.append({"equipment_id": eq, "doc_id": f"{eq}_{doc}", "expected": str(expected), "queries": queries})

    for e in PUMPS:
        c = e["code"]
        add(c, "manuel_technique", e["debit"], [f"débit nominal pompe {c}", f"Quel débit délivre la {c} ?",
                                                f"rated flow of pump {c}", f"{c} débit m3/h"])
        add(c, "manuel_technique", e["hmt"], [f"hauteur manométrique totale {c}", f"HMT de la pompe {c}",
                                              f"total head pump {c}"])
        add(c, "manuel_technique", e["puissance"], [f"puissance moteur pompe {c}", f"motor power {c} kW",
                                                    f"Quelle est la puissance du moteur de la {c} ?"])
        add(c, "manuel_technique", e["vitesse"], [f"vitesse de rotation {c}", f"{c} tr/min",
                                                  f"rotation speed pump {c}"])
        add(c, "manuel_technique", e["p_huile"], [f"pression d'huile minimale {c}", f"minimum oil pressure {c}"])
        add(c, "manuel_technique", e["t_palier"], [f"température maximale palier {c}",
                                                   f"max bearing temperature pump {c}"])
        add(c, "manuel_technique", e["orange"], [f"voyant orange panneau {c}", f"que signifie le voyant orange de la {c}",
                                                 f"orange light meaning pump {c}", f"alarme orange {c} signification"])
        add(c, "manuel_technique", e["vib"], [f"niveau vibratoire admissible {c}", f"vibration limit pump {c}",
                                              f"seuil de vibration en mm/s pour la {c}"])
        add(c, "maintenance_preventive", e["vidange"], [f"périodicité vidange huile paliers {c}",
                                                        f"oil change interval bearings {c}",
                                                        f"tous les combien vidanger la {c}"])
        add(c, "maintenance_preventive", e["couple"], [f"couple de serrage fouloir {c}",
                                                       f"tightening torque gland {c}",
                                                       f"serrage vis fouloir N.m pompe {c}"])
        add(c, "guide_depannage", e["orange"], [f"code {e['code_orange']} pompe {c}",
                                                f"que signifie l'alarme {e['code_orange']} sur {c}",
                                                f"alarm code {e['code_orange']} meaning {c}"])
        add(c, "guide_depannage", "NPSH", [f"code F05 {c} que faire", f"cavitation pompe {c} action",
                                           f"F05 cavitation fix {c}"])
        add(c, "guide_depannage", "surintensité", [f"code F01 pompe {c}", f"F01 cause {c}"])
        add(c, "guide_depannage", "recalibrer", [f"code A40 {c}", f"dérive capteur pression {c} action"])
        add(c, "rapport_fiabilite", e["mtbf"], [f"MTBF pompe {c}", f"fiabilité observée {c}",
                                                f"mean time between failures {c}"])
    for e in COMPRESSORS:
        c = e["code"]
        add(c, "manuel_technique", e["debit"], [f"débit d'air libre {c}", f"free air delivery {c}",
                                                f"Quel débit d'air fournit le compresseur {c} ?"])
        add(c, "manuel_technique", e["pression"], [f"pression de service maximale {c}", f"max working pressure {c}",
                                                   f"pression max compresseur {c} bar"])
        add(c, "manuel_technique", e["puissance"], [f"puissance moteur compresseur {c}", f"motor power compressor {c}"])
        add(c, "manuel_technique", e["huile"], [f"volume d'huile {c}", f"oil capacity compressor {c}",
                                                f"combien de litres d'huile dans le {c}"])
        add(c, "manuel_technique", e["orange"], [f"voyant orange compresseur {c}", f"orange light compressor {c}",
                                                 f"signification alarme orange {c}"])
        add(c, "manuel_technique", e["t_alarme"], [f"seuil alarme température {c}",
                                                   f"temperature alarm threshold {c}"])
        add(c, "maintenance_preventive", e["filtre_air"], [f"remplacement filtre à air {c}",
                                                           f"air filter replacement interval {c}",
                                                           f"périodicité filtre air compresseur {c}"])
        add(c, "maintenance_preventive", e["separateur"], [f"remplacement séparateur huile {c}",
                                                           f"oil separator change {c}"])
        add(c, "maintenance_preventive", "quotidienne", [f"purge des condensats {c} fréquence",
                                                         f"condensate drain {c}"])
        if e["courroie"]:
            add(c, "maintenance_preventive", e["courroie"], [f"tension courroie {c}", f"belt tension {c}"])
        add(c, "guide_depannage", e["orange"], [f"code {e['code_orange']} compresseur {c}",
                                                f"alarme {e['code_orange']} {c} cause",
                                                f"fault code {e['code_orange']} {c}"])
        add(c, "guide_depannage", "phases", [f"code E02 {c}", f"rotation inversée compresseur {c}"])
        add(c, "guide_depannage", "maintenance échue", [f"code E50 {c}", f"E50 compresseur {c} signification"])
        add(c, "guide_depannage", "échangeur", [f"surchauffe répétée {c} que faire", f"overheating {c} action"])
        add(c, "rapport_fiabilite", e["mtbf"], [f"MTBF compresseur {c}", f"taux de disponibilité {c}"])
    return out


def build(seed: int = 13, progress=print) -> dict:
    from src.ingestion.corpus_ingest import load_chunks
    from src.retrieval.hybrid import text_search

    rng = random.Random(seed)
    chunks = load_chunks()
    by_doc: dict[str, list[dict]] = {}
    for c in chunks:
        by_doc.setdefault(c["doc_id"], []).append(c)
    examples, rejected = [], 0
    all_facts = facts()
    for n, f in enumerate(all_facts):
        positives = [c for c in by_doc.get(f["doc_id"], []) if contains(c["text"], f["expected"])]
        if not positives:
            rejected += len(f["queries"])
            continue
        for q in f["queries"]:
            hits = text_search(q, "responsable", k=25)
            negs = [h for h in hits if h["doc_id"] != f["doc_id"] and not contains(h["text"], f["expected"])]
            if len(negs) < N_NEG:
                rejected += 1
                continue
            for pos in positives:
                examples.append({
                    "query": q, "positive": pos["text"], "positive_id": pos["chunk_id"],
                    "negatives": [h["text"] for h in negs[:N_NEG]],
                    "negative_ids": [h["chunk_id"] for h in negs[:N_NEG]],
                    "fact_id": n, "equipment_id": f["equipment_id"], "doc_id": f["doc_id"],
                    "expected": f["expected"],
                    "verification": "auto: positif du document attendu contenant la valeur attendue; "
                                    "négatifs d'autres documents sans la valeur",
                })
        if n % 20 == 0:
            progress(f"  faits {n + 1}/{len(all_facts)} — exemples {len(examples)}")
    train_facts = sorted({e["fact_id"] for e in examples if e["equipment_id"] in TRAIN_EQ})
    rng.shuffle(train_facts)
    val_facts = set(train_facts[: max(1, len(train_facts) // 10)])
    for e in examples:
        if e["equipment_id"] in TEST_EQ:
            e["split"] = "test"
        elif e["fact_id"] in val_facts:
            e["split"] = "val"
        else:
            e["split"] = "train"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with DATASET_FILE.open("w", encoding="utf-8") as fh:
        for e in examples:
            fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    stats = {
        "examples": len(examples), "rejected_unverifiable": rejected,
        "splits": {s: sum(e["split"] == s for e in examples) for s in ("train", "val", "test")},
        "train_equipment": sorted(TRAIN_EQ), "test_equipment": sorted(TEST_EQ),
        "negatives_per_example": N_NEG, "seed": seed,
        "sha256": hashlib.sha256(DATASET_FILE.read_bytes()).hexdigest(),
    }
    STATS_FILE.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    progress(f"Jeu d'adaptation : {stats}")
    return stats


def load(split: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in DATASET_FILE.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if split is None or r["split"] == split]


if __name__ == "__main__":
    build()
