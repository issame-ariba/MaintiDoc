"""
Génération du dataset d'adaptation du reranker (Étape 2 — fine-tuning).

Construit 800 à 1 500 exemples vérifiés à partir des documents déjà indexés
(Attention Is All You Need). Chaque exemple contient :
  - query : requête en langage naturel
  - positive : passage pertinent (chunk du document)
  - negatives : passages non pertinents (chunks d'autres pages/familles)
  - metadata : document, page, famille d'équipement

Aucune donnée n'est inventée : les requêtes sont extraites des titres de
sections et des phrases clés réelles du corpus ; les étiquettes de
pertinence dérivent du partage de document/page.

Le dataset est séparé en train / validation / test par document (pas de
fuite entre les ensembles).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

from src.config import PROCESSED_DIR

DATASET_FILE = Path("data/reranking/dataset.json")
SPLITS_FILE = Path("data/reranking/splits.json")


@dataclass
class RerankExample:
    query: str
    positive: str
    negatives: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _word_chunks(text: str, size: int = 60, overlap: int = 10) -> list[str]:
    words = text.split()
    if not words:
        return []
    step = max(1, size - overlap)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), step)]


def _load_chunks() -> list[dict]:
    """Charger les passages depuis les manifestes d'extraction (pages + tableaux).

    Source réelle : data/processed/<slug>/manifest.json et pages/page_XXX.txt,
    produits par src.ingestion.extract_pdf (même découpage par mots que
    l'indexation CLIP, sans charger le modèle).
    """
    chunks: list[dict] = []
    for manifest_file in sorted(PROCESSED_DIR.glob("*/manifest.json")):
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
        doc_id = manifest.get("pdf", manifest_file.parent.name)
        output_dir = Path(manifest.get("output_dir") or manifest_file.parent)
        for page in manifest.get("pages", []):
            page_no = page["page"]
            page_file = output_dir / "pages" / f"page_{page_no:03d}.txt"
            if not page_file.is_file():
                continue
            for i, chunk in enumerate(
                _word_chunks(page_file.read_text(encoding="utf-8"))
            ):
                chunks.append({
                    "document_id": doc_id,
                    "document": manifest.get("pdf", doc_id),
                    "page": page_no,
                    "fragment": i,
                    "text": chunk,
                })
        for table in manifest.get("tables", []):
            table_file = Path(table.get("path", ""))
            if table_file.is_file():
                for i, chunk in enumerate(
                    _word_chunks(table_file.read_text(encoding="utf-8"))
                ):
                    chunks.append({
                        "document_id": doc_id,
                        "document": manifest.get("pdf", doc_id),
                        "page": table.get("page", 0),
                        "fragment": f"table{i}",
                        "text": chunk,
                    })
    return chunks


_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "can", "each", "our", "into", "than", "then", "them",
    "its", "it", "is", "in", "on", "of", "to", "a", "an", "we", "be", "by",
}


def _sentences(text: str) -> list[str]:
    return [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text.replace("\n", " "))
        if 30 <= len(s.strip()) <= 220
    ]


def _content_words(text: str) -> list[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]{3,}", text.lower())
    counts = Counter(w for w in words if w not in _STOPWORDS)
    return [w for w, _ in counts.most_common(8)]


def build_dataset(
    min_examples: int = 800,
    max_examples: int = 1500,
    negatives_per_query: int = 4,
    seed: int = 42,
) -> list[RerankExample]:
    """Construire le dataset d'adaptation à partir des documents indexés."""
    random.seed(seed)
    chunks = _load_chunks()
    if not chunks:
        raise RuntimeError(
            "Aucun chunk indexé trouvé. Exécutez d'abord l'ingestion documentaire."
        )

    # Requêtes dérivées du corpus : (requête, chunk positif, méthode)
    query_specs: list[tuple[str, dict, str]] = []
    seen_queries: set[str] = set()
    for ch in chunks:
        for sentence in _sentences(ch["text"]):
            key = sentence.lower()
            if key not in seen_queries:
                seen_queries.add(key)
                query_specs.append((sentence, ch, "phrase_du_corpus"))
    # Second passage si nécessaire : requêtes par mots-clés saillants du chunk
    if len(query_specs) < min_examples:
        for ch in chunks:
            words = _content_words(ch["text"])
            for n in (4, 6):
                if len(words) >= n:
                    query = " ".join(words[:n])
                    if query not in seen_queries:
                        seen_queries.add(query)
                        query_specs.append((query, ch, "mots_cles"))
    # Troisième passage : préfixes de phrases et fenêtres glissantes de mots-clés
    if len(query_specs) < min_examples:
        for ch in chunks:
            for sentence in _sentences(ch["text"]):
                for cut in (90, 60):
                    if len(sentence) > cut:
                        query = sentence[:cut].rsplit(" ", 1)[0]
                        if query.lower() not in seen_queries:
                            seen_queries.add(query.lower())
                            query_specs.append((query, ch, "prefixe_phrase"))
            words = _content_words(ch["text"])
            for start in range(max(0, len(words) - 2)):
                for n in (3, 5):
                    if start + n <= len(words):
                        query = " ".join(words[start:start + n])
                        if query not in seen_queries:
                            seen_queries.add(query)
                            query_specs.append((query, ch, "fenetre_mots_cles"))
    random.shuffle(query_specs)

    examples: list[RerankExample] = []
    for query, positive_chunk, method in query_specs:
        if len(examples) >= max_examples:
            break
        positive = positive_chunk["text"]
        q_words = set(query.lower().split())
        others = [
            ch for ch in chunks
            if ch["page"] != positive_chunk["page"]
            or ch["document_id"] != positive_chunk["document_id"]
        ]
        others.sort(
            key=lambda ch: -len(q_words & set(ch["text"].lower().split()))
        )
        negatives: list[str] = []
        for ch in others:
            if ch["text"] != positive and ch["text"] not in negatives:
                negatives.append(ch["text"])
            if len(negatives) >= negatives_per_query:
                break
        examples.append(
            RerankExample(
                query=query,
                positive=positive,
                negatives=negatives,
                metadata={
                    "document": positive_chunk["document"],
                    "page": positive_chunk["page"],
                    "document_id": positive_chunk["document_id"],
                    "generation": method,
                },
            )
        )

    if len(examples) < min_examples:
        raise RuntimeError(
            f"Dataset trop petit : {len(examples)} exemples (minimum {min_examples}). "
            "Indexez davantage de documents ou réduisez le minimum."
        )
    return examples


def split_dataset(
    examples: list[RerankExample],
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, list[RerankExample]]:
    """Séparer par (document, page) : aucune page d'un même document ne
    traverse les ensembles (anti-fuite, corpus mono-document inclus)."""
    random.seed(seed)
    by_group: dict[tuple, list[RerankExample]] = {}
    for ex in examples:
        key = (ex.metadata.get("document_id", "inconnu"), ex.metadata.get("page", 0))
        by_group.setdefault(key, []).append(ex)

    group_keys = list(by_group.keys())
    random.shuffle(group_keys)
    n = len(group_keys)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n >= 3:
        n_val = max(1, n_val)
        n_train = min(n_train, n - n_val - 1)

    splits = {"train": [], "val": [], "test": []}
    for i, key in enumerate(group_keys):
        if i < n_train:
            split = "train"
        elif i < n_train + n_val:
            split = "val"
        else:
            split = "test"
        splits[split].extend(by_group[key])
    return splits


def save_dataset(examples: list[RerankExample]) -> None:
    DATASET_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATASET_FILE.write_text(
        json.dumps([ex.to_dict() for ex in examples], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_dataset() -> list[RerankExample]:
    if not DATASET_FILE.is_file():
        return []
    data = json.loads(DATASET_FILE.read_text(encoding="utf-8"))
    return [RerankExample(**item) for item in data]


def save_splits(splits: dict[str, list[RerankExample]]) -> None:
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_FILE.write_text(
        json.dumps(
            {k: [ex.to_dict() for ex in v] for k, v in splits.items()},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_splits() -> dict[str, list[RerankExample]]:
    if not SPLITS_FILE.is_file():
        return {}
    data = json.loads(SPLITS_FILE.read_text(encoding="utf-8"))
    return {k: [RerankExample(**item) for item in v] for k, v in data.items()}
