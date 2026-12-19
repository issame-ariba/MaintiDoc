"""
Adaptation du reranker multilingue (Étape 2 — L2.4).

Affine cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 sur la partie « train » du
jeu d'adaptation (src/reranking/dataset.py) : paires (requête, passage) avec
étiquette 1 (positif vérifié) ou 0 (négatif difficile).

Sortie versionnée : data/reranking/models/maintidoc-reranker-v<N>/ + manifeste
maintidoc_manifest.json (modèle de base, empreinte du jeu de données,
hyperparamètres, durée, date). Un nouvel entraînement crée v<N+1> sans écraser
les versions précédentes.

Usage : python -m src.reranking.train [--epochs 2]
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone

from src.reranking import dataset as ds
from src.reranking.reranker import BASE_MODEL_NAME, MAX_LENGTH, next_version_dir

SEED = 13


def to_pairs(rows: list[dict]) -> list[tuple[str, str, float]]:
    pairs = []
    for r in rows:
        pairs.append((r["query"], r["positive"], 1.0))
        pairs += [(r["query"], n, 0.0) for n in r["negatives"]]
    return pairs


def train(epochs: int = 2, batch_size: int = 16, lr: float = 2e-5, progress=print) -> dict:
    import torch
    from sentence_transformers import CrossEncoder, InputExample
    from torch.utils.data import DataLoader

    random.seed(SEED)
    torch.manual_seed(SEED)
    train_rows, val_rows = ds.load("train"), ds.load("val")
    pairs = to_pairs(train_rows)
    random.shuffle(pairs)
    progress(f"{len(train_rows)} exemples d'entraînement -> {len(pairs)} paires étiquetées")
    model = CrossEncoder(BASE_MODEL_NAME, num_labels=1, device="cpu", max_length=MAX_LENGTH)
    loader = DataLoader([InputExample(texts=[q, p], label=y) for q, p, y in pairs],
                        shuffle=True, batch_size=batch_size)
    t0 = time.perf_counter()
    model.fit(train_dataloader=loader, epochs=epochs, warmup_steps=int(0.1 * len(loader) * epochs),
              optimizer_params={"lr": lr}, show_progress_bar=True)
    duration = round(time.perf_counter() - t0, 1)
    out = next_version_dir()
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    stats = json.loads(ds.STATS_FILE.read_text(encoding="utf-8"))
    manifest = {
        "version": out.name, "base_model": BASE_MODEL_NAME,
        "dataset": str(ds.DATASET_FILE.relative_to(ds.PROJECT_ROOT)), "dataset_sha256": stats["sha256"],
        "train_examples": len(train_rows), "train_pairs": len(pairs), "val_examples": len(val_rows),
        "epochs": epochs, "batch_size": batch_size, "learning_rate": lr, "max_length": MAX_LENGTH,
        "seed": SEED, "device": "cpu", "train_duration_s": duration,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "maintidoc_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    progress(f"Reranker adapté sauvegardé : {out} ({duration} s)")
    return manifest


if __name__ == "__main__":
    ep = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 2
    train(epochs=ep)
