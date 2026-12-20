"""
Adaptation du reranker multilingue (Étape 2 — L2.4).

Affine le cross-encoder de base (src/reranking/reranker.py : BASE_MODEL_NAME) sur la partie « train » du
jeu d'adaptation (src/reranking/dataset.py) : paires (requête, passage) avec
étiquette 1 (positif vérifié) ou 0 (négatif difficile).

Sortie versionnée : data/reranking/models/maintidoc-reranker-v<N>/ + manifeste
maintidoc_manifest.json (modèle de base, empreinte du jeu de données,
hyperparamètres, durée, date). Un nouvel entraînement crée v<N+1> sans écraser
les versions précédentes.

Jeu par défaut : manuels réels du corpus actif (src/reranking/manuals.py) ;
``--dataset legacy`` reprend l'ancien jeu du corpus de démonstration fictif.

Usage : python -m src.reranking.train [--epochs 1] [--dataset manuals|legacy]
"""

from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime, timezone

from src.reranking import dataset as legacy_ds
from src.reranking import manuals as manuals_ds
from src.reranking.reranker import BASE_MODEL_NAME, MAX_LENGTH, next_version_dir

SEED = 13


def to_pairs(rows: list[dict]) -> list[tuple[str, str, float]]:
    pairs = []
    for r in rows:
        q = r.get("query_en") or r["query"]          # le reranker travaille sur la requête anglaise
        pairs.append((q, r["positive"], 1.0))
        pairs += [(q, n, 0.0) for n in r["negatives"]]
    return pairs


def _fit(model, pairs: list[tuple[str, str, float]], epochs: int, batch_size: int, lr: float, progress) -> None:
    """Boucle d'entraînement explicite (BCE sur le logit), sans dépendance au paquet ``datasets``."""
    import torch
    from transformers import get_linear_schedule_with_warmup

    net, tok = model.model, model.tokenizer
    net.train()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * ((len(pairs) + batch_size - 1) // batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    step, t0 = 0, time.perf_counter()
    for ep in range(epochs):
        random.shuffle(pairs)
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i:i + batch_size]
            enc = tok([q for q, _, _ in batch], [d for _, d, _ in batch], padding=True, truncation="only_second",
                      max_length=MAX_LENGTH, return_tensors="pt")
            logits = net(**enc).logits.view(-1)
            loss = loss_fn(logits, torch.tensor([y for _, _, y in batch], dtype=torch.float32))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            step += 1
            if step % 10 == 0 or step == steps:
                el = time.perf_counter() - t0
                progress(f"époque {ep + 1}/{epochs} · pas {step}/{steps} · perte {loss.item():.4f} · "
                         f"{el:.0f} s écoulées · reste ≈ {el / step * (steps - step):.0f} s")
    net.eval()


def train(epochs: int = 2, batch_size: int = 16, lr: float = 2e-5, progress=print, dataset: str = "manuals") -> dict:
    import torch
    from sentence_transformers import CrossEncoder

    ds = manuals_ds if dataset == "manuals" else legacy_ds
    random.seed(SEED)
    torch.manual_seed(SEED)
    train_rows, val_rows = ds.load("train"), ds.load("val")
    pairs = to_pairs(train_rows)
    random.shuffle(pairs)
    progress(f"{len(train_rows)} exemples d'entraînement -> {len(pairs)} paires étiquetées")
    model = CrossEncoder(BASE_MODEL_NAME, num_labels=1, device="cpu", max_length=MAX_LENGTH)
    t0 = time.perf_counter()
    _fit(model, pairs, epochs, batch_size, lr, progress)
    duration = round(time.perf_counter() - t0, 1)
    out = next_version_dir()
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    stats = json.loads(ds.STATS_FILE.read_text(encoding="utf-8"))
    manifest = {
        "version": out.name, "base_model": BASE_MODEL_NAME,
        "dataset": ds.DATASET_FILE.relative_to(ds.PROJECT_ROOT).as_posix(), "dataset_sha256": stats["sha256"],
        "train_examples": len(train_rows), "train_pairs": len(pairs), "val_examples": len(val_rows),
        "epochs": epochs, "batch_size": batch_size, "learning_rate": lr, "max_length": MAX_LENGTH,
        "seed": SEED, "device": "cpu", "train_duration_s": duration,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "maintidoc_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    progress(f"Reranker adapté sauvegardé : {out} ({duration} s)")
    return manifest


if __name__ == "__main__":
    ep = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 1
    which = sys.argv[sys.argv.index("--dataset") + 1] if "--dataset" in sys.argv else "manuals"
    train(epochs=ep, dataset=which, progress=lambda m: print(m, flush=True))
