"""
Fine-tuning du reranker (Étape 2 — IA multimodale et fine-tuning).

Entraîne un CrossEncoder sur le dataset MaintiDoc (800-1 500 exemples,
séparation train/val/test par document). Sauvegarde le modèle adapté sous
`data/reranking/models/adapted/`.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Iterable

from src.reranking.legacy.dataset import RerankExample, build_dataset, load_dataset, save_dataset, save_splits, split_dataset
from src.reranking.legacy.reranker import BASE_MODEL_NAME, MODEL_DIR, Reranker

logger = logging.getLogger("maintidoc.reranking.train")


def _to_input_examples(examples: Iterable[RerankExample]):
    """Convertir les exemples en InputExample pour sentence-transformers."""
    from sentence_transformers import InputExample

    train_examples = []
    for ex in examples:
        train_examples.append(
            InputExample(texts=[ex.query, ex.positive], label=1.0)
        )
        for neg in ex.negatives:
            train_examples.append(
                InputExample(texts=[ex.query, neg], label=0.0)
            )
    return train_examples


def train(
    min_examples: int = 800,
    max_examples: int = 1500,
    epochs: int = 1,
    batch_size: int = 16,
    device: str = "cpu",
) -> dict:
    """Entraîner le reranker adapté et retourner les métriques d'entraînement."""
    from sentence_transformers import CrossEncoder
    from torch.utils.data import DataLoader

    # --- Dataset ---
    dataset_path = Path("data/reranking/dataset.json")
    if not dataset_path.is_file():
        examples = build_dataset(min_examples=min_examples, max_examples=max_examples)
        save_dataset(examples)
    else:
        examples = load_dataset()
        if len(examples) < min_examples:
            examples = build_dataset(min_examples=min_examples, max_examples=max_examples)
            save_dataset(examples)

    splits = split_dataset(examples)
    save_splits(splits)
    train_examples = splits["train"]
    val_examples = splits["val"]
    test_examples = splits["test"]

    logger.info(
        "Dataset : %d exemples (train=%d, val=%d, test=%d)",
        len(examples), len(train_examples), len(val_examples), len(test_examples),
    )

    # --- Modèle de base ---
    model = CrossEncoder(BASE_MODEL_NAME, device=device)

    # --- Fine-tuning ---
    train_ie = _to_input_examples(train_examples)
    train_dataloader = DataLoader(train_ie, shuffle=True, batch_size=batch_size)

    model.fit(
        train_dataloader=train_dataloader,
        epochs=epochs,
        warmup_steps=int(len(train_dataloader) * 0.1),
        show_progress_bar=False,
    )

    # --- Sauvegarde ---
    adapted_dir = MODEL_DIR / "adapted"
    adapted_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(adapted_dir))
    (adapted_dir / "adapted.json").write_text(
        json.dumps({"adapted": True, "base": BASE_MODEL_NAME}, indent=2),
        encoding="utf-8",
    )

    # --- Évaluation rapide sur validation ---
    from src.reranking.legacy.evaluate import evaluate_reranker

    val_metrics = evaluate_reranker(val_examples, model_name=str(adapted_dir), device=device)

    return {
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "test_examples": len(test_examples),
        "epochs": epochs,
        "batch_size": batch_size,
        "device": device,
        "model_dir": str(adapted_dir),
        "validation_metrics": val_metrics,
    }
