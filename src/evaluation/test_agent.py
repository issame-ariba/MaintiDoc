"""
Étape 7 — Tests et validation de l'agent RAG multimodal.

Soumet des requêtes de natures différentes (texte, tableau, figure, image
fournie, hors-sujet, information absente) et analyse le comportement de
l'agent : appelle-t-il un outil ? lequel ? avec quels arguments ? retrouve-t-il
les bonnes pages ? sa réponse cite-t-elle des pages ?

Un rapport Markdown est écrit dans reports/agent_tests.md.

Usage :
    python -m src.evaluation.test_agent            # tous les scénarios
    python -m src.evaluation.test_agent 1 4        # scénarios 1 et 4
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import time

from src.config import PROCESSED_DIR, QUERY_IMAGES_DIR, REPORTS_DIR
from src.agent.graph import ask_agent

sys.stdout.reconfigure(encoding="utf-8")


def _query_image() -> str:
    """Copier la Figure 1 extraite comme « photo » envoyée par l'utilisateur."""
    candidates = sorted(PROCESSED_DIR.glob("*/images/page_003_*"))
    if not candidates:
        raise FileNotFoundError("Indexez d'abord le PDF (Figure 1 introuvable).")
    QUERY_IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    target = QUERY_IMAGES_DIR / "test_figure_architecture.png"
    shutil.copy(candidates[0], target)
    return target.relative_to(PROCESSED_DIR.parents[1]).as_posix()


# expected_pages : pages où se trouve l'information (vérité terrain)
SCENARIOS = [
    {"nom": "TEST 1 — Attention multi-têtes",
     "question": "D'après Attention Is All You Need, pourquoi le Transformer utilise-t-il "
                 "une attention multi-têtes plutôt qu'une seule tête ?",
     "attendu": {"outils": ["text_retriever_tool", "retriever_tool"], "pages": [4, 5]}},
    {"nom": "TEST 2 — Mise à l'échelle QK^T / sqrt(dk)",
     "question": "Pourquoi divise-t-on le produit scalaire QK^T par racine carrée de dk "
                 "dans le Scaled Dot-Product Attention ?",
     "attendu": {"outils": ["text_retriever_tool", "retriever_tool"], "pages": [4]}},
    {"nom": "TEST 3 — Comparaison Transformer Base vs Big (Tableau 2)",
     "question": "Compare le Transformer (base) et le Transformer (big) selon le tableau 2 "
                 "(scores BLEU EN-DE, EN-FR et coût d'entraînement).",
     "attendu": {"outils": ["table_retriever_tool", "retriever_tool"], "pages": [8]}},
    {"nom": "TEST 4 — Figure 1 architecture Transformer",
     "question": "Explique la figure 1 de l'architecture Transformer (encodeur et décodeur).",
     "attendu": {"outils": ["figure_search_tool", "text_retriever_tool", "retriever_tool"], "pages": [3]}},
    {"nom": "TEST 5 — Retrouver une illustration par requête textuelle",
     "question": "Retrouve l'illustration qui montre le Scaled Dot-Product Attention et "
                 "explique les opérations représentées.",
     "attendu": {"outils": ["figure_search_tool", "retriever_tool"], "pages": [4]}},
    {"nom": "TEST 6 — Analyse d'une image fournie par l'utilisateur",
     "question": "Voici une figure. Analyse-la et identifie à quelle figure et quelle page du document elle correspond.",
     "image": "__QUERY_IMAGE__",
     "attendu": {"outils": ["analyser_image_tool", "image_retriever_tool"], "pages": [3]}},
    {"nom": "TEST 7 — Information absente (pas d'hallucination)",
     "question": "Selon cet article, quelle précision GPT-4 obtient-il sur le benchmark MMLU ?",
     "attendu": {"outils": ["text_retriever_tool", "table_retriever_tool", "retriever_tool"], "pages": []}},
    {"nom": "TEST 10 — Salutation hors sujet (aucun outil)",
     "question": "Bonjour ! Qui es-tu et que peux-tu faire ?",
     "attendu": {"outils": [], "pages": []}},
]


def evaluate(scenario: dict, result: dict) -> dict:
    """Indicateurs simples sur le comportement de l'agent."""
    tools = [c["tool"] for c in result["tool_calls"]]
    pages = sorted({s["page"] for st in result["steps"] if st["kind"] == "observation"
                    for s in st["data"].get("sources", [])})
    expected = scenario["attendu"]
    cited = sorted({int(p) for p in re.findall(r"(?:p\.|page)\s*(\d+)", result["answer"], flags=re.I)})
    allowed = expected["outils"]
    decision_ok = any(t in allowed for t in tools) if allowed else not tools
    return {
        "outils": tools,
        "decision_ok": decision_ok,
        "pages_recuperees": pages,
        "page_attendue_trouvee": (any(p in pages for p in expected["pages"])
                                  if expected["pages"] else None),
        "pages_citees": cited,
    }


def run(selection: list[int] | None = None) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# Tests de l'agent RAG multimodal\n",
             f"_Exécution du {time.strftime('%Y-%m-%d %H:%M')}_\n"]
    summary = []

    for n, scenario in enumerate(SCENARIOS, start=1):
        if selection and n not in selection:
            continue
        image = _query_image() if scenario.get("image") == "__QUERY_IMAGE__" else None
        print("\n" + "=" * 80 + f"\nSCÉNARIO {n} — {scenario['nom']}\n" + "=" * 80)
        print("Question :", scenario["question"], f"\nImage : {image}" if image else "")

        t0 = time.perf_counter()
        result = ask_agent(scenario["question"], image_path=image)
        duration = time.perf_counter() - t0
        metrics = evaluate(scenario, result)
        print(f"\n-> métriques : {metrics} | {duration:.0f}s")
        summary.append((n, scenario["nom"], metrics, duration))

        lines += [f"\n## {n}. {scenario['nom']}\n",
                  f"**Question :** {scenario['question']}\n"]
        if image:
            lines.append(f"**Image jointe :** `{image}`\n")
        lines.append("**Trace ReAct :**\n")
        for step in result["steps"]:
            if step["kind"] == "action":
                lines.append(f"- `{step['t']}s` **Action** → `{step['tool']}` "
                             f"`{json.dumps(step['args'], ensure_ascii=False)}`")
            elif step["kind"] == "observation":
                src = step["data"].get("sources")
                obs = (", ".join(f"{s['ref']} {s['type']} p.{s['page']} ({s['similarite']:.2f})"
                                 for s in src) if src is not None
                       else json.dumps(step["data"], ensure_ascii=False)[:300])
                lines.append(f"- `{step['t']}s` **Observation** ← {obs}")
            elif step["kind"] == "reasoning":
                lines.append(f"- `{step['t']}s` **Raisonnement** : {step['text'][:300]}…")
        lines += [f"\n**Réponse finale :**\n\n{result['answer']}\n",
                  f"**Analyse :** décision outil correcte = {metrics['decision_ok']} · "
                  f"pages récupérées = {metrics['pages_recuperees']} · "
                  f"page attendue retrouvée = {metrics['page_attendue_trouvee']} · "
                  f"pages citées = {metrics['pages_citees']} · durée = {duration:.0f} s\n"]

    lines += ["\n## Synthèse\n",
              "| # | Scénario | Outils appelés | Décision OK | Page attendue retrouvée | Pages citées | Durée |",
              "|---|---|---|---|---|---|---|"]
    for n, nom, m, d in summary:
        lines.append(f"| {n} | {nom} | {', '.join(m['outils']) or '—'} | {m['decision_ok']} | "
                     f"{m['page_attendue_trouvee']} | {m['pages_citees'] or '—'} | {d:.0f} s |")

    report = REPORTS_DIR / "agent_tests.md"
    report.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nRapport écrit : {report}")


if __name__ == "__main__":
    run([int(a) for a in sys.argv[1:]] or None)
