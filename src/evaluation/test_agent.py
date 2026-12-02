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
    {"nom": "Texte — attention multi-têtes",
     "question": "D'après Attention Is All You Need, pourquoi le Transformer utilise-t-il "
                 "une attention multi-têtes plutôt qu'une seule tête ?",
     "attendu": {"outil": "retriever_tool", "pages": [4, 5]}},
    {"nom": "Tableau — scores BLEU",
     "question": "Quels scores BLEU obtient le Transformer (big) sur WMT 2014 "
                 "anglais-allemand et anglais-français ?",
     "attendu": {"outil": "retriever_tool", "pages": [8, 1]}},
    {"nom": "Figure — recherche texte -> image",
     "question": "Retrouve la figure qui montre le Scaled Dot-Product Attention et "
                 "explique les opérations représentées.",
     "attendu": {"outil": "retriever_tool", "pages": [4]}},
    {"nom": "Hybride — image utilisateur + texte",
     "question": "Voici une figure. Identifie-la dans le document et explique le rôle "
                 "de l'encodeur et du décodeur en citant les pages.",
     "image": "__QUERY_IMAGE__",
     "attendu": {"outil": "image_retriever_tool", "pages": [3]}},
    {"nom": "Hybride — comparaison multi-recherches",
     "question": "Compare le rôle de l'attention multi-têtes et de l'encodage positionnel "
                 "sinusoïdal. Fais une recherche séparée pour chacun.",
     "attendu": {"outil": "retriever_tool", "pages": [4, 5, 6]}},
    {"nom": "Information absente",
     "question": "Selon cet article, quelle précision GPT-4 obtient-il sur le benchmark MMLU ?",
     "attendu": {"outil": "retriever_tool", "pages": []}},
    {"nom": "Hors sujet (pas d'outil attendu)",
     "question": "Bonjour ! Qui es-tu et que peux-tu faire ?",
     "attendu": {"outil": None, "pages": []}},
]


def evaluate(scenario: dict, result: dict) -> dict:
    """Indicateurs simples sur le comportement de l'agent."""
    tools = [c["tool"] for c in result["tool_calls"]]
    pages = sorted({s["page"] for st in result["steps"] if st["kind"] == "observation"
                    for s in st["data"].get("sources", [])})
    expected = scenario["attendu"]
    cited = sorted({int(p) for p in re.findall(r"p\.\s*(\d+)", result["answer"])})
    return {
        "outils": tools,
        "decision_ok": (expected["outil"] in tools) if expected["outil"] else not tools,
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
