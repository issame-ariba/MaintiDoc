"""Tests RÉELS avec Ollama : Qwen3:14b (RAG, agent ReAct) et Qwen2.5-VL:3b (vision).

Lents (plusieurs minutes). Lancer : pytest -m llm tests/test_llm_integration.py
"""

from __future__ import annotations

import pytest

from tests.conftest import ollama_ready

pytestmark = [pytest.mark.llm, pytest.mark.skipif(not ollama_ready(), reason="Ollama / qwen3:14b indisponible")]

DEMO = "Quelles sont les principales opérations de maintenance préventive d'une pompe centrifuge Grundfos ?"


def test_demo_question_uses_grundfos_manual_with_exact_pages():
    from src.rag.chain import answer_question

    a = answer_question(DEMO, {"email": "pytest", "role": "technicien"})
    assert a.grounded, a.answer
    assert {c.manufacturer for c in a.citations} == {"Grundfos"}
    pages = {c.page for c in a.citations}
    assert pages & {21, 22, 23}, pages                  # section Maintenance du manuel CR (PDF p. 21-23)
    assert "Grundfos p." in a.answer                    # citation lisible dans le texte
    low = a.answer.lower()
    assert any(w in low for w in ("fuite", "étanch", "moteur", "filtre", "contrôl", "vérif"))


@pytest.mark.parametrize("question,manufacturer", [
    ("Comment évacuer les condensats d'une installation d'air comprimé Atlas Copco ?", "Atlas Copco"),
    ("Comment monter un roulement par chauffage selon le manuel SKF ?", "SKF"),
    # questions de démonstration imposées par la consigne
    ("Quelles opérations de maintenance sont recommandées pour un système d'air comprimé ?", "Atlas Copco"),
    ("Quelles sont les bonnes pratiques de maintenance et de lubrification des roulements ?", "SKF"),
])
def test_atlas_and_skf_answers_are_sourced(question, manufacturer):
    from src.rag.chain import answer_question

    a = answer_question(question, {"email": "pytest", "role": "technicien"})
    assert a.grounded, a.answer
    assert {c.manufacturer for c in a.citations} == {manufacturer}


def test_react_agent_with_qwen3_calls_search_tool(users):
    from src.agent.graph import ask_agent

    r = ask_agent(DEMO, verbose=False, user=users["tech"], thread_id="pytest-react")
    tools = [s["tool"] for s in r["tool_calls"]]
    assert "search_manuals_tool" in tools, tools
    assert r["sources"] and any(s.get("manufacturer") == "Grundfos" for s in r["sources"])
    assert r["answer"] and "Grundfos" in r["answer"]


def test_vlm_describes_a_manual_figure():
    from src.multimodal.image_describer import analyse_query_image
    from src.retrieval import hybrid
    from src.utils.paths import existing_project_file

    fig = hybrid.image_search("technicien", query="centrifugal pump", k=1, families=["pumps"])[0]
    text = analyse_query_image(existing_project_file(fig["image"]), "Que montre cette figure ?")
    assert isinstance(text, str) and len(text) > 20


# Aucune de ces questions ne vient des 150 scénarios d'évaluation.
@pytest.mark.parametrize("question", [
    # courtes ou incomplètes
    "Jeu radial ?", "Fuite au presse-étoupe", "Comment se débarrasser des déchets dangereux ?",
    # comparaisons de machines
    "Comment la machine à piston se différencie-t-elle de la machine à vis ?",
    "Pompe centrifuge ou volumétrique : quelle différence ?",
    # composants, matériaux, outils
    "Quelle est la couleur de la graisse sur les barres de cage ?", "À quoi sert un filtre à charbon actif ?",
    "Quelle est la température maximale d'utilisation de l'éprouvette ?",
    "Pourquoi les fusibles ou les relais de surcharge se déclenchent-ils ?",
    "Que faire de l'huile usagée ?", "Où stocker les produits inflammables ?",
])
def test_technical_questions_are_not_classified_off_topic(question):
    from src.rag.chain import is_maintenance_question

    assert is_maintenance_question(question) is True


@pytest.mark.parametrize("question", [
    "Quelle est la capitale du Canada ?", "Comment faire cuire un œuf dur ?", "Qui a écrit Hamlet ?",
    "Comment installer Python sur Windows ?", "Quels sont les symptômes de la grippe ?", "What is 17 times 23?",
])
def test_unrelated_questions_are_classified_off_topic(question):
    from src.rag.chain import is_maintenance_question

    assert is_maintenance_question(question) is False


def test_valid_question_gets_a_sourced_answer_instead_of_a_refusal():
    from src.rag.chain import answer_question

    a = answer_question("Que vérifier si la pompe Grundfos CR ne démarre pas ?", {"email": "pytest", "role": "technicien"})
    assert a.grounded and "Grundfos" in {c.manufacturer for c in a.citations}, a.answer


def test_comparison_of_machines_passes_the_off_topic_check():
    """Score faible, question valable : elle doit atteindre Qwen3 au lieu d'être refusée par le contrôle du sujet.
    (Qwen3 peut ensuite juger les sources insuffisantes : limite notée dans FINALIZATION_REPORT.md.)"""
    from src.rag.chain import answer_question

    a = answer_question("Comment la machine à piston se différencie-t-elle de la machine à vis ?",
                        {"email": "pytest", "role": "technicien"})
    assert "llm_ms" in a.latency_ms and "(Grundfos, Atlas Copco, SKF)" not in a.answer, a.answer


@pytest.mark.parametrize("question", [
    "Comment faire cuire un œuf dur ?",
    "Quelle huile mettre dans le moteur d'une Renault Clio ?",      # technique, mais absent des trois manuels
])
def test_question_without_answer_in_the_manuals_gets_no_citation(question):
    from src.rag.chain import answer_question

    a = answer_question(question, {"email": "pytest", "role": "technicien"})
    assert not a.grounded and not a.citations and a.uncertainty == "elevee", a.answer
