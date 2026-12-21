"""
Sorties structurées Pydantic (Étape 2 — citations, incertitude, clarification).

Le LLM ne produit que ``LLMDraftAnswer`` (texte + identifiants S1, S2… des
sources qu'il cite + incertitude + éventuelle question de clarification).
La réponse finale ``MaintiDocAnswer`` est CONSTRUITE par le code à partir des
sources réellement récupérées : un identifiant cité qui n'existe pas est
écarté, si bien que chaque citation renvoie toujours à un document, une
version et une page réellement accessibles à l'utilisateur.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

Uncertainty = Literal["faible", "moyenne", "elevee"]


class LLMDraftAnswer(BaseModel):
    """Format demandé au LLM (JSON schema imposé à Ollama)."""

    answer: str = Field(description="Réponse en français, fondée uniquement sur les sources.")
    cited_sources: list[str] = Field(default_factory=list,
                                     description="Identifiants des sources utilisées, ex. ['S1','S3'].")
    uncertainty: Uncertainty = Field(description="faible si les sources répondent explicitement, "
                                                 "moyenne si partiellement, elevee sinon.")
    needs_clarification: bool = Field(default=False,
                                      description="true si la question est ambiguë (équipement non identifié…).")
    clarification_question: str | None = Field(default=None)


class Citation(BaseModel):
    source_id: str
    doc_id: str
    title: str
    manufacturer: str | None = None
    version: str | None = None
    page: int | None = Field(description="Page physique du PDF ; None si elle n'a pas pu être établie.")
    page_label: str | None = Field(default=None, description="Numéro imprimé sur la page, s'il diffère.")
    type: Literal["texte", "tableau", "description_image"]
    excerpt: str = Field(max_length=400)


class ImageReference(BaseModel):
    figure_id: str
    doc_id: str
    page: int
    path: str
    caption: str = ""


class DocumentRef(BaseModel):
    doc_id: str
    title: str
    manufacturer: str | None = None
    version: str | None = None
    pages: list[int]


class MaintiDocAnswer(BaseModel):
    """Réponse finale renvoyée par l'API, le Web et le bot."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    documents: list[DocumentRef] = Field(default_factory=list)
    images: list[ImageReference] = Field(default_factory=list)
    uncertainty: Uncertainty = "elevee"
    needs_clarification: bool = False
    clarification_question: str | None = None
    grounded: bool = Field(default=False, description="Au moins une citation vérifiée.")
    safety_notice: str = ("MaintiDoc ne pilote aucun équipement et ne garantit aucun diagnostic : "
                          "toute intervention reste sous la responsabilité d'un technicien habilité.")
    model: str | None = None
    latency_ms: dict = Field(default_factory=dict)

    @field_validator("clarification_question")
    @classmethod
    def _strip(cls, v):
        return v.strip() if isinstance(v, str) and v.strip() else None

    @property
    def pages(self) -> list[tuple[str, int]]:
        return [(c.doc_id, c.page) for c in self.citations]


class PhotoAnalysis(BaseModel):
    """Lecture d'une photographie par le VLM (avant recherche documentaire)."""

    description: str
    equipment_id: str | None = None
    display_code: str | None = None
    lit_indicators: list[str] = Field(default_factory=list)
    vlm_model: str | None = None


class TicketDraftProposal(BaseModel):
    """Brouillon de ticket proposé par l'agent (affiché intégralement avant approbation)."""

    equipment_id: str = Field(pattern=r"^[A-Z]{2,5}-\d{2,5}$")
    title: str = Field(min_length=3, max_length=120)
    description: str = Field(min_length=10, max_length=2000)
    priority: Literal["basse", "moyenne", "haute", "critique"] = "moyenne"
