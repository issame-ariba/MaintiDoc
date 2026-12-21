"""
Analyse d'une photographie d'équipement (Étape 2 — L2.1 / L2.6).

    photo ─▶ VLM local (Qwen2.5-VL via Ollama) : lecture des textes visibles,
             identifiant d'équipement, code affiché, voyants allumés
          ─▶ recherche image -> figures (CLIP) + recherche texte (BGE-M3)
          ─▶ réponse documentaire sourcée (src.rag.chain)
             OU demande de clarification si l'équipement reste ambigu.

Critère de validation de l'Étape 2 : « une photographie d'équipement donne lieu
à une réponse documentaire sourcée ou à une clarification explicite en cas
d'ambiguïté ».
"""

from __future__ import annotations

import re
import time
from pathlib import Path

from src.config import VLM_MODEL
from src.rag.chain import answer_question, detect_equipment
from src.rag.schemas import ImageReference, MaintiDocAnswer, PhotoAnalysis

VLM_PROMPT = """You are inspecting a photo taken by an industrial maintenance technician
(pump, compressor, bearing, control panel or a figure from a manual).
Answer with exactly these 5 lines, copying visible text EXACTLY as written:
EQUIPMENT_ID: <equipment identifier printed on the equipment, e.g. PMP-101, or NONE>
EQUIPMENT_TYPE: <type of equipment or component shown, e.g. centrifugal pump, bearing, compressor, or NONE>
DISPLAY: <text or code shown on a display, or NONE>
LIT_INDICATORS: <labels of lit indicator lights, comma separated, or NONE>
DESCRIPTION: <one or two sentences describing the component and any visible damage, leak, wear or corrosion>"""

DISPLAY_RE = re.compile(r"\b([AEF]\d{2})\b")
AMBIGUITY_GAP = 0.02


def analyze_photo(image_path: str | Path) -> PhotoAnalysis:
    from src.multimodal.image_describer import ask_vlm

    raw = ask_vlm(image_path, VLM_PROMPT, max_tokens=160, timeout=300)
    fields = {}
    for line in raw.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            fields[key.strip().upper().replace(" ", "_")] = val.strip()
    eq = detect_equipment(fields.get("EQUIPMENT_ID", "")) or detect_equipment(raw)
    disp = fields.get("DISPLAY", "")
    m = DISPLAY_RE.search(disp.upper()) if disp else None
    lit = [x.strip() for x in fields.get("LIT_INDICATORS", "").split(",")
           if x.strip() and x.strip().upper() != "NONE"]
    etype = fields.get("EQUIPMENT_TYPE", "")
    desc = fields.get("DESCRIPTION", raw[:400])
    if etype and etype.upper() != "NONE":
        desc = f"{etype}. {desc}"
    return PhotoAnalysis(description=desc, equipment_id=eq,
                         display_code=m.group(1) if m else None, lit_indicators=lit, vlm_model=VLM_MODEL)


def answer_photo(image_path: str | Path, user: dict, question: str = "", *,
                 analysis: PhotoAnalysis | None = None, rerank: str | None = None, llm=None) -> MaintiDocAnswer:
    from src.retrieval import hybrid

    t0 = time.perf_counter()
    t = time.perf_counter()
    analysis = analysis or analyze_photo(image_path)
    vlm_ms = round((time.perf_counter() - t) * 1000)
    equipment = detect_equipment(question) or analysis.equipment_id
    img_hits = hybrid.image_search(user["role"], image_path=image_path, k=5)
    figure_refs = [ImageReference(figure_id=h["figure_id"], doc_id=h["doc_id"], page=int(h["page"]),
                                  path=h["image"], caption=h.get("caption", "")[:200]) for h in img_hits[:3]]

    if not equipment and not analysis.display_code:
        eqs = [h.get("equipment_id") for h in img_hits if h.get("equipment_id")]
        top = img_hits[:2]
        ambiguous = (len(set(eqs[:3])) > 1 and len(top) == 2
                     and top[0]["score"] - top[1]["score"] < AMBIGUITY_GAP)
        if ambiguous or (not img_hits and not analysis.description):
            cands = list(dict.fromkeys(eqs[:3]))
            return MaintiDocAnswer(
                answer="Je ne peux pas identifier l'équipement avec certitude sur la photo "
                       f"(panneaux visuellement proches : {', '.join(cands) or 'aucun'}).",
                images=figure_refs, needs_clarification=True,
                clarification_question="Quel est l'identifiant de l'équipement (plaque signalétique, ex. "
                                       "PMP-101) ou le code affiché sur l'écran ?",
                uncertainty="elevee",
                latency_ms={"vlm_ms": vlm_ms, "total_ms": round((time.perf_counter() - t0) * 1000)})
        equipment = eqs[0] if eqs else None

    parts = [question.strip() or "Quelles opérations d'inspection ou de maintenance recommande le manuel pour ce composant ?"]
    if analysis.lit_indicators:
        parts.append(f"Voyants allumés : {', '.join(analysis.lit_indicators)}.")
    if analysis.display_code:
        parts.append(f"Code affiché : {analysis.display_code}.")
    if equipment:
        parts.append(f"Équipement : {equipment}.")
    ans = answer_question(" ".join(parts), user, equipment_id=equipment, rerank=rerank,
                          extra_context=analysis.description, llm=llm)
    # Figures visuellement proches de la photo d'abord, puis figures des pages citées
    seen = {f.path for f in figure_refs}
    ans.images = figure_refs + [i for i in ans.images if i.path not in seen]
    ans.latency_ms = {**ans.latency_ms, "vlm_ms": vlm_ms, "total_ms": round((time.perf_counter() - t0) * 1000)}
    return ans
