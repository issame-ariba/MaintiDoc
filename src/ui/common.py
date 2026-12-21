"""Éléments d'interface Streamlit partagés par les pages MaintiDoc."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.utils.paths import existing_project_file

UNCERTAINTY = {"faible": ("Confiance élevée", "green"), "moyenne": ("Confiance moyenne", "orange"),
               "elevee": ("Incertitude élevée", "red")}


def current_user() -> dict:
    from src.security.auth import get_current_user

    user = get_current_user()
    if not user:
        st.error("Session expirée : reconnectez-vous.")
        st.stop()
    return user


def render_image(path, caption: str = "", width="stretch") -> bool:
    """Afficher une image du corpus ; un fichier absent n'interrompt jamais la page."""
    resolved = existing_project_file(path)
    if resolved is None:
        name = Path(str(path).replace("\\", "/")).name if path else "fichier inconnu"
        st.caption(f":material/broken_image: Image indisponible : {name}")
        return False
    try:
        st.image(str(resolved), caption=caption or None, width=width)
        return True
    except Exception as exc:                        # fichier corrompu, format non supporté…
        st.caption(f":material/broken_image: Image illisible ({exc.__class__.__name__}) : {resolved.name}")
        return False


def page_label(item: dict) -> str:
    """« page 79 du PDF (n° imprimé 75) », ou un aveu explicite si la page n'a pas pu être établie."""
    if not item.get("page"):
        return "page non établie"
    printed = item.get("page_label")
    return f"page {item['page']} du PDF" + (f" (n° imprimé {printed})" if printed else "")


def render_citations(citations: list[dict]) -> None:
    if not citations:
        return
    with st.expander(f"Sources citées ({len(citations)})", icon=":material/menu_book:"):
        for c in citations:
            with st.container(border=True):
                st.markdown(f"**{c.get('source_id', '')} · {c.get('manufacturer') or ''} — {c.get('title')}**  \n"
                            f"Version {c.get('version') or 'n/a'} · **{page_label(c)}** · {c.get('type')}")
                st.caption(c.get("excerpt") or "")


def render_figures(images: list[dict], limit: int = 4) -> None:
    files = [i for i in images if existing_project_file(i.get("path") or i.get("image"))][:limit]
    if not files:
        return
    st.markdown("**Figures des pages citées**")
    cols = st.columns(min(len(files), 4))
    for col, img in zip(cols, files):
        with col:
            render_image(img.get("path") or img.get("image"), f"page {img.get('page')}")


def render_answer(answer: dict) -> None:
    """Réponse RAG structurée : badge de confiance, citations vérifiées, figures."""
    if not answer:
        return
    label, color = UNCERTAINTY.get(answer.get("uncertainty", "elevee"), UNCERTAINTY["elevee"])
    badges = [f":{color}-badge[{label}]"]
    badges.append(":green-badge[:material/verified: Réponse sourcée]" if answer.get("grounded")
                  else ":gray-badge[Aucune citation vérifiée]")
    st.markdown(" ".join(badges))
    render_citations(answer.get("citations") or [])
    render_figures(answer.get("images") or [])


def render_draft(draft: dict) -> None:
    if not draft or draft.get("error"):
        return
    with st.container(border=True):
        st.markdown(f"**:material/edit_note: Proposition de ticket #{draft['id']} — {draft['equipment_id']}** "
                    f"· :orange-badge[{draft.get('status_label', 'BROUILLON')}]")
        st.markdown(f"**{draft['title']}**")
        for label, key in (("Symptômes", "symptoms"), ("Diagnostic proposé", "diagnosis"),
                           ("Cause possible", "probable_cause"), ("Action recommandée", "recommended_action")):
            if draft.get(key):
                st.markdown(f"*{label}* : {draft[key]}")
        st.caption("À relire : soumettez-la (ou annulez-la) ci-dessous ou depuis la page Tickets. "
                   "Un responsable humain décidera.")
