import streamlit as st

from src.maintenance import approval
from src.maintenance import tickets as tk
from src.security.permissions import AuthorizationError
from src.ui.common import current_user

user = {**current_user(), "channel": "web"}

st.title("Tickets d'intervention", anchor=False)
st.caption("Workflow : BROUILLON → EN ATTENTE DE VALIDATION → VALIDÉ / REFUSÉ. "
           "La décision appartient à un responsable humain ; l'IA ne valide jamais ses propositions.")

if user["role"] not in tk.AUTHOR_ROLES:
    st.info("Votre rôle (lecture seule) ne permet pas de consulter ni de préparer des tickets.",
            title="Accès en lecture seule", icon=":material/lock:")
    st.stop()

BADGE = {tk.BROUILLON: "gray", tk.EN_ATTENTE: "orange", tk.VALIDE: "green", tk.REFUSE: "red", tk.ANNULE: "gray"}


def run(action, *args, success: str = "", **kwargs):
    try:
        result = action(*args, **kwargs)
        if success:
            st.toast(success, icon=":material/check_circle:")
        tr = result.get("transmission") if isinstance(result, dict) else None
        if tr:
            st.session_state["last_transmission"] = tr
        st.rerun()
    except AuthorizationError as exc:
        st.error(str(exc), icon=":material/block:")
    except ValueError as exc:
        st.warning(str(exc))


try:
    machines = tk.list_equipment(user)
    all_tickets = tk.list_tickets(user)
except Exception as exc:
    st.error(f"Base de maintenance indisponible : {exc}")
    st.stop()

tr = st.session_state.pop("last_transmission", None)
if tr:
    if tr.get("work_order"):
        st.success(f"Ordre de travail **{tr['work_order']}** créé par le service de maintenance (outil MCP "
                   f"create_ticket, jeton d'approbation vérifié).", icon=":material/assignment_turned_in:")
    else:
        st.warning(f"Ticket validé mais non transmis au service de maintenance : {tr.get('message', tr)}. "
                   "Utilisez « Transmettre » plus tard.", icon=":material/cloud_off:")

counts = {s: sum(t["status"] == s for t in all_tickets) for s in tk.STATUSES}
with st.container(horizontal=True):
    for s in tk.STATUSES:
        st.metric(tk.STATUS_LABELS[s], counts[s], border=True)

# ---------------------------------------------------------------- création
with st.expander("Préparer un nouveau ticket", icon=":material/add_task:", expanded=not all_tickets):
    if not machines:
        st.warning("Aucun équipement dans votre périmètre.")
    else:
        with st.form("new_ticket", clear_on_submit=True):
            c1, c2 = st.columns([2, 1])
            eq = c1.selectbox("Équipement", [m["code"] for m in machines],
                              format_func=lambda c: f"{c} — {next(m['nom'] for m in machines if m['code'] == c)}")
            prio = c2.selectbox("Priorité", tk.PRIORITIES, index=1)
            title = st.text_input("Titre", max_chars=120)
            desc = st.text_area("Description du problème", max_chars=2000)
            symptoms = st.text_area("Symptômes", max_chars=1000)
            c3, c4 = st.columns(2)
            diagnosis = c3.text_area("Diagnostic proposé", max_chars=1500)
            cause = c4.text_area("Cause possible", max_chars=1000)
            action = st.text_area("Action recommandée", max_chars=1500)
            src = st.text_input("Sources documentaires (ex. Grundfos p. 23 ; SKF p. 62)", max_chars=300)
            if st.form_submit_button("Enregistrer le brouillon", icon=":material/save:", type="primary"):
                sources = []
                for part in [p.strip() for p in src.split(";") if p.strip()]:
                    doc, _, page = part.rpartition("p.")
                    if page.strip().isdigit():
                        sources.append({"document": doc.strip(), "manufacturer": doc.strip(), "page": int(page)})
                run(tk.create_ticket, user, eq, title=title, description=desc, symptoms=symptoms, diagnosis=diagnosis,
                    probable_cause=cause, recommended_action=action, sources=sources, priority=prio,
                    success="Brouillon enregistré")

# ---------------------------------------------------------------- liste
FILTERS = {"all": "Tous", **{s: tk.STATUS_LABELS[s] for s in tk.STATUSES}}
default_filter = tk.EN_ATTENTE if user["role"] == "responsable" and counts[tk.EN_ATTENTE] else "all"
flt = st.segmented_control("Filtrer", list(FILTERS), format_func=FILTERS.get, default=default_filter,
                           key="ticket_filter", required=True)
shown = [t for t in all_tickets if flt == "all" or t["status"] == flt]
if not shown:
    st.info("Aucun ticket pour ce filtre.")

for t in shown:
    with st.container(border=True):
        origin = " · :violet-badge[:material/smart_toy: Proposé par l'IA]" if t["origin"] == "agent_ia" else ""
        st.markdown(f"**#{t['id']} · {t['equipment_id']} — {t['title']}**  \n"
                    f":{BADGE.get(t['status'], 'gray')}-badge[{t['status_label']}] · priorité `{t['priority']}`"
                    f"{origin}")
        st.caption(f"Créé le {t['created_at']} par {t['created_by']}"
                   + (f" · soumis le {t['submitted_at']}" if t.get("submitted_at") else "")
                   + (f" · décision par {t['decided_by']} le {t['decided_at']}" if t.get("decided_by") else ""))
        with st.expander("Détails", expanded=t["status"] == tk.EN_ATTENTE and user["role"] == "responsable"):
            st.markdown(f"**Description** : {t['description']}")
            for label, key in (("Symptômes", "symptoms"), ("Diagnostic proposé", "diagnosis"),
                               ("Cause possible", "probable_cause"), ("Action recommandée", "recommended_action")):
                st.markdown(f"**{label}** : {t.get(key) or '—'}")
            if t["sources"]:
                st.markdown("**Sources documentaires** : " + " ; ".join(
                    f"{s.get('manufacturer') or s.get('document')} p. {s.get('page') or '?'}" for s in t["sources"]))
            if t.get("decision_comment"):
                st.markdown(f"**Motif de la décision** : {t['decision_comment']}")
            st.caption(f"Date : {t['created_at']} · Statut : {t['status_label']} · Empreinte "
                       f"`{t['content_hash'][:12]}…`")

        mine = t["created_by"] == user["email"]
        if t["status"] == tk.BROUILLON and (mine or user["role"] == "responsable"):
            with st.container(horizontal=True):
                if st.button("Soumettre pour validation", key=f"submit_{t['id']}", icon=":material/send:",
                             type="primary"):
                    run(tk.submit_ticket, user, t["id"], success=f"Ticket #{t['id']} soumis")
                with st.popover("Modifier", icon=":material/edit:"):
                    with st.form(f"edit_{t['id']}"):
                        new = {k: st.text_area(lbl, t.get(k) or "", key=f"{k}_{t['id']}")
                               for k, lbl in (("title", "Titre"), ("description", "Description"),
                                              ("symptoms", "Symptômes"), ("diagnosis", "Diagnostic"),
                                              ("probable_cause", "Cause possible"),
                                              ("recommended_action", "Action recommandée"))}
                        if st.form_submit_button("Enregistrer"):
                            run(tk.update_ticket, user, t["id"], **new, success="Brouillon modifié")
                if st.button("Annuler", key=f"cancel_{t['id']}", icon=":material/delete:"):
                    run(tk.cancel_ticket, user, t["id"], success=f"Brouillon #{t['id']} annulé")
        elif t["status"] == tk.EN_ATTENTE:
            if user["role"] != "responsable":
                st.caption(":material/hourglass_top: En attente de la décision d'un responsable.")
            elif mine:
                st.caption(":material/block: Séparation des tâches : un autre responsable doit décider de ce ticket.")
            else:
                with st.form(f"decide_{t['id']}"):
                    comment = st.text_input("Commentaire (obligatoire en cas de refus)", max_chars=500)
                    st.caption(f"Décision de {user['email']} sur le contenu affiché ci-dessus.")
                    c1, c2 = st.columns(2)
                    ok = c1.form_submit_button("Valider", icon=":material/check:", type="primary", width="stretch")
                    ko = c2.form_submit_button("Refuser", icon=":material/close:", width="stretch")
                if ok:
                    run(approval.validate_and_transmit, user, t["id"], comment, t["content_hash"],
                        success=f"Ticket #{t['id']} validé")
                if ko:
                    run(tk.refuse_ticket, user, t["id"], comment, t["content_hash"],
                        success=f"Ticket #{t['id']} refusé")
        elif t["status"] == tk.VALIDE:
            if t.get("work_order"):
                st.caption(f":material/assignment_turned_in: Ordre de travail **{t['work_order']}** "
                           f"transmis le {t['transmitted_at']}.")
            elif t.get("decided_by") == user["email"]:
                if st.button("Transmettre au service de maintenance (MCP)", key=f"tr_{t['id']}",
                             icon=":material/cloud_upload:"):
                    run(approval.retransmit, user, t["id"], success="Transmission demandée")
            else:
                st.caption(":material/cloud_off: Validé, pas encore transmis au service de maintenance.")
        elif t["status"] == tk.REFUSE and mine:
            if st.button("Reprendre en brouillon", key=f"revise_{t['id']}", icon=":material/undo:"):
                run(tk.revise_ticket, user, t["id"], success="Ticket repassé en brouillon")

        if st.toggle("Journal des transitions", key=f"ev_{t['id']}"):
            st.dataframe(tk.ticket_events(user, t["id"]), hide_index=True)
