from datetime import date

import streamlit as st

from src.maintenance import tickets as tk
from src.mcp import client as mcp
from src.ui.common import current_user

user = current_user()

st.title("Historique des interventions", anchor=False)
st.caption("Données servies par le serveur MCP MaintiDoc (identité signée, contrôles de rôle et de périmètre).")

if user["role"] not in tk.AUTHOR_ROLES:
    st.info("Votre rôle (lecture seule) ne permet pas de consulter l'historique.", icon=":material/lock:")
    st.stop()

try:
    machines = tk.list_equipment(user)
except Exception as exc:
    st.error(f"Base de maintenance indisponible : {exc}")
    st.stop()

st.dataframe(machines, hide_index=True, column_config={"code": "Code", "nom": "Équipement", "zone": "Zone",
                                                        "criticite": "Criticité"})

c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
eq = c1.selectbox("Équipement", [""] + [m["code"] for m in machines], format_func=lambda c: c or "Tous")
query = c2.text_input("Recherche dans l'historique (symptôme, action)", placeholder="fuite, filtre, vibration…")

if eq and not query:
    res = mcp.safe_call(mcp.get_equipment_history, user, eq)
else:
    res = mcp.safe_call(mcp.search_interventions, user, query, eq)
if res.get("status") == "ok":
    rows = res.get("interventions", [])
    st.caption(f"{len(rows)} intervention(s) · source : serveur MCP ({mcp.MCP_URL})")
    st.dataframe(rows, hide_index=True)
else:
    st.error(f"MCP : {res.get('message')}", icon=":material/cloud_off:")

with st.expander("Enregistrer une intervention réalisée", icon=":material/add_circle:"):
    with st.form("record_intervention", clear_on_submit=True):
        c1, c2 = st.columns(2)
        r_eq = c1.selectbox("Équipement", [m["code"] for m in machines])
        r_date = c2.date_input("Date", value=date.today(), max_value=date.today())
        symptom = st.text_input("Symptôme constaté", max_chars=500)
        action = st.text_area("Action menée", max_chars=1000)
        tech = st.text_input("Technicien", value=user["email"], max_chars=120)
        if st.form_submit_button("Enregistrer via MCP", icon=":material/save:", type="primary"):
            out = mcp.safe_call(mcp.record_intervention, user, r_eq, r_date.isoformat(), symptom, action, tech)
            if out.get("status") == "recorded":
                st.success(f"Intervention #{out['intervention']['id']} enregistrée sur {r_eq}.")
            else:
                st.error(out.get("message", "Erreur inconnue"))
