import streamlit as st

from src.maintenance import conversations
from src.ui.common import current_user

user = current_user()

st.title("Conversations", anchor=False)
st.caption("Vos échanges avec l'assistant sont enregistrés dans PostgreSQL (visibles uniquement par vous).")

try:
    threads = conversations.list_threads(user["email"])
except Exception as exc:
    st.error(f"Historique indisponible : {exc}")
    st.stop()

if not threads:
    st.info("Aucune conversation enregistrée pour l'instant.")

for th in threads:
    with st.container(border=True, horizontal=True, vertical_alignment="center"):
        st.markdown(f"**{th['first_question'][:120] or '(sans question)'}**  \n"
                    f"{th['messages']} message(s) · dernière activité {th['last']}")
        if st.button("Rouvrir", key=f"open_{th['thread_id']}", icon=":material/open_in_new:"):
            st.session_state.messages = conversations.load_thread(user["email"], th["thread_id"])
            st.session_state.thread_id = th["thread_id"]
            st.switch_page("app_pages/assistant.py")
