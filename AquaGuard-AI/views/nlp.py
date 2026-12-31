import streamlit as st

from src.nlp.documents import process
from src.utils import app_state as S

st.title("Report Intelligence")
files = st.file_uploader("Upload CGWB or water reports", type=["pdf", "txt", "docx"],
                         accept_multiple_files=True)
if files and st.button("Process documents"):
    done = []
    with st.spinner("Extracting..."):
        for f in files:
            try:
                done.append(process(f.name, f.getvalue(), S.districts()))
            except Exception as exc:
                st.error(f"{f.name}: {exc}")
    if done:
        st.session_state.docs = done
        st.success(f"{len(done)} document(s) processed. The assistant now uses these.")
for doc in S.documents():
    with st.expander(f"{doc['name']} ({len(doc['pages'])} page(s))", expanded=True):
        st.markdown("**Summary** (extracted sentences)")
        for sentence in doc["summary"]:
            st.markdown(f"- {sentence}")
        st.markdown("**Keywords:** " + ", ".join(doc["keywords"]))
        st.json(doc["entities"])
