import streamlit as st

from src.genai.llm import answer_question, available
from src.utils import app_state as S

st.title("Knowledge Assistant")
with st.sidebar:
    size = st.slider("Chunk size (words)", 60, 300, 120, 20)
    overlap = st.slider("Overlap", 0, 50, 30, 10)
index = S.index(size, overlap)
if index is None:
    st.info("Upload documents on the Report Intelligence page first.")
    st.stop()
st.caption(f"Retrieval: {index.backend} · Gemini: {'on' if available() else 'off (passages only)'}")
history = st.session_state.setdefault("chat", [])
for item in history:
    with st.chat_message(item["role"]):
        st.write(item["text"])
if question := st.chat_input("Ask about the uploaded reports"):
    st.chat_message("user").write(question)
    passages = index.search(question)
    result = answer_question(question, passages)
    with st.chat_message("assistant"):
        st.caption(result["mode"])
        st.write(result["answer"])
        for i, p in enumerate(passages, 1):
            with st.expander(f"[{i}] {p['document']}, page {p['page']} (score {p['score']:.2f})"):
                st.write(p["text"])
    history += [{"role": "user", "text": question}, {"role": "assistant", "text": result["answer"]}]
