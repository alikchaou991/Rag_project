import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.generator import generate_answer

st.set_page_config(page_title="Constitution Tunisienne RAG", page_icon="📘")
st.title("📘 Constitution Tunisienne - RAG")
st.write("Posez une question sur la constitution tunisienne.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Écrivez votre question ici...")

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    result = generate_answer(question)
    answer = result["answer"]
    sources = result["sources"]

    st.session_state.messages.append({"role": "assistant", "content": answer})

    with st.chat_message("assistant"):
        st.markdown(answer)

        if sources:
            with st.expander("Sources utilisées"):
                for i, source in enumerate(sources, start=1):
                    st.markdown(
                        f"**Source {i}** — Page {source['page']}  \n{source['text']}"
                    )