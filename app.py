import streamlit as st

from agent import run_agent
from config import VECTOR_DB_PATH


st.set_page_config(
    page_title="AI Study Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 AI Study Assistant")

st.caption(
    "Powered by Groq, LangGraph and RAG"
)

with st.sidebar:

    st.header("Project Information")

    st.write("LLM: Groq")
    st.write("Vector Database: FAISS")
    st.write("Framework: LangGraph")

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()


if not (VECTOR_DB_PATH / "index.faiss").exists():

    st.error(
        "Vector database not found. "
        "Run python ingest.py first."
    )

    st.stop()


if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


if prompt := st.chat_input("Ask anything from your notes..."):

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Agent is thinking..."):

            try:

                response = run_agent(prompt)

            except Exception as error:

                response = f"Error: {error}"

        st.markdown(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )