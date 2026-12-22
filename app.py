import streamlit as st
from pathlib import Path

from agent import run_agent
from ingest import ingest_documents
from retriever import get_vector_db

from config import (
    DATA_DIR,
    VECTOR_DB_PATH,
    GROQ_MODEL
)


# Page configuration
st.set_page_config(
    page_title="StudyAI",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load CSS
css_path = Path(__file__).parent / "style.css"

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text()}</style>",
        unsafe_allow_html=True
    )


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None


DATA_DIR.mkdir(exist_ok=True)


def vector_store_ready():

    return (
        (VECTOR_DB_PATH / "index.faiss").exists()
        and
        (VECTOR_DB_PATH / "index.pkl").exists()
    )


# ==========================
# SIDEBAR
# ==========================

with st.sidebar:

    st.title("✦ StudyAI")

    st.caption("Your intelligent study assistant")

    if st.button(
        "＋ New Chat",
        use_container_width=True
    ):

        st.session_state.messages = []
        st.session_state.pending_prompt = None

        st.rerun()

    st.divider()

    st.subheader("Knowledge Base")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if uploaded_files:

        if st.button(
            "Process Documents",
            use_container_width=True,
            type="primary"
        ):

            with st.spinner("Processing PDFs..."):

                try:

                    for uploaded_file in uploaded_files:

                        filename = Path(
                            uploaded_file.name
                        ).name

                        file_path = DATA_DIR / filename

                        file_path.write_bytes(
                            uploaded_file.getbuffer()
                        )

                    ingest_documents()

                    # Clear old cached vector database
                    get_vector_db.cache_clear()

                    if vector_store_ready():

                        st.success(
                            "Documents processed!"
                        )

                    else:

                        st.error(
                            "Vector database not created."
                        )

                except Exception as error:

                    st.error(str(error))

    st.divider()

    st.subheader("Available Documents")

    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if pdf_files:

        for pdf in pdf_files:

            st.text(f"📄 {pdf.name}")

    else:

        st.caption("No documents uploaded")

    st.divider()

    st.subheader("System Status")

    if vector_store_ready():

        st.markdown(
            '<span class="status-online">'
            '● Vector database available'
            '</span>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<span class="status-offline">'
            '● Vector database not found'
            '</span>',
            unsafe_allow_html=True
        )

    st.write("LLM Provider: Groq")

    st.caption(f"Model: {GROQ_MODEL}")

    st.write("Vector Store: FAISS")

    st.write("Agent: LangGraph")

    st.divider()

    st.subheader("Agent Capabilities")

    st.markdown("""
    - 📚 PDF Question Answering
    - 🌐 Web Search
    - 🔎 Webpage Reading
    - 📝 Topic Summarization
    - 🎯 Quiz Generation
    """)

    st.caption("Version 1.0")


# ==========================
# MAIN INTERFACE
# ==========================

st.title("AI Study Assistant")

st.caption(
    "Agentic RAG • Groq • LangGraph • FAISS"
)


# Welcome screen
if not st.session_state.messages:

    st.markdown(
        """
        <div class="hero">
            <div class="hero-icon">✦</div>
            <h1>What are we learning today?</h1>
            <p>
                Ask your documents, explore the web,
                and learn smarter.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📚 Explain a topic from my notes",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Explain the main topics "
                "covered in my notes."
            )

        if st.button(
            "🎯 Generate practice questions",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Generate 5 MCQs from my notes."
            )

    with col2:

        if st.button(
            "🌐 Search latest AI developments",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Search the web for the latest "
                "developments in artificial intelligence."
            )

        if st.button(
            "📝 Summarize my notes",
            use_container_width=True
        ):

            st.session_state.pending_prompt = (
                "Summarize the main topics in my notes."
            )


# Display chat history
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# User input
prompt = st.chat_input(
    "Ask anything from your notes or the web..."
)


if st.session_state.pending_prompt:

    prompt = st.session_state.pending_prompt

    st.session_state.pending_prompt = None


# Process user question
if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):

        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner(
            "Agent is analyzing your request..."
        ):

            try:

                response = run_agent(prompt)

            except Exception as error:

                response = (
                    f"Unable to complete request: {error}"
                )

        st.markdown(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response
        }
    )

    st.rerun()