from langchain_core.tools import tool

from rag import generate_answer
from web_search import web_search
from browser import read_webpage


@tool
def search_notes(question: str) -> str:
    """Answer questions using local PDF notes."""

    return generate_answer(question)


@tool
def summarize_topic(topic: str) -> str:
    """Summarize a topic using local PDF notes."""

    return generate_answer(
        f"Summarize {topic} in simple language."
    )


@tool
def generate_quiz(topic: str) -> str:
    """Generate MCQs using local PDF notes."""

    return generate_answer(
        f"Generate 5 MCQs with answers on {topic}."
    )


tools = [
    search_notes,
    summarize_topic,
    generate_quiz,
    web_search,
    read_webpage
]