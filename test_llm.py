from langchain_groq import ChatGroq
from config import GROQ_API_KEY, GROQ_MODEL

if not GROQ_API_KEY:
    raise ValueError("Groq API key not found")

llm = ChatGroq(
    model=GROQ_MODEL,
    api_key=GROQ_API_KEY,
    temperature=0
)

response = llm.invoke(
    "What is RAG in artificial intelligence?"
)

print(response.content)