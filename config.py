import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "qwen/qwen3.8-27b"
)

EMBEDDING_MODEL = (
    "sentence-transformers/all-MiniLM-L6-v2"
)

DATA_DIR = BASE_DIR / "data"

VECTOR_DB_PATH = BASE_DIR / "vector_store"

CHUNK_SIZE = 500
CHUNK_OVERLAP = 100

TOP_K = 4