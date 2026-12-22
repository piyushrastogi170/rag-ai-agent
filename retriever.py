from functools import lru_cache
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL,
    VECTOR_DB_PATH,
    TOP_K
)


@lru_cache(maxsize=1)
def get_vector_db():

    print("Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )

    print("Loading FAISS vector database...")

    vector_db = FAISS.load_local(
        str(VECTOR_DB_PATH),
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db


def retrieve_documents(question):

    vector_db = get_vector_db()

    documents = vector_db.similarity_search(
        question,
        k=TOP_K
    )

    return documents


if __name__ == "__main__":

    question = input("\nEnter your question: ")

    documents = retrieve_documents(question)

    for i, doc in enumerate(documents, 1):

        print(f"\n========== Result {i} ==========")

        print(
            "Source:",
            Path(doc.metadata.get("source", "Unknown")).name
        )

        print(
            "Page:",
            doc.metadata.get("page", 0) + 1
        )

        print("\nContent:")
        print(doc.page_content)