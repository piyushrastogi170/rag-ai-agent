from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    DATA_DIR,
    VECTOR_DB_PATH,
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP
)


def ingest_documents():

    # 1. Load PDF documents
    print("\n[1] Loading PDF documents...")

    documents = []

    for pdf in DATA_DIR.glob("*.pdf"):
        loader = PyPDFLoader(str(pdf))
        documents.extend(loader.load())

        print(f"Loaded: {pdf.name}")

    documents = [
        doc for doc in documents
        if doc.page_content.strip()
    ]

    if not documents:
        print("No readable PDF found in data folder.")
        return

    print(f"Total readable pages: {len(documents)}")

    # 2. Split text into chunks
    print("\n[2] Splitting documents...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(documents)

    print(f"Total chunks: {len(chunks)}")

    print("\nSample chunk:")
    print(chunks[0].page_content)

    # 3. Load embedding model
    print("\n[3] Loading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"}
    )

    # 4. Generate vectors
    print("\n[4] Generating embeddings...")

    vector_db = FAISS.from_documents(
        chunks,
        embeddings
    )

    # 5. Save vector database
    print("\n[5] Saving vector database...")

    vector_db.save_local(str(VECTOR_DB_PATH))

    print(f"Total vectors: {vector_db.index.ntotal}")
    print(f"Vector dimensions: {vector_db.index.d}")

    print("\nIngestion completed successfully!")


if __name__ == "__main__":
    ingest_documents()