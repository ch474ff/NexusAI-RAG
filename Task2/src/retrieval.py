
from pathlib import Path

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from ingest import load_documents, split_documents


DB_DIR = Path("vector_db")
COLLECTION_NAME = "nexusai_documents"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def create_vector_store():
    """Rebuild the ChromaDB collection using the current document corpus."""

    documents = load_documents()
    chunks = split_documents(documents)

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Remove the previous collection to prevent duplicate ingestion.
    client = chromadb.PersistentClient(path=str(DB_DIR))

    existing_collections = [
        collection.name for collection in client.list_collections()
    ]

    if COLLECTION_NAME in existing_collections:
        client.delete_collection(name=COLLECTION_NAME)
        print("Deleted existing ChromaDB collection.")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_DIR),
    )

    print(f"Stored {len(chunks)} chunks in ChromaDB.")
    print("Vector database rebuilt successfully.")

    return vector_store


if __name__ == "__main__":
    create_vector_store()
