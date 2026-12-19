
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_store"

# Model configuration
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "panama_papers"


def load_chunks():
    """Load processed chunks from JSONL."""

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def load_embedding_model():
    """Load the Sentence Transformer model."""

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Embedding model loaded!")

    return model


def create_vector_database():
    """Create a persistent ChromaDB collection."""

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    # Rebuild the collection to avoid duplicate IDs
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return client, collection


def generate_and_store_embeddings(chunks, model, collection):
    """Generate embeddings and store them in ChromaDB."""

    total_chunks = len(chunks)
    batch_size = 100

    for start in range(0, total_chunks, batch_size):

        batch = chunks[start:start + batch_size]

        texts = [chunk["text"] for chunk in batch]

        ids = [chunk["chunk_id"] for chunk in batch]

        # Convert text into numerical vectors
        embeddings = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        metadatas = []

        for chunk in batch:
            metadatas.append({
                "document_id": chunk["document_id"],
                "title": chunk["title"],
                "document_type": chunk["document_type"],
                "reference_date": chunk["reference_date"],
                "source_urls": chunk["source_urls"]
            })

        collection.add(
            ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(
            f"Stored {min(start + batch_size, total_chunks)}"
            f"/{total_chunks} chunks"
        )

    print("\nAll embeddings stored successfully!")


def main():

    print("Loading chunks...")

    chunks = load_chunks()

    print(f"Total chunks loaded: {len(chunks)}")

    model = load_embedding_model()

    print("\nCreating vector database...")

    client, collection = create_vector_database()

    print("\nGenerating embeddings and storing vectors...")

    generate_and_store_embeddings(
        chunks,
        model,
        collection
    )

    print("\nVector database information:")
    print("Collection:", collection.name)
    print("Stored vectors:", collection.count())
    print("Database location:", VECTOR_DB_DIR)


if __name__ == "__main__":
    main()
