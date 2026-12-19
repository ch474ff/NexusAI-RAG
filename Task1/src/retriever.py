
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "panama_papers"


class Retriever:

    def __init__(self, top_k=3):

        self.top_k = top_k

        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        print("Connecting to ChromaDB...")

        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        print("Retriever initialized!")
        print("Available chunks:", self.collection.count())


    def retrieve(self, query):

        # Step 1: Convert user query into an embedding
        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        # Step 2: Search ChromaDB
        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(
                self.top_k,
                self.collection.count()
            ),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        # Step 3: Format retrieved results
        retrieved_chunks = []

        for i in range(len(results["ids"][0])):

            distance = results["distances"][0][i]

            # ChromaDB returns cosine distance.
            # Convert it into cosine similarity.
            similarity = 1 - distance

            chunk = {
                "chunk_id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "similarity": similarity
            }

            retrieved_chunks.append(chunk)

        return retrieved_chunks


def main():

    retriever = Retriever(top_k=3)

    query = input("\nEnter your question: ")

    results = retriever.retrieve(query)

    print("\n" + "=" * 60)
    print("RETRIEVAL RESULTS")
    print("=" * 60)

    for rank, result in enumerate(results, start=1):

        metadata = result["metadata"]

        print(f"\nRank: {rank}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Document: {metadata['title']}")
        print(f"Document ID: {metadata['document_id']}")
        print(f"Similarity: {result['similarity']:.4f}")

        print("\nRetrieved text:")
        print(result["text"])

        print("\n" + "-" * 60)


if __name__ == "__main__":
    main()
