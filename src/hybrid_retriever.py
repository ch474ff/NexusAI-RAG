
import json
import re
from pathlib import Path

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_DIR = PROJECT_ROOT / "vector_store"
CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "panama_papers"

RRF_K = 60


# --------------------------------------------------
# Text processing
# --------------------------------------------------

def tokenize(text):
    """Convert text into lowercase word tokens."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


# --------------------------------------------------
# Hybrid Retriever
# --------------------------------------------------

class HybridRetriever:

    def __init__(self, top_k=3, candidate_k=10):

        self.top_k = top_k
        self.candidate_k = candidate_k

        print("Loading chunks for BM25...")

        self.chunks = []

        with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
            for line in file:
                self.chunks.append(json.loads(line))

        self.chunk_map = {
            chunk["chunk_id"]: chunk
            for chunk in self.chunks
        }

        # Build BM25 index
        tokenized_corpus = [
            tokenize(chunk["text"])
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(tokenized_corpus)

        print(f"BM25 index created: {len(self.chunks)} chunks")

        # Load semantic search components
        print("Loading embedding model...")

        self.model = SentenceTransformer(MODEL_NAME)

        self.client = chromadb.PersistentClient(
            path=str(VECTOR_DB_DIR)
        )

        self.collection = self.client.get_collection(
            name=COLLECTION_NAME
        )

        print("Hybrid retriever initialized!")

    # --------------------------------------------------
    # Semantic search
    # --------------------------------------------------

    def semantic_search(self, query):

        query_embedding = self.model.encode(
            query,
            normalize_embeddings=True
        )

        results = self.collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(
                self.candidate_k,
                self.collection.count()
            ),
            include=["documents", "metadatas", "distances"]
        )

        ranked_results = {}

        for rank, chunk_id in enumerate(results["ids"][0], start=1):

            distance = results["distances"][0][rank - 1]

            ranked_results[chunk_id] = {
                "rank": rank,
                "similarity": 1 - distance
            }

        return ranked_results

    # --------------------------------------------------
    # BM25 search
    # --------------------------------------------------

    def bm25_search(self, query):

        query_tokens = tokenize(query)

        scores = self.bm25.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )

        ranked_results = {}

        rank = 0

        for index in ranked_indices:

            score = float(scores[index])

            # Ignore chunks with no matching terms
            if score <= 0:
                continue

            chunk_id = self.chunks[index]["chunk_id"]

            rank += 1

            ranked_results[chunk_id] = {
                "rank": rank,
                "score": score
            }

            if rank >= self.candidate_k:
                break

        return ranked_results

    # --------------------------------------------------
    # Reciprocal Rank Fusion
    # --------------------------------------------------

    def reciprocal_rank_fusion(
        self,
        semantic_results,
        bm25_results
    ):

        fused_scores = {}

        all_chunk_ids = (
            set(semantic_results.keys())
            | set(bm25_results.keys())
        )

        for chunk_id in all_chunk_ids:

            score = 0.0

            if chunk_id in semantic_results:

                rank = semantic_results[chunk_id]["rank"]

                score += 1 / (RRF_K + rank)

            if chunk_id in bm25_results:

                rank = bm25_results[chunk_id]["rank"]

                score += 1 / (RRF_K + rank)

            fused_scores[chunk_id] = score

        ranked_chunk_ids = sorted(
            fused_scores,
            key=fused_scores.get,
            reverse=True
        )

        final_results = []

        for chunk_id in ranked_chunk_ids[:self.top_k]:

            chunk = self.chunk_map[chunk_id]

            final_results.append({

                "chunk_id": chunk_id,

                "text": chunk["text"],

                "metadata": {
                "document_id": chunk.get("document_id"),
                "title": chunk.get("title"),
                "document_type": chunk.get("document_type"),
                "reference_date": chunk.get("reference_date"),
                "source_urls": chunk.get("source_urls")
                 },

                "rrf_score": fused_scores[chunk_id],

                "semantic_rank": (
                    semantic_results.get(chunk_id, {}).get("rank")
                ),

                "semantic_similarity": (
                    semantic_results.get(chunk_id, {}).get("similarity")
                ),

                "bm25_rank": (
                    bm25_results.get(chunk_id, {}).get("rank")
                ),

                "bm25_score": (
                    bm25_results.get(chunk_id, {}).get("score")
                )
            })

        return final_results

    # --------------------------------------------------
    # Complete hybrid retrieval pipeline
    # --------------------------------------------------

    def retrieve(self, query):

        semantic_results = self.semantic_search(query)

        bm25_results = self.bm25_search(query)

        return self.reciprocal_rank_fusion(
            semantic_results,
            bm25_results
        )


# --------------------------------------------------
# Interactive testing
# --------------------------------------------------

def main():

    retriever = HybridRetriever(
        top_k=3,
        candidate_k=10
    )

    print("\nHybrid Search Ready!")
    print("Type 'exit' to quit.")

    while True:

        query = input("\nEnter your question: ").strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        results = retriever.retrieve(query)

        print("\n" + "=" * 60)
        print("HYBRID RETRIEVAL RESULTS")
        print("=" * 60)

        for rank, result in enumerate(results, start=1):

            metadata = result["metadata"]

            print(f"\nRank: {rank}")
            print(f"Chunk ID: {result['chunk_id']}")
            print(f"Title: {metadata.get('title', 'Unknown')}")

            print(
                f"RRF Score: {result['rrf_score']:.6f}"
            )

            print(
                f"Semantic Rank: {result['semantic_rank']}"
            )

            print(
                f"Semantic Similarity: "
                f"{result['semantic_similarity']}"
            )

            print(
                f"BM25 Rank: {result['bm25_rank']}"
            )

            print(
                f"BM25 Score: {result['bm25_score']}"
            )

            print("\nRetrieved text:")
            print(result["text"])

            print("-" * 60)


if __name__ == "__main__":
    main()
