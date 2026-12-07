import csv
import json
import time
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = PROJECT_ROOT / "data" / "chunks.jsonl"
BENCHMARK_FILE = PROJECT_ROOT / "data" / "benchmark_questions.csv"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_store"

K = 3
CANDIDATE_K = 60
BATCH_SIZE = 32

MODELS = {
    "MiniLM": {
        "model_name": "sentence-transformers/all-MiniLM-L6-v2",
        "collection_name": "experiment_minilm"
    },
    "MPNet": {
        "model_name": "sentence-transformers/all-mpnet-base-v2",
        "collection_name": "experiment_mpnet"
    }
}


# --------------------------------------------------
# Load data
# --------------------------------------------------

def load_chunks():
    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        for line in file:
            if line.strip():
                chunks.append(json.loads(line))

    return chunks


def load_benchmark():
    questions = []

    with open(
        BENCHMARK_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            expected = row["expected_document_ids"].strip()

            if expected.upper() == "NONE":
                expected_ids = []
            else:
                expected_ids = [
                    doc_id.strip()
                    for doc_id in expected.split(";")
                    if doc_id.strip()
                ]

            questions.append({
                "question_id": row["question_id"],
                "question": row["question"],
                "expected_ids": expected_ids
            })

    return questions


# --------------------------------------------------
# Prepare Chroma-compatible metadata
# --------------------------------------------------

def prepare_metadata(chunk):
    metadata = {}

    for key in [
        "document_id",
        "title",
        "document_type",
        "reference_date",
        "source_urls"
    ]:
        value = chunk.get(key)

        if value is None:
            continue

        # Chroma metadata values must be scalar.
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)

        metadata[key] = value

    return metadata


# --------------------------------------------------
# Build an independent vector collection
# --------------------------------------------------

def build_collection(chunks, model, collection_name, client):

    # Delete only this experiment's collection.
    # The production panama_papers collection is untouched.
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}
    )

    texts = [chunk["text"] for chunk in chunks]
    ids = [chunk["chunk_id"] for chunk in chunks]
    metadatas = [prepare_metadata(chunk) for chunk in chunks]

    print(f"\nGenerating embeddings for {collection_name}...")

    embedding_start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedding_time = time.perf_counter() - embedding_start

    print(f"Embedding generation time: {embedding_time:.2f} seconds")

    print("Adding embeddings to ChromaDB...")

    indexing_start = time.perf_counter()

    for start in range(0, len(chunks), 100):
        end = start + 100

        collection.add(
            ids=ids[start:end],
            documents=texts[start:end],
            embeddings=embeddings[start:end].tolist(),
            metadatas=metadatas[start:end]
        )

    indexing_time = time.perf_counter() - indexing_start

    print(f"Indexing time: {indexing_time:.2f} seconds")
    print(f"Stored vectors: {collection.count()}")

    return collection, embedding_time, indexing_time


# --------------------------------------------------
# Convert ranked chunks into unique document IDs
# --------------------------------------------------

def get_unique_document_ids(chunk_ids, chunk_map):

    document_ids = []

    for chunk_id in chunk_ids:
        document_id = chunk_map[chunk_id]["document_id"]

        if document_id not in document_ids:
            document_ids.append(document_id)

        if len(document_ids) == K:
            break

    return document_ids


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def calculate_metrics(retrieved_ids, expected_ids):

    relevant_retrieved = set(retrieved_ids) & set(expected_ids)

    precision = len(relevant_retrieved) / K
    recall = len(relevant_retrieved) / len(expected_ids)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in expected_ids:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


# --------------------------------------------------
# Evaluate one embedding model
# --------------------------------------------------

def evaluate_model(
    label,
    model_name,
    collection_name,
    chunks,
    chunk_map,
    questions,
    client
):

    print("\n" + "=" * 70)
    print(f"EVALUATING: {label}")
    print("=" * 70)

    print(f"Loading model: {model_name}")

    model = SentenceTransformer(model_name)

    collection, embedding_time, indexing_time = build_collection(
        chunks,
        model,
        collection_name,
        client
    )

    # Warm-up query: avoids including initial model/query setup
    # in the measured query latency.
    warmup_embedding = model.encode(
        "Panama Papers",
        normalize_embeddings=True
    )

    collection.query(
        query_embeddings=[warmup_embedding.tolist()],
        n_results=min(CANDIDATE_K, collection.count())
    )

    results = []
    query_latencies = []

    answerable_questions = [
        question for question in questions
        if question["expected_ids"]
    ]

    print("\nRunning benchmark queries...")

    for question in answerable_questions:

        query = question["question"]
        expected_ids = question["expected_ids"]

        start = time.perf_counter()

        query_embedding = model.encode(
            query,
            normalize_embeddings=True
        )

        search_results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(CANDIDATE_K, collection.count()),
            include=["distances"]
        )

        latency = time.perf_counter() - start
        query_latencies.append(latency)

        ranked_chunk_ids = search_results["ids"][0]

        retrieved_docs = get_unique_document_ids(
            ranked_chunk_ids,
            chunk_map
        )

        precision, recall, mrr = calculate_metrics(
            retrieved_docs,
            expected_ids
        )

        results.append({
            "model": label,
            "question_id": question["question_id"],
            "precision": precision,
            "recall": recall,
            "mrr": mrr,
            "retrieved": ";".join(retrieved_docs),
            "expected": ";".join(expected_ids),
            "latency_seconds": latency
        })

    count = len(results)

    summary = {
        "model": label,
        "precision_at_3": sum(r["precision"] for r in results) / count,
        "recall_at_3": sum(r["recall"] for r in results) / count,
        "mrr": sum(r["mrr"] for r in results) / count,
        "embedding_generation_seconds": embedding_time,
        "indexing_seconds": indexing_time,
        "average_query_latency_seconds": sum(query_latencies) / len(query_latencies)
    }

    return results, summary


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading chunks and benchmark...")

    chunks = load_chunks()
    questions = load_benchmark()

    chunk_map = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    print(f"Chunks: {len(chunks)}")
    print(f"Benchmark questions: {len(questions)}")
    print(
        "Answerable questions:",
        sum(bool(q["expected_ids"]) for q in questions)
    )
    print(
        "Unanswerable questions:",
        sum(not q["expected_ids"] for q in questions)
    )

    client = chromadb.PersistentClient(path=str(VECTOR_DB_DIR))

    all_results = []
    summaries = []

    for label, config in MODELS.items():

        results, summary = evaluate_model(
            label=label,
            model_name=config["model_name"],
            collection_name=config["collection_name"],
            chunks=chunks,
            chunk_map=chunk_map,
            questions=questions,
            client=client
        )

        all_results.extend(results)
        summaries.append(summary)

    # Save per-question results.
    results_file = PROJECT_ROOT / "evaluation" / "embedding_model_results.csv"

    with open(results_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(all_results)

    # Save model-level comparison.
    summary_file = PROJECT_ROOT / "evaluation" / "embedding_model_summary.csv"

    with open(summary_file, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=summaries[0].keys()
        )
        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 85)
    print("FINAL EMBEDDING MODEL COMPARISON")
    print("=" * 85)

    for result in summaries:
        print(f"\n{result['model']}")
        print(f"Precision@3: {result['precision_at_3']:.4f}")
        print(f"Recall@3: {result['recall_at_3']:.4f}")
        print(f"MRR: {result['mrr']:.4f}")
        print(
            "Embedding generation:",
            f"{result['embedding_generation_seconds']:.2f} seconds"
        )
        print(
            "Indexing:",
            f"{result['indexing_seconds']:.2f} seconds"
        )
        print(
            "Average query latency:",
            f"{result['average_query_latency_seconds']:.4f} seconds"
        )

    print("\nSaved results:")
    print(results_file)
    print(summary_file)


if __name__ == "__main__":
    main()