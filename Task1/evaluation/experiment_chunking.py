
import csv
import json
import re
import time
from pathlib import Path

import chromadb
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
METADATA_FILE = DATA_DIR / "metadata.csv"
BENCHMARK_FILE = DATA_DIR / "benchmark_questions.csv"
VECTOR_DB_DIR = PROJECT_ROOT / "vector_store"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

K = 3
CANDIDATE_K = 60
BATCH_SIZE = 32

CHUNK_CONFIGS = [
    {"label": "Baseline_800_120", "size": 800, "overlap": 120},
    {"label": "Small_400_60", "size": 400, "overlap": 60},
    {"label": "Large_1200_180", "size": 1200, "overlap": 180},
]


# --------------------------------------------------
# Load metadata and documents
# --------------------------------------------------

def load_metadata():
    metadata = {}

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            metadata[row["document_id"]] = row

    return metadata


def clean_text(text):
    text = text.replace("\ufeff", "")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(metadata):
    documents = []

    for document_id, info in metadata.items():

        file_path = DATA_DIR / info["filename"]

        if not file_path.exists():
            print(f"Missing document: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8-sig") as file:
            text = clean_text(file.read())

        if not text:
            continue

        documents.append({
            "document_id": document_id,
            "text": text,
            "title": info["title"],
            "document_type": info["document_type"],
            "reference_date": info["reference_date"],
            "source_urls": info["source_urls"]
        })

    return documents


# --------------------------------------------------
# Load benchmark
# --------------------------------------------------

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
                    item.strip()
                    for item in expected.split(";")
                    if item.strip()
                ]

            questions.append({
                "question_id": row["question_id"],
                "question": row["question"],
                "expected_ids": expected_ids
            })

    return questions


# --------------------------------------------------
# Generate chunks for a configuration
# --------------------------------------------------

def generate_chunks(documents, chunk_size, chunk_overlap):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for document in documents:

        chunks = splitter.split_text(document["text"])

        for index, chunk_text in enumerate(chunks):

            all_chunks.append({
                "chunk_id": (
                    f'{document["document_id"]}_'
                    f'{chunk_size}_{index}'
                ),
                "document_id": document["document_id"],
                "title": document["title"],
                "document_type": document["document_type"],
                "reference_date": document["reference_date"],
                "source_urls": document["source_urls"],
                "text": chunk_text
            })

    return all_chunks


# --------------------------------------------------
# Prepare ChromaDB metadata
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

        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False)

        metadata[key] = value

    return metadata


# --------------------------------------------------
# Build isolated vector collection
# --------------------------------------------------

def build_collection(chunks, model, collection_name, client):

    # Only delete this experiment's collection.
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

    print("Generating embeddings...")

    embedding_start = time.perf_counter()

    embeddings = model.encode(
        texts,
        batch_size=BATCH_SIZE,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    embedding_time = time.perf_counter() - embedding_start

    print("Adding vectors to ChromaDB...")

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

    return collection, embedding_time, indexing_time


# --------------------------------------------------
# Evaluation metrics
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


def calculate_metrics(retrieved_ids, expected_ids):

    relevant = set(retrieved_ids) & set(expected_ids)

    precision = len(relevant) / K
    recall = len(relevant) / len(expected_ids)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in expected_ids:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


# --------------------------------------------------
# Evaluate one chunk configuration
# --------------------------------------------------

def evaluate_configuration(
    config,
    documents,
    questions,
    model,
    client
):

    label = config["label"]
    size = config["size"]
    overlap = config["overlap"]

    print("\n" + "=" * 70)
    print(f"CONFIGURATION: {label}")
    print("=" * 70)

    chunk_start = time.perf_counter()

    chunks = generate_chunks(documents, size, overlap)

    chunking_time = time.perf_counter() - chunk_start

    chunk_map = {
        chunk["chunk_id"]: chunk
        for chunk in chunks
    }

    print(f"Generated chunks: {len(chunks)}")
    print(f"Chunking time: {chunking_time:.3f} seconds")

    collection_name = f"experiment_chunk_{size}_{overlap}"

    collection, embedding_time, indexing_time = build_collection(
        chunks,
        model,
        collection_name,
        client
    )

    # Warm-up query before latency measurement.
    warmup = model.encode(
        "Panama Papers",
        normalize_embeddings=True
    )

    collection.query(
        query_embeddings=[warmup.tolist()],
        n_results=min(CANDIDATE_K, collection.count())
    )

    detailed_results = []
    latencies = []

    answerable = [
        q for q in questions if q["expected_ids"]
    ]

    for question in answerable:

        start = time.perf_counter()

        query_embedding = model.encode(
            question["question"],
            normalize_embeddings=True
        )

        search_results = collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(CANDIDATE_K, collection.count()),
            include=["distances"]
        )

        latency = time.perf_counter() - start
        latencies.append(latency)

        ranked_chunks = search_results["ids"][0]

        retrieved_docs = get_unique_document_ids(
            ranked_chunks,
            chunk_map
        )

        precision, recall, mrr = calculate_metrics(
            retrieved_docs,
            question["expected_ids"]
        )

        detailed_results.append({
            "configuration": label,
            "question_id": question["question_id"],
            "precision": precision,
            "recall": recall,
            "mrr": mrr,
            "retrieved": ";".join(retrieved_docs),
            "expected": ";".join(question["expected_ids"]),
            "latency_seconds": latency
        })

    count = len(detailed_results)

    summary = {
        "configuration": label,
        "chunk_size": size,
        "chunk_overlap": overlap,
        "total_chunks": len(chunks),
        "chunking_seconds": chunking_time,
        "embedding_generation_seconds": embedding_time,
        "indexing_seconds": indexing_time,
        "precision_at_3": sum(
            r["precision"] for r in detailed_results
        ) / count,
        "recall_at_3": sum(
            r["recall"] for r in detailed_results
        ) / count,
        "mrr": sum(
            r["mrr"] for r in detailed_results
        ) / count,
        "average_query_latency_seconds": sum(latencies) / len(latencies)
    }

    return detailed_results, summary


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("Loading documents and benchmark...")

    metadata = load_metadata()
    documents = load_documents(metadata)
    questions = load_benchmark()

    print(f"Documents: {len(documents)}")
    print(f"Benchmark questions: {len(questions)}")
    print(
        "Answerable questions:",
        sum(bool(q["expected_ids"]) for q in questions)
    )

    print("\nLoading MiniLM embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    all_results = []
    summaries = []

    for config in CHUNK_CONFIGS:

        results, summary = evaluate_configuration(
            config,
            documents,
            questions,
            model,
            client
        )

        all_results.extend(results)
        summaries.append(summary)

    # Save per-question results.
    results_file = (
        PROJECT_ROOT / "evaluation" / "chunking_results.csv"
    )

    with open(results_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=all_results[0].keys()
        )

        writer.writeheader()
        writer.writerows(all_results)

    # Save summary.
    summary_file = (
        PROJECT_ROOT / "evaluation" / "chunking_summary.csv"
    )

    with open(summary_file, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summaries[0].keys()
        )

        writer.writeheader()
        writer.writerows(summaries)

    print("\n" + "=" * 90)
    print("FINAL CHUNKING COMPARISON")
    print("=" * 90)

    print(
        f"\n{'Configuration':<20}"
        f"{'Chunks':<10}"
        f"{'P@3':<12}"
        f"{'R@3':<12}"
        f"{'MRR':<12}"
        f"{'Avg latency':<15}"
    )

    print("-" * 80)

    for result in summaries:

        print(
            f"{result['configuration']:<20}"
            f"{result['total_chunks']:<10}"
            f"{result['precision_at_3']:<12.4f}"
            f"{result['recall_at_3']:<12.4f}"
            f"{result['mrr']:<12.4f}"
            f"{result['average_query_latency_seconds']:<15.4f}"
        )

    print("\nSaved:")
    print(results_file)
    print(summary_file)


if __name__ == "__main__":
    main()
