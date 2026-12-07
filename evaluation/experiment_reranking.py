
import csv
import time
from pathlib import Path

from sentence_transformers import CrossEncoder

from src.hybrid_retriever import HybridRetriever


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_FILE = PROJECT_ROOT / "data" / "benchmark_questions.csv"

RESULTS_FILE = PROJECT_ROOT / "evaluation" / "reranking_results.csv"
SUMMARY_FILE = PROJECT_ROOT / "evaluation" / "reranking_summary.csv"

K = 3
CANDIDATE_K = 10

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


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
                    doc_id.strip()
                    for doc_id in expected.split(";")
                    if doc_id.strip()
                ]

            questions.append({
                "question_id": row["question_id"],
                "question_type": row["question_type"],
                "question": row["question"],
                "expected_ids": expected_ids
            })

    return questions


# --------------------------------------------------
# Convert ranked chunks into unique document IDs
# --------------------------------------------------

def get_unique_document_ids(results, k=K):

    document_ids = []

    for result in results:

        document_id = result["metadata"]["document_id"]

        if document_id not in document_ids:
            document_ids.append(document_id)

        if len(document_ids) == k:
            break

    return document_ids


# --------------------------------------------------
# Evaluation metrics
# --------------------------------------------------

def calculate_metrics(retrieved_ids, expected_ids):

    relevant_retrieved = (
        set(retrieved_ids) & set(expected_ids)
    )

    precision = len(relevant_retrieved) / K

    recall = len(relevant_retrieved) / len(expected_ids)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_ids, start=1):

        if document_id in expected_ids:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


# --------------------------------------------------
# Save CSV results
# --------------------------------------------------

def save_results(results):

    if not results:
        return

    with open(
        RESULTS_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)


# --------------------------------------------------
# Main experiment
# --------------------------------------------------

def evaluate():

    print("=" * 70)
    print("RERANKING EXPERIMENT")
    print("=" * 70)

    questions = load_benchmark()

    print(f"\nTotal benchmark questions: {len(questions)}")

    # Initialize hybrid retriever.
    # It returns 10 candidates instead of only 3.
    print("\nInitializing hybrid retriever...")

    retriever = HybridRetriever(
        top_k=CANDIDATE_K,
        candidate_k=CANDIDATE_K
    )

    # Load pretrained cross-encoder.
    print("\nLoading cross-encoder model...")

    reranker = CrossEncoder(RERANKER_MODEL)

    print("Cross-encoder loaded!")

    results = []
    unanswerable_questions = []

    total_reranking_time = 0.0
    total_hybrid_time = 0.0

    print("\nRunning benchmark...")

    for index, question in enumerate(questions, start=1):

        query = question["question"]
        expected_ids = question["expected_ids"]

        print(
            f"\n[{index}/{len(questions)}] "
            f"{question['question_id']}"
        )

        # Retrieve candidate chunks using hybrid search.
        start = time.perf_counter()

        candidates = retriever.retrieve(query)

        hybrid_time = time.perf_counter() - start

        # Unanswerable questions are reported separately.
        if not expected_ids:

            unanswerable_questions.append(
                question["question_id"]
            )

            continue

        # Baseline: top 3 candidates by RRF.
        baseline_results = candidates[:K]

        baseline_docs = get_unique_document_ids(
            baseline_results
        )

        baseline_precision, baseline_recall, baseline_mrr = (
            calculate_metrics(
                baseline_docs,
                expected_ids
            )
        )

        # Prepare question-passage pairs for cross-encoder.
        pairs = [
            (query, candidate["text"])
            for candidate in candidates
        ]

        # Rerank all candidate chunks.
        start = time.perf_counter()

        scores = reranker.predict(
            pairs,
            batch_size=32,
            show_progress_bar=False
        )

        reranking_time = time.perf_counter() - start

        total_reranking_time += reranking_time
        total_hybrid_time += hybrid_time

        # Attach cross-encoder scores.
        reranked_results = []

        for candidate, score in zip(candidates, scores):

            reranked_candidate = candidate.copy()

            reranked_candidate["rerank_score"] = float(score)

            reranked_results.append(reranked_candidate)

        # Sort candidates by cross-encoder relevance score.
        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        # Top 3 after reranking.
        reranked_docs = get_unique_document_ids(
            reranked_results
        )

        reranked_precision, reranked_recall, reranked_mrr = (
            calculate_metrics(
                reranked_docs,
                expected_ids
            )
        )

        results.append({

            "question_id": question["question_id"],

            "baseline_precision": baseline_precision,
            "baseline_recall": baseline_recall,
            "baseline_mrr": baseline_mrr,

            "reranked_precision": reranked_precision,
            "reranked_recall": reranked_recall,
            "reranked_mrr": reranked_mrr,

            "hybrid_latency_sec": hybrid_time,
            "reranking_latency_sec": reranking_time,

            "baseline_documents": ";".join(baseline_docs),
            "reranked_documents": ";".join(reranked_docs),

            "expected_documents": ";".join(expected_ids)

        })

        print(
            f"Baseline MRR: {baseline_mrr:.3f} | "
            f"Reranked MRR: {reranked_mrr:.3f}"
        )

    # --------------------------------------------------
    # Aggregate results
    # --------------------------------------------------

    count = len(results)

    metrics = [
        "precision",
        "recall",
        "mrr"
    ]

    summary = []

    print("\n" + "=" * 70)
    print("FINAL RERANKING COMPARISON")
    print("=" * 70)

    print(
        f"\n{'Method':<18}"
        f"{'Precision@3':<16}"
        f"{'Recall@3':<14}"
        f"{'MRR':<12}"
    )

    print("-" * 60)

    for method in ["baseline", "reranked"]:

        averages = {}

        for metric in metrics:

            averages[metric] = sum(
                row[f"{method}_{metric}"]
                for row in results
            ) / count

        summary.append({

            "method": method,

            "precision_at_3": averages["precision"],
            "recall_at_3": averages["recall"],
            "mrr": averages["mrr"]

        })

        print(
            f"{method:<18}"
            f"{averages['precision']:<16.4f}"
            f"{averages['recall']:<14.4f}"
            f"{averages['mrr']:<12.4f}"
        )

    # --------------------------------------------------
    # Latency
    # --------------------------------------------------

    avg_hybrid_time = total_hybrid_time / count
    avg_reranking_time = total_reranking_time / count

    print("\nLATENCY")
    print("-" * 60)

    print(f"Average hybrid retrieval: {avg_hybrid_time:.4f} sec")
    print(f"Average reranking:        {avg_reranking_time:.4f} sec")
    print(
        f"Average combined time:   "
        f"{avg_hybrid_time + avg_reranking_time:.4f} sec"
    )

    # --------------------------------------------------
    # Save results
    # --------------------------------------------------

    save_results(results)

    with open(
        SUMMARY_FILE,
        "w",
        encoding="utf-8",
        newline=""
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=summary[0].keys()
        )

        writer.writeheader()
        writer.writerows(summary)

    print("\nFILES SAVED")
    print(RESULTS_FILE)
    print(SUMMARY_FILE)

    print("\nUNANSWERABLE QUESTIONS")
    print("Count:", len(unanswerable_questions))
    print("IDs:", unanswerable_questions)

    print("\nExperiment completed!")


if __name__ == "__main__":
    evaluate()
