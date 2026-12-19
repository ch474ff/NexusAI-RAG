
import csv
from pathlib import Path

from src.hybrid_retriever import HybridRetriever


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_FILE = PROJECT_ROOT / "data" / "benchmark_questions.csv"

K = 3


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
                "expected_ids": expected_ids,
                "reference_answer": row["reference_answer"]
            })

    return questions


# --------------------------------------------------
# Convert ranked chunks into unique document IDs
# --------------------------------------------------

def get_unique_document_ids(chunk_ids, chunk_map, k=K):

    document_ids = []

    for chunk_id in chunk_ids:

        chunk = chunk_map[chunk_id]

        document_id = chunk["document_id"]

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

    # Precision@K
    precision = len(relevant_retrieved) / K

    # Recall@K
    recall = len(relevant_retrieved) / len(expected_ids)

    # Reciprocal Rank
    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_ids, start=1):

        if document_id in expected_ids:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


# --------------------------------------------------
# Main evaluation
# --------------------------------------------------

def evaluate():

    print("Loading benchmark questions...")

    questions = load_benchmark()

    print(f"Total benchmark questions: {len(questions)}")

    print("\nInitializing retrieval systems...")

    # Retrieve all candidate chunks so that we can
    # deduplicate at document level without losing results.
    retriever = HybridRetriever(
        top_k=60,
        candidate_k=60
    )

    chunk_map = retriever.chunk_map

    methods = {
        "Semantic": [],
        "BM25": [],
        "Hybrid": []
    }

    unanswerable_questions = []

    print("\nRunning evaluation...")

    for question in questions:

        query = question["question"]
        expected_ids = question["expected_ids"]

        # Generate rankings from both retrieval methods.
        semantic_results = retriever.semantic_search(query)
        bm25_results = retriever.bm25_search(query)

        # Semantic ranking
        semantic_chunk_ids = [
            chunk_id
            for chunk_id, result in sorted(
                semantic_results.items(),
                key=lambda item: item[1]["rank"]
            )
        ]

        # BM25 ranking
        bm25_chunk_ids = [
            chunk_id
            for chunk_id, result in sorted(
                bm25_results.items(),
                key=lambda item: item[1]["rank"]
            )
        ]

        # Hybrid ranking using RRF
        hybrid_results = retriever.reciprocal_rank_fusion(
            semantic_results,
            bm25_results
        )

        hybrid_chunk_ids = [
            result["chunk_id"]
            for result in hybrid_results
        ]

        rankings = {
            "Semantic": semantic_chunk_ids,
            "BM25": bm25_chunk_ids,
            "Hybrid": hybrid_chunk_ids
        }

        # Unanswerable questions are evaluated separately.
        if not expected_ids:

            unanswerable_questions.append(
                question["question_id"]
            )

            continue

        for method, chunk_ids in rankings.items():

            retrieved_docs = get_unique_document_ids(
                chunk_ids,
                chunk_map
            )

            precision, recall, mrr = calculate_metrics(
                retrieved_docs,
                expected_ids
            )

            methods[method].append({
                "question_id": question["question_id"],
                "precision": precision,
                "recall": recall,
                "mrr": mrr,
                "retrieved": retrieved_docs,
                "expected": expected_ids
            })

    # --------------------------------------------------
    # Print detailed results
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("RETRIEVAL EVALUATION RESULTS")
    print("=" * 75)

    for method, results in methods.items():

        print(f"\n{method.upper()} SEARCH")
        print("-" * 75)

        for result in results:

            print(
                f"{result['question_id']} | "
                f"P@{K}: {result['precision']:.3f} | "
                f"R@{K}: {result['recall']:.3f} | "
                f"MRR: {result['mrr']:.3f}"
            )

    # --------------------------------------------------
    # Calculate average metrics
    # --------------------------------------------------

    print("\n" + "=" * 75)
    print("FINAL COMPARISON")
    print("=" * 75)

    print(
        f"\n{'Method':<15}"
        f"{'Precision@3':<18}"
        f"{'Recall@3':<15}"
        f"{'MRR':<12}"
    )

    print("-" * 60)

    for method, results in methods.items():

        if not results:
            continue

        count = len(results)

        avg_precision = sum(
            r["precision"] for r in results
        ) / count

        avg_recall = sum(
            r["recall"] for r in results
        ) / count

        avg_mrr = sum(
            r["mrr"] for r in results
        ) / count

        print(
            f"{method:<15}"
            f"{avg_precision:<18.4f}"
            f"{avg_recall:<15.4f}"
            f"{avg_mrr:<12.4f}"
        )

    print("\n" + "=" * 75)
    print("UNANSWERABLE QUESTIONS")
    print("=" * 75)

    print(
        f"Total unanswerable questions: "
        f"{len(unanswerable_questions)}"
    )

    print("Question IDs:", unanswerable_questions)

    print(
        "\nNote: Abstention is not evaluated yet. "
        "That requires a separate answer-generation "
        "and evidence-sufficiency mechanism."
    )


if __name__ == "__main__":
    evaluate()
