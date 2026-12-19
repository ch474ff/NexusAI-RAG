
import csv
import re
import time
from pathlib import Path

from src.hybrid_retriever import HybridRetriever
from src.generator import generate_answer


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark_questions.csv"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "pipeline_results.csv"

TOP_K = 3

ABSTENTION_MESSAGE = (
    "I couldn't find sufficient information in the provided documents"
)


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def load_benchmark():
    with open(BENCHMARK_PATH, "r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def get_document_ids(chunks):
    """Extract unique document IDs in retrieval order."""

    document_ids = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        document_id = metadata.get("document_id")

        if document_id and document_id not in document_ids:
            document_ids.append(document_id)

    return document_ids


def parse_expected_ids(value):
    """Parse semicolon-separated expected document IDs."""

    value = (value or "").strip()

    if value.upper() == "NONE" or not value:
        return []

    return [
        document_id.strip()
        for document_id in value.split(";")
        if document_id.strip()
    ]


def calculate_retrieval_metrics(retrieved_ids, expected_ids):
    """Calculate Precision@3, Recall@3 and Reciprocal Rank."""

    relevant = set(expected_ids)

    if not relevant:
        return None, None, None

    retrieved_top_k = retrieved_ids[:TOP_K]

    relevant_retrieved = [
        document_id
        for document_id in retrieved_top_k
        if document_id in relevant
    ]

    precision = len(relevant_retrieved) / TOP_K
    recall = len(relevant_retrieved) / len(relevant)

    reciprocal_rank = 0.0

    for rank, document_id in enumerate(retrieved_ids, start=1):
        if document_id in relevant:
            reciprocal_rank = 1 / rank
            break

    return precision, recall, reciprocal_rank


def extract_citations(answer):
    """Extract document IDs cited in square brackets."""

    return set(re.findall(r"\bdoc\d+\b", answer))


def is_abstention(answer):
    return ABSTENTION_MESSAGE.lower() in answer.lower()


def is_error(answer):
    return answer.startswith("Error communicating with Ollama:")


# --------------------------------------------------
# MAIN EVALUATION
# --------------------------------------------------

def evaluate_pipeline():

    benchmark = load_benchmark()

    print("=" * 65)
    print("NEXUSAI - COMPLETE RAG PIPELINE EVALUATION")
    print("=" * 65)

    print(f"Total benchmark questions: {len(benchmark)}")

    print("\nInitializing hybrid retriever...")
    retriever = HybridRetriever(top_k=TOP_K)

    results = []

    answerable_count = 0
    unanswerable_count = 0

    correct_abstentions = 0
    false_abstentions = 0
    missed_abstentions = 0

    citation_valid_count = 0
    citation_checked_count = 0

    total_precision = 0.0
    total_recall = 0.0
    total_mrr = 0.0

    retrieval_evaluated_count = 0

    # --------------------------------------------------
    # PROCESS EACH QUESTION
    # --------------------------------------------------

    for index, row in enumerate(benchmark, start=1):

        question_id = row["question_id"]
        question = row["question"]
        question_type = row["question_type"]
        expected_ids = parse_expected_ids(
            row["expected_document_ids"]
        )
        reference_answer = row["reference_answer"]

        is_answerable = len(expected_ids) > 0

        print("\n" + "=" * 65)
        print(f"{index}/{len(benchmark)} - {question_id}")
        print(f"Question: {question}")

        start_time = time.time()

        # Retrieve evidence
        retrieved_chunks = retriever.retrieve(question)

        retrieved_ids = get_document_ids(retrieved_chunks)

        print(f"Retrieved documents: {retrieved_ids}")
        print(f"Expected documents: {expected_ids or 'NONE'}")

        # Retrieval metrics: answerable questions only
        if is_answerable:

            answerable_count += 1

            precision, recall, mrr = calculate_retrieval_metrics(
                retrieved_ids,
                expected_ids
            )

            total_precision += precision
            total_recall += recall
            total_mrr += mrr

            retrieval_evaluated_count += 1

        else:
            unanswerable_count += 1

        # Generate answer
        # Generate answer with diagnostic information
        generation_result = generate_answer(
            question,
            retrieved_chunks,
            return_details=True
        )

        answer = generation_result["answer"]

        evidence_sufficient = generation_result["evidence_sufficient"]
        evidence_reason = generation_result["evidence_reason"]

        abstained = is_abstention(answer)
        error = is_error(answer)

        # Abstention evaluation
        if not error:

            if not is_answerable and abstained:
                correct_abstentions += 1

            elif not is_answerable and not abstained:
                missed_abstentions += 1

            elif is_answerable and abstained:
                false_abstentions += 1

        # Citation validation
        cited_ids = extract_citations(answer)

        citation_valid = False

        if not abstained and not error:

            citation_checked_count += 1

            citation_valid = (
                len(cited_ids) > 0
                and cited_ids.issubset(set(retrieved_ids))
            )

            if citation_valid:
                citation_valid_count += 1

        elapsed = round(time.time() - start_time, 2)

        print("\nEVIDENCE DIAGNOSTICS")
        print("Evidence sufficient:", evidence_sufficient)
        print("Evidence reason:", evidence_reason)

        print("\nGenerated answer:")
        print(answer)

        print(f"\nCited documents: {sorted(cited_ids)}")
        print(f"Abstained: {abstained}")
        print(f"Citations valid: {citation_valid}")
        print(f"Time taken: {elapsed} seconds")

        # Save one result per question
        results.append({
            "question_id": question_id,
            "question_type": question_type,
            "question": question,
            "expected_document_ids": ";".join(expected_ids) or "NONE",
            "retrieved_document_ids": ";".join(retrieved_ids),
            "reference_answer": reference_answer,
            "generated_answer": answer,
            "evidence_sufficient": evidence_sufficient,
            "evidence_reason": evidence_reason,
            "cited_document_ids": ";".join(sorted(cited_ids)),
            "abstained": abstained,
            "generation_error": error,
            "citation_valid": citation_valid if not abstained and not error else "N/A",
            "retrieval_precision_at_3": precision if is_answerable else "N/A",
            "retrieval_recall_at_3": recall if is_answerable else "N/A",
            "reciprocal_rank": mrr if is_answerable else "N/A",
            "time_seconds": elapsed,
            
        })

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    fieldnames = list(results[0].keys())

    with open(RESULTS_PATH, "w", encoding="utf-8-sig", newline="") as file:

        writer = csv.DictWriter(file, fieldnames=fieldnames)

        writer.writeheader()
        writer.writerows(results)

    # --------------------------------------------------
    # FINAL METRICS
    # --------------------------------------------------

    print("\n\n" + "=" * 65)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 65)

    if retrieval_evaluated_count:

        print("\nRETRIEVAL PERFORMANCE")
        print(
            f"Precision@3: "
            f"{total_precision / retrieval_evaluated_count:.4f}"
        )
        print(
            f"Recall@3: "
            f"{total_recall / retrieval_evaluated_count:.4f}"
        )
        print(
            f"MRR: "
            f"{total_mrr / retrieval_evaluated_count:.4f}"
        )

    print("\nABSTENTION PERFORMANCE")
    print(f"Answerable questions: {answerable_count}")
    print(f"Unanswerable questions: {unanswerable_count}")
    print(f"Correct abstentions: {correct_abstentions}")
    print(f"Missed abstentions: {missed_abstentions}")
    print(f"False abstentions: {false_abstentions}")

    total_abstention_cases = (
        correct_abstentions + missed_abstentions + false_abstentions
    )

    if total_abstention_cases:
        abstention_accuracy = (
            correct_abstentions + (answerable_count - false_abstentions)
        ) / (answerable_count + unanswerable_count)

        print(f"Abstention decision accuracy: {abstention_accuracy:.4f}")

    print("\nCITATION PERFORMANCE")

    if citation_checked_count:
        print(
            f"Valid citation rate: "
            f"{citation_valid_count / citation_checked_count:.4f}"
        )

    print("\nRESULTS FILE")
    print(RESULTS_PATH)

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate_pipeline()
