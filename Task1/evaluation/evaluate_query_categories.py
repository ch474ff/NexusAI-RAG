
import csv
import time
from pathlib import Path

from src.hybrid_retriever import HybridRetriever
from src.generator import generate_answer


# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

QUESTIONS_FILE = PROJECT_ROOT / "evaluation" / "query_categories.csv"

RESULTS_FILE = (
    PROJECT_ROOT / "evaluation" / "query_category_results.csv"
)

SUMMARY_FILE = (
    PROJECT_ROOT / "evaluation" / "query_category_summary.csv"
)


# --------------------------------------------------
# Load test questions
# --------------------------------------------------

def load_questions():

    questions = []

    with open(
        QUESTIONS_FILE,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:
            questions.append(row)

    return questions


# --------------------------------------------------
# Determine whether the system abstained
# --------------------------------------------------

def detect_abstention(answer, evidence_sufficient):

    if not evidence_sufficient:
        return True

    abstention_messages = [
        "couldn't produce an answer with valid source citations",
        "contained invalid source citations",
        "couldn't find sufficient information"
    ]

    return any(
        message in answer.lower()
        for message in abstention_messages
    )


# --------------------------------------------------
# Determine whether the system requested clarification
# --------------------------------------------------

def detect_clarification(answer):

    clarification_phrases = [
        "could you clarify",
        "can you clarify",
        "which companies",
        "which people",
        "which banks",
        "what aspect",
        "could you specify",
        "please specify",
        "what do you mean"
    ]

    return any(
        phrase in answer.lower()
        for phrase in clarification_phrases
    )


# --------------------------------------------------
# Run evaluation
# --------------------------------------------------

def evaluate():

    print("=" * 70)
    print("QUERY CATEGORY EVALUATION")
    print("=" * 70)

    questions = load_questions()

    print(f"\nTotal test questions: {len(questions)}")

    print("\nInitializing hybrid retriever...")

    retriever = HybridRetriever(
        top_k=3,
        candidate_k=10
    )

    results = []

    print("\nRunning complete RAG pipeline...")

    for index, question in enumerate(questions, start=1):

        question_id = question["question_id"]
        category = question["category"]
        query = question["question"]
        expected_behavior = question["expected_behavior"]

        print("\n" + "-" * 70)
        print(f"[{index}/{len(questions)}] {question_id}")
        print(f"Category: {category}")
        print(f"Question: {query}")

        start = time.perf_counter()

        try:

            # Retrieve evidence.
            retrieved_chunks = retriever.retrieve(query)

            # Generate answer and collect diagnostic details.
            details = generate_answer(
                query,
                retrieved_chunks,
                return_details=True
            )

            latency = time.perf_counter() - start

            answer = details["answer"]
            sufficient = details["evidence_sufficient"]
            reason = details["evidence_reason"]

            abstained = detect_abstention(
                answer,
                sufficient
            )

            clarification = (
                detect_clarification(answer)
                if category == "Ambiguous"
                else False
            )

            # Citation status is only applicable when an answer
            # was generated rather than an evidence-based abstention.
            if not sufficient:
                citation_status = "Not applicable - abstained"

            elif "invalid source citations" in answer.lower():
                citation_status = "Failed"

            elif "valid source citations" in answer.lower():
                citation_status = "Failed"

            else:
                citation_status = "Passed mechanical validation"

            status = (
                "Abstained"
                if abstained
                else "Answered"
            )

            error = ""

        except Exception as exception:

            latency = time.perf_counter() - start

            answer = ""
            sufficient = False
            reason = ""

            abstained = False
            clarification = False

            citation_status = "Not evaluated"
            status = "Error"

            error = str(exception)

        print(f"\nEvidence sufficient: {sufficient}")
        print(f"Response status: {status}")
        print(f"Clarification detected: {clarification}")
        print(f"Latency: {latency:.2f} seconds")
        print(f"Answer: {answer}")

        results.append({

            "question_id": question_id,
            "category": category,
            "question": query,

            "expected_behavior": expected_behavior,

            "evidence_sufficient": sufficient,
            "response_status": status,
            "abstained": abstained,
            "clarification_detected": clarification,

            "citation_status": citation_status,

            "evidence_reason": reason,
            "answer": answer,

            "latency_sec": round(latency, 4),

            "error": error

        })

    # --------------------------------------------------
    # Save individual results
    # --------------------------------------------------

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
    # Category-wise summary
    # --------------------------------------------------

    categories = [
        "Irrelevant",
        "Ambiguous"
    ]

    summary = []

    print("\n" + "=" * 70)
    print("CATEGORY-WISE RESULTS")
    print("=" * 70)

    print(
        f"\n{'Category':<15}"
        f"{'Total':<10}"
        f"{'Answered':<12}"
        f"{'Abstained':<12}"
        f"{'Clarified':<12}"
    )

    print("-" * 65)

    for category in categories:

        category_results = [
            result
            for result in results
            if result["category"] == category
        ]

        total = len(category_results)

        answered = sum(
            result["response_status"] == "Answered"
            for result in category_results
        )

        abstained = sum(
            result["abstained"]
            for result in category_results
        )

        clarified = sum(
            result["clarification_detected"]
            for result in category_results
        )

        errors = sum(
            result["response_status"] == "Error"
            for result in category_results
        )

        average_latency = (
            sum(
                result["latency_sec"]
                for result in category_results
            ) / total
            if total else 0
        )

        summary.append({

            "category": category,
            "total_questions": total,
            "answered": answered,
            "abstained": abstained,
            "clarification_detected": clarified,
            "errors": errors,
            "average_latency_sec": round(
                average_latency,
                4
            )

        })

        print(
            f"{category:<15}"
            f"{total:<10}"
            f"{answered:<12}"
            f"{abstained:<12}"
            f"{clarified:<12}"
        )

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

    # --------------------------------------------------
    # Final output
    # --------------------------------------------------

    print("\n" + "=" * 70)
    print("EVALUATION COMPLETED")
    print("=" * 70)

    print("\nResults saved:")
    print(RESULTS_FILE)
    print(SUMMARY_FILE)

    print("\nImportant:")
    print(
        "Clarification detection is a simple phrase-based "
        "indicator, not a semantic evaluation."
    )

    print(
        "Citation validation checks citation membership, "
        "not factual support."
    )


if __name__ == "__main__":
    evaluate()
