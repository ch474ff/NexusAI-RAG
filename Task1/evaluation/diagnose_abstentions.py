
import csv
import time
from pathlib import Path

from src.hybrid_retriever import HybridRetriever
from src.generator import (
    build_context,
    check_evidence_sufficiency
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "pipeline_results.csv"

# Models being compared
MODELS = {
    "3B": "qwen2.5:3b-instruct",
    "7B": "qwen2.5:7b-instruct"
}


TARGET_IDS = {
    "Q07", "Q15"
}


def main():

    with open(RESULTS_PATH, "r", encoding="utf-8-sig") as file:
        results = list(csv.DictReader(file))

    selected_questions = [
        row for row in results
        if row["question_id"] in TARGET_IDS
    ]

    print("=" * 70)
    print("NEXUSAI - LLM EVIDENCE EVALUATOR COMPARISON")
    print("=" * 70)

    print(f"Questions selected: {len(selected_questions)}")

    retriever = HybridRetriever(top_k=3)

    comparison_results = []

    for row in selected_questions:

        question_id = row["question_id"]
        question = row["question"]

        print("\n" + "=" * 70)
        print(f"{question_id}: {question}")

        # Retrieve evidence only once
        chunks = retriever.retrieve(question)

        retrieved_ids = list(dict.fromkeys(
            chunk["metadata"]["document_id"]
            for chunk in chunks
        ))

        context = build_context(chunks)

        print("\nRetrieved documents:", retrieved_ids)

        # Display retrieved evidence
        print("\nRETRIEVED EVIDENCE:")

        for chunk in chunks:

            metadata = chunk.get("metadata", {})

            print("\n" + "-" * 60)
            print("Chunk ID:", chunk.get("chunk_id"))
            print("Document:", metadata.get("document_id"))
            print("Title:", metadata.get("title"))
            print("Text:")
            print(chunk.get("text"))

        model_results = {}

        # Evaluate the same context with both models
        for label, model_name in MODELS.items():

            print("\n" + "-" * 60)
            print(f"Evaluating with {label}: {model_name}")

            start_time = time.perf_counter()

            sufficient, reason = check_evidence_sufficiency(
                question,
                context,
                model_name=model_name
            )

            elapsed = round(
                time.perf_counter() - start_time,
                2
            )

            model_results[label] = {
                "sufficient": sufficient,
                "reason": reason,
                "time_seconds": elapsed
            }

            print("Decision:", sufficient)
            print("Reason:", reason)
            print("Time:", elapsed, "seconds")

        comparison_results.append({
            "question_id": question_id,
            "question": question,
            "retrieved_document_ids": ";".join(retrieved_ids),
            "3B_sufficient": model_results["3B"]["sufficient"],
            "3B_reason": model_results["3B"]["reason"],
            "3B_time": model_results["3B"]["time_seconds"],
            "7B_sufficient": model_results["7B"]["sufficient"],
            "7B_reason": model_results["7B"]["reason"],
            "7B_time": model_results["7B"]["time_seconds"]
        })

    # Save comparison results
    output_path = (
        PROJECT_ROOT
        / "evaluation"
        / "llm_comparison.csv"
    )

    if comparison_results:

        with open(
            output_path,
            "w",
            encoding="utf-8-sig",
            newline=""
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=list(comparison_results[0].keys())
            )

            writer.writeheader()
            writer.writerows(comparison_results)

    # Final comparison table
    print("\n\n" + "=" * 70)
    print("FINAL MODEL COMPARISON")
    print("=" * 70)

    print(
        f"{'Question':<12}"
        f"{'3B Decision':<16}"
        f"{'7B Decision':<16}"
        f"{'3B Time':<12}"
        f"{'7B Time':<12}"
    )

    for result in comparison_results:

        print(
            f"{result['question_id']:<12}"
            f"{str(result['3B_sufficient']):<16}"
            f"{str(result['7B_sufficient']):<16}"
            f"{result['3B_time']:<12}"
            f"{result['7B_time']:<12}"
        )

    print("\nComparison saved to:")
    print(output_path)


if __name__ == "__main__":
    main()
