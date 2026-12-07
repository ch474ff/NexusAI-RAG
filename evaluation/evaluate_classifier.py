
import time
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.query_classifier import classify_query


# ---------------- CONFIGURATION ----------------

BENCHMARK_PATH = Path("data/benchmark_questions.csv")
CATEGORY_PATH = Path("evaluation/query_categories.csv")

RESULTS_PATH = Path("evaluation/classifier_results.csv")
SUMMARY_PATH = Path("evaluation/classifier_summary.csv")
MATRIX_PATH = Path("evaluation/classifier_confusion_matrix.csv")

CATEGORIES = ["RELEVANT", "IRRELEVANT", "AMBIGUOUS"]


# ---------------- LOAD DATASET ----------------

def load_questions():

    benchmark = pd.read_csv(BENCHMARK_PATH)
    additional = pd.read_csv(CATEGORY_PATH)

    questions = []

    # Original benchmark: all questions concern the corpus.
    # This includes the four unanswerable questions.
    for _, row in benchmark.iterrows():

        questions.append({
            "question_id": row["question_id"],
            "question": row["question"],
            "expected_category": "RELEVANT"
        })

    # Additional irrelevant and ambiguous questions.
    for _, row in additional.iterrows():

        questions.append({
            "question_id": row["question_id"],
            "question": row["question"],
            "expected_category": row["category"].upper()
        })

    return questions


# ---------------- EVALUATION ----------------

def evaluate():

    questions = load_questions()

    print("=" * 60)
    print("NEXUSAI QUERY CLASSIFIER EVALUATION")
    print("=" * 60)

    print(f"\nTotal queries: {len(questions)}")

    results = []

    for index, question_data in enumerate(questions, start=1):

        question_id = question_data["question_id"]
        question = question_data["question"]
        expected = question_data["expected_category"]

        print(f"\n[{index}/{len(questions)}] {question_id}")
        print("Question:", question)

        start_time = time.time()

        try:

            prediction = classify_query(question)

            predicted = prediction["category"]

            reason = prediction["reason"]
            clarification = prediction["clarification"]

            error = ""

        except Exception as exception:

            predicted = "ERROR"
            reason = ""
            clarification = ""
            error = str(exception)

        latency = time.time() - start_time

        correct = predicted == expected

        results.append({
            "question_id": question_id,
            "question": question,
            "expected_category": expected,
            "predicted_category": predicted,
            "correct": correct,
            "reason": reason,
            "clarification": clarification,
            "latency_seconds": latency,
            "error": error
        })

        print("Expected:", expected)
        print("Predicted:", predicted)
        print("Correct:", correct)
        print(f"Latency: {latency:.2f}s")

        if error:
            print("Error:", error)

    # ---------------- SAVE INDIVIDUAL RESULTS ----------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(RESULTS_PATH, index=False)

    # ---------------- CLASSIFICATION METRICS ----------------

    y_true = results_df["expected_category"]
    y_pred = results_df["predicted_category"]

    accuracy = accuracy_score(y_true, y_pred)

    report = classification_report(
        y_true,
        y_pred,
        labels=CATEGORIES,
        output_dict=True,
        zero_division=0
    )

    # ---------------- SUMMARY ----------------

    summary = []

    summary.append({
        "metric": "Total queries",
        "value": len(results_df)
    })

    summary.append({
        "metric": "Correct predictions",
        "value": int(results_df["correct"].sum())
    })

    summary.append({
        "metric": "Incorrect predictions",
        "value": int((~results_df["correct"]).sum())
    })

    summary.append({
        "metric": "Accuracy",
        "value": accuracy
    })

    summary.append({
        "metric": "Average latency (seconds)",
        "value": results_df["latency_seconds"].mean()
    })

    summary.append({
        "metric": "Total errors",
        "value": int((results_df["predicted_category"] == "ERROR").sum())
    })

    for category in CATEGORIES:

        summary.append({
            "metric": f"{category} precision",
            "value": report[category]["precision"]
        })

        summary.append({
            "metric": f"{category} recall",
            "value": report[category]["recall"]
        })

        summary.append({
            "metric": f"{category} F1-score",
            "value": report[category]["f1-score"]
        })

        summary.append({
            "metric": f"{category} support",
            "value": report[category]["support"]
        })

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(SUMMARY_PATH, index=False)

    # ---------------- CONFUSION MATRIX ----------------

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=CATEGORIES + ["ERROR"]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CATEGORIES + ["ERROR"],
        columns=CATEGORIES + ["ERROR"]
    )

    matrix_df.index.name = "Actual"

    matrix_df.to_csv(MATRIX_PATH)

    # ---------------- DISPLAY RESULTS ----------------

    print("\n" + "=" * 60)
    print("CLASSIFICATION RESULTS")
    print("=" * 60)

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Correct: {int(results_df['correct'].sum())}/{len(results_df)}")

    print("\nClassification report:")

    print(
        classification_report(
            y_true,
            y_pred,
            labels=CATEGORIES,
            zero_division=0
        )
    )

    print("\nConfusion matrix:")
    print(matrix_df.to_string())

    print("\nSaved files:")
    print(RESULTS_PATH)
    print(SUMMARY_PATH)
    print(MATRIX_PATH)


if __name__ == "__main__":
    evaluate()
