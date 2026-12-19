
import json
import random
from pathlib import Path
from collections import defaultdict

INPUT_FILE = Path("data/multihop/questions.json")
OUTPUT_FILE = Path("data/multihop/eval_sample.json")

SAMPLE_COUNTS = {
    "inference_query": 3,
    "comparison_query": 3,
    "null_query": 2,
    "temporal_query": 2,
}


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    grouped_questions = defaultdict(list)

    for question in questions:
        question_type = question.get("question_type", "Unknown")
        grouped_questions[question_type].append(question)

    random.seed(42)

    evaluation_sample = []

    for question_type, count in SAMPLE_COUNTS.items():
        available_questions = grouped_questions[question_type]

        selected_questions = random.sample(
            available_questions,
            count
        )

        evaluation_sample.extend(selected_questions)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(
            evaluation_sample,
            file,
            indent=4,
            ensure_ascii=False
        )

    print(f"Created evaluation sample with {len(evaluation_sample)} questions.")

    for question_type, count in SAMPLE_COUNTS.items():
        print(f"{question_type}: {count}")

    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
