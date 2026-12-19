
import json
from collections import Counter
from pathlib import Path

INPUT_FILE = Path("data/multihop/questions.json")


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    print(f"Total questions: {len(questions)}")

    question_types = Counter(
        question.get("question_type", "Unknown")
        for question in questions
    )

    print("\nQuestion types:")
    for question_type, count in question_types.items():
        print(f"{question_type}: {count}")

    print("\nSample questions:")

    for i, question in enumerate(questions[:5], start=1):
        print(f"\nQuestion {i}")
        print(f"Type: {question.get('question_type')}")
        print(f"Query: {question.get('query')}")
        print(f"Answer: {question.get('answer')}")
        print(f"Evidence: {question.get('evidence_list')}")


if __name__ == "__main__":
    main()
