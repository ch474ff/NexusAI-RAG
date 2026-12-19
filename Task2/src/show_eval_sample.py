import json
from pathlib import Path

INPUT_FILE = Path("data/multihop/eval_sample.json")

with open(INPUT_FILE, "r", encoding="utf-8") as file:
    questions = json.load(file)

for i, question in enumerate(questions, start=1):
    print(f"\n{i}. [{question['question_type']}]")
    print(f"Question: {question['query']}")
    print(f"Expected answer: {question['answer']}")