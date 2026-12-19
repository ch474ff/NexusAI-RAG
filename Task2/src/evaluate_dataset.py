
import json
import time
from pathlib import Path

from agent import investigate


INPUT_FILE = Path("data/multihop/eval_sample.json")
OUTPUT_FILE = Path("data/multihop/eval_results.json")


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        questions = json.load(file)

    results = []

    print(f"Starting evaluation on {len(questions)} questions.\n")

    for index, question in enumerate(questions, start=1):
        query = question["query"]

        print("=" * 80)
        print(f"Question {index}/{len(questions)}")
        print(f"Type: {question['question_type']}")
        print(f"Query: {query}")

        start_time = time.time()

        try:
            response = investigate(query)
            status = "success"

        except Exception as error:
            response = f"ERROR: {str(error)}"
            status = "failed"

        elapsed_time = round(time.time() - start_time, 2)

        result = {
            "question_type": question["question_type"],
            "query": query,
            "expected_answer": question["answer"],
            "expected_evidence": question.get("evidence_list", []),
            "agent_response": response,
            "status": status,
            "elapsed_seconds": elapsed_time,
        }

        results.append(result)

        print(f"\nExpected answer: {question['answer']}")
        print(f"Agent response: {response}")
        print(f"Status: {status}")
        print(f"Time: {elapsed_time}s")

        # Save after every question so completed results aren't lost
        # if a later API request fails.
        with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
            json.dump(results, file, indent=4, ensure_ascii=False)

        print(f"\nProgress: {index}/{len(questions)} completed.")

    print("\n" + "=" * 80)
    print("Evaluation finished.")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
