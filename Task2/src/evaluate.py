
from agent import investigate
import re
import unicodedata

def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text)
    return text.casefold().strip()

TEST_CASES = [
    {
        "name": "Direct fact retrieval",
        "question": "Who is Alice and which company does she work for?",
        "expected_keywords": ["Alice", "Company Alpha"],
        "expected_sources": ["company_a.txt"],
    },
    {
        "name": "Multi-hop investigation",
        "question": (
            "When was Alice's employer founded, what project is it "
            "developing, and who from another company collaborated "
            "with Alice on that project?"
        ),
        "expected_keywords": [
            "2015",
            "Phoenix",
            "Bob",
            "Company Beta",
        ],
        "expected_sources": [
            "company_a.txt",
            "company_b.txt",
        ],
    },
    {
        "name": "Abstention on missing information",
        "question": (
            "What is Alice's age, and which university "
            "did she graduate from?"
        ),
        "expected_keywords": [
            "cannot be determined",
        ],
        "expected_sources": [],
    },
    
    {
        "name": "Avoid unsupported inference",
        "question": (
            "Was Bob responsible for supervising Alice's "
            "work on Project Phoenix?"
        ),
        "expected_keywords": [
            "supervised",
        ],
        "expected_sources": [
            "company_b.txt",
        ],
        "expected_keyword_groups": [
            [
                "no evidence",
                "insufficient evidence",
                "not established",
                "do not provide enough information",
                "cannot determine",
                "does not establish",
                "cannot be determined",
            ],
        ],
    },
]


def run_evaluation():
    passed = 0
    failed = 0

    print("\nNexusAI Evaluation")
    print("=" * 50)

    for test in TEST_CASES:
        print(f"\nTest: {test['name']}")
        print("-" * 50)

        try:
            answer = investigate(test["question"])
            print(f"Answer: {answer}")

        except Exception as e:
            print("Result: ERROR")
            print(f"Error type: {type(e).__name__}")
            print(f"Error details: {e}")

            failed += 1
            continue

        answer_normalized = normalize_text(answer)

        missing_keywords = [
            keyword
            for keyword in test["expected_keywords"]
            if normalize_text(keyword) not in answer_normalized
        ]

        missing_sources = [
            source
            for source in test["expected_sources"]
            if normalize_text(source) not in answer_normalized
        ]
        missing_groups = []

        for group in test.get("expected_keyword_groups", []):
                if not any(
                    normalize_text(keyword) in answer_normalized
                    for keyword in group
                ):
                    missing_groups.append(group)

        if not missing_keywords and not missing_sources and not missing_groups:
            print("Result: PASS")
            passed += 1
        else:
            print("Result: FAIL")

            if missing_keywords:
                print("Missing expected keywords:", missing_keywords)

            if missing_sources:
                print("Missing source citations:", missing_sources)
            if missing_groups:
                print("Missing expected alternatives",missing_groups)

            failed += 1

    print("\nEvaluation Summary")
    print("=" * 50)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

    if passed + failed > 0:
        score = (passed / (passed + failed)) * 100
        print(f"Pass rate: {score:.1f}%")


if __name__ == "__main__":
    run_evaluation()
