
from src.query_classifier import classify_query


test_questions = [
    "Which banks were mentioned in the investigation?",
    "What is the capital of Japan?",
    "Tell me about the companies.",
    "What was the exact private bank account number of a person?",
    "Explain the bank connections."
]

for question in test_questions:
    print("\nQuestion:", question)

    try:
        result = classify_query(question)

        print("Category:", result["category"])
        print("Reason:", result["reason"])
        print("Clarification:", result["clarification"])

    except Exception as error:
        print("Error:", error)
