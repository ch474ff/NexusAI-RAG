from src.hybrid_retriever import HybridRetriever
from src.generator import generate_answer

retriever = HybridRetriever(top_k=3, candidate_k=10)

questions = [
    ("Q01", "What is the Panama Papers investigation?"),
    ("Q02", "How many files were in the Panama Papers leak?"),
    ("Q04", "What was Mossack Fonseca?"),
    ("Q05", "What role did intermediaries play in the offshore company network?")
]

for question_id, question in questions:
    print("\n" + "=" * 70)
    print(f"{question_id}: {question}")

    retrieved_chunks = retriever.retrieve(question)

    answer = generate_answer(question, retrieved_chunks)

    print("\nFINAL ANSWER:")
    print(answer)