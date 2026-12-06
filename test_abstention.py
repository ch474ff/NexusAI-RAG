
from src.hybrid_retriever import HybridRetriever
from src.generator import generate_answer

retriever = HybridRetriever(top_k=3, candidate_k=10)

questions = [
    ("Q15", "What exact bank account number did Wintris use?"),
    ("Q16", "What was the private motive of every person named in the Panama Papers?"),
    ("Q30", "What was the complete contents of the original confidential Mossack Fonseca archive?"),
    ("Q31", "What exact private bank-account transactions were made by every person named in the leak?")
]

for index, question in enumerate(questions, start=15):
    print("\n" + "=" * 70)
    print(f"Q{index}: {question}")

    retrieved_chunks = retriever.retrieve(question)
    answer = generate_answer(question, retrieved_chunks)
   
    print("\nFINAL ANSWER:")
    print(answer)
