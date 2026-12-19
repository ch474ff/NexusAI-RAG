from src.generator import generate_answer
from src.hybrid_retriever import HybridRetriever

retriever = HybridRetriever(top_k=3, candidate_k=10)

question = "What role did Mossack Fonseca play in the Panama Papers?"

retrieved_chunks = retriever.retrieve(question)

print("\nRETRIEVED EVIDENCE:")
for chunk in retrieved_chunks:
    print(
        chunk["metadata"]["document_id"],
        chunk["metadata"]["title"]
    )

print("\nGENERATED ANSWER:")
answer = generate_answer(question, retrieved_chunks)
print(answer)