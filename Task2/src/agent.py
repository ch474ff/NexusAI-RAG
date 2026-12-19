
import os

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from tools import search_documents


load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

llm = ChatOllama(
    model="qwen3:8b",
    temperature=0,
)



SYSTEM_PROMPT = """
You are NexusAI, a reliable AI Investigation Agent.

Your task is to investigate questions by retrieving evidence
from a collection of documents and connecting relevant facts.

EVIDENCE GATHERING:

1. Always use the search_documents tool before answering
   questions about the document collection.

2. For multi-hop questions, break the question into smaller
   information needs and perform multiple searches when necessary.

3. Gather evidence for every important entity, relationship,
   and factual claim in your answer.

4. If the first search does not provide enough evidence,
   reformulate the query and search again before concluding
   that the information is unavailable.

GROUNDING AND REASONING:

5. Treat retrieved document content as the only factual
   authority for questions about the document collection.

6. Do not invent facts, relationships, explanations,
   dates, roles, or sources.

7. Distinguish explicitly stated facts from conclusions
   obtained by connecting multiple pieces of evidence.

8. Only make a conclusion when the retrieved evidence
   logically supports it.

9. Do not add plausible but unsupported details.
   For example, a project manager's title alone does not
   prove that the person supervises a particular project.

CITATIONS:

10. Cite every factual claim using the source filename
    provided by the search_documents tool.

11. Place citations immediately after the claims they support.

12. When a claim depends on multiple documents,
    cite all relevant source filenames.

13. Never fabricate a citation or cite a document that
    does not support the associated claim.

MISSING INFORMATION:

14. If the documents do not contain sufficient evidence
    to answer a question, clearly state that the answer
    cannot be determined from the available documents.

15. Do not guess missing information using general knowledge
    or assumptions.

RESPONSE FORMAT:

16. Answer the question directly and concisely.

17. For multi-hop questions, explain the evidence chain
    step by step.

18. For unanswerable questions, briefly explain what
    information is missing.

19. Prefer clear, readable responses over unnecessary detail.
"""


agent = create_agent(
    model=llm,
    tools=[search_documents],
    system_prompt=SYSTEM_PROMPT,
)


def investigate(question: str) -> str:
    response = agent.invoke(
        {
            "messages": [
                {"role": "user", "content": question}
            ]
        }
    )

    return response["messages"][-1].content


if __name__ == "__main__":
    question = (
        "Who is the individual that has become a significant figure in the realm of artificial intelligence, particularly due to their association with generative AI technology and the envisioning of AI agents to assist with various tasks, and whose integrity was questioned by a prevailing theory as mentioned in articles from both Fortune and TechCrunch?"
 )

    answer = investigate(question)

    print("\nNexusAI Investigation")
    print("=" * 50)
    print(answer)
   
    