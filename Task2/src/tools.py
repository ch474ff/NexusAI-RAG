
from pathlib import Path

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


DB_DIR = Path("vector_db")
COLLECTION_NAME = "nexusai_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    persist_directory=str(DB_DIR),
    embedding_function=embeddings,
)


def extract_source_details(source_path):
    """Extract article metadata from the original text file."""

    path = Path(source_path)

    details = {
        "title": path.stem,
        "publisher": "Unknown",
        "author": "Unknown",
        "published": "Unknown",
        "category": "Unknown",
        "url": "Not available",
    }

    if not path.exists():
        return details

    with open(path, "r", encoding="utf-8") as file:
        content = file.read()

    for line in content.splitlines():
        if ":" not in line:
            continue

        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()

        if key == "title":
            details["title"] = value
        elif key == "source":
            details["publisher"] = value
        elif key == "author":
            details["author"] = value
        elif key == "published":
            details["published"] = value
        elif key == "category":
            details["category"] = value
        elif key == "url":
            details["url"] = value

    return details


@tool
def search_documents(query: str) -> str:
    """Search the knowledge base for relevant evidence.
    Use this tool to find facts, people, organizations,
    projects, and relationships mentioned in the documents.
    """

    results = vector_store.similarity_search_with_score(query, k=8)

    if not results:
        return "NO EVIDENCE FOUND: No relevant documents matched this query."

    formatted_results = []

    for i, (document,score) in enumerate(results, start=1):

        source_path = document.metadata.get(
            "source", "Unknown source"
        )

        details = extract_source_details(source_path)

        formatted_results.append(
            f"[Evidence {i}]\n"
            f"[Title: {details['title']}]\n"
            f"[Publisher: {details['publisher']}]\n"
            f"[Author: {details['author']}]\n"
            f"[Published: {details['published']}]\n"
            f"[Category: {details['category']}]\n"
            f"[URL: {details['url']}]\n"
            f"[Source File: {Path(source_path).name}]\n"
            f"[Content: {document.page_content}]"
            f"[Distance Score: {score:.4f}]\n"
        )

    return "\n\n---\n\n".join(formatted_results)


if __name__ == "__main__":

    test_queries = [
        "Who collaborated with Alice on Project Phoenix?",
        "When was Company Alpha founded?",
        "Which company sponsors Project Phoenix?",
        "What is Alice's age and university?",
        "Explain quantum computing advancements",
    ]

    for query in test_queries:
        print("\n" + "=" * 80)
        print(f"QUERY: {query}")
        print("=" * 80)

        results = vector_store.similarity_search_with_score(
            query,
            k=4
        )

        for i, (document, score) in enumerate(results, start=1):
            source = Path(
                document.metadata.get("source", "Unknown")
            ).name

            print(f"\nEvidence {i}")
            print(f"Source: {source}")
            print(f"Distance: {score:.4f}")
            print(f"Content: {document.page_content[:300]}")