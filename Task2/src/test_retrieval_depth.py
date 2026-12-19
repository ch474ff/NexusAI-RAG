
from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "nexusai_documents"
DB_DIR = Path("vector_db")

embeddings = HuggingFaceEmbeddings(
    model_name=EMBEDDING_MODEL
)

vector_store = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(DB_DIR),
)

query = "Sam Altman AI agents developer conference generative AI Fortune"

results = vector_store.similarity_search_with_score(query, k=15)

for i, (doc, score) in enumerate(results):
    source = doc.metadata.get("source", "?")
    preview = doc.page_content[:250]

    print(f"\n{i + 1}. Source: {source}")
    print(f"Content: {preview}")
    print(f"Distance: {score:.4f}")
