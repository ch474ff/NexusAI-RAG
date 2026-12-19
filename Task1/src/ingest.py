
import csv
import json
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DOCUMENTS_DIR = DATA_DIR / "documents"
METADATA_FILE = DATA_DIR / "metadata.csv"
OUTPUT_FILE = DATA_DIR / "chunks.jsonl"


def load_metadata():
    """Load document metadata from metadata.csv."""

    metadata = {}

    with open(METADATA_FILE, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            metadata[row["document_id"]] = row

    return metadata


def clean_text(text):
    """Clean unnecessary whitespace from document text."""

    text = text.replace("\ufeff", "")
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def load_documents(metadata):
    """Load all documents and associate their metadata."""

    documents = []

    for document_id, info in metadata.items():

        file_path = DATA_DIR / info["filename"]

        if not file_path.exists():
            print(f"Missing document: {file_path}")
            continue

        with open(file_path, "r", encoding="utf-8-sig") as file:
            text = clean_text(file.read())

        if not text:
            print(f"Empty document: {document_id}")
            continue

        documents.append({
            "document_id": document_id,
            "text": text,
            "title": info["title"],
            "document_type": info["document_type"],
            "reference_date": info["reference_date"],
            "source_urls": info["source_urls"]
        })

    return documents


def chunk_documents(documents):
    """Split documents into smaller overlapping chunks."""

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    all_chunks = []

    for document in documents:

        chunks = splitter.split_text(document["text"])

        for index, chunk_text in enumerate(chunks):

            chunk = {
                "chunk_id": f'{document["document_id"]}_chunk_{index}',
                "document_id": document["document_id"],
                "title": document["title"],
                "document_type": document["document_type"],
                "reference_date": document["reference_date"],
                "source_urls": document["source_urls"],
                "text": chunk_text
            }

            all_chunks.append(chunk)

    return all_chunks


def save_chunks(chunks):
    """Save chunks as JSON Lines."""

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")


def main():

    print("Loading metadata...")

    metadata = load_metadata()

    print(f"Metadata records loaded: {len(metadata)}")

    print("\nLoading documents...")

    documents = load_documents(metadata)

    print(f"Documents successfully loaded: {len(documents)}")

    print("\nSplitting documents into chunks...")

    chunks = chunk_documents(documents)

    print(f"Total chunks generated: {len(chunks)}")

    print("\nSaving chunks...")

    save_chunks(chunks)

    print(f"Chunks saved to: {OUTPUT_FILE}")

    print("\nDocument ingestion completed successfully!")


if __name__ == "__main__":
    main()
