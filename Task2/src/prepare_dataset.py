
import json
from pathlib import Path

INPUT_FILE = Path("data/multihop/corpus.json")
OUTPUT_DIR = Path("data/documents")

def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        articles = json.load(file)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for index, article in enumerate(articles, start=1):
        content = f"""
Title: {article.get("title", "Unknown")}
Source: {article.get("source", "Unknown")}
Author: {article.get("author", "Unknown")}
Published: {article.get("published_at", "Unknown")}
Category: {article.get("category", "Unknown")}
URL: {article.get("url", "Unknown")}

Article Content:
{article.get("body", "")}
"""

        output_file = OUTPUT_DIR / f"multihop_{index:04d}.txt"

        with open(output_file, "w", encoding="utf-8") as file:
            file.write(content.strip())

    print(f"Prepared {len(articles)} articles.")
    print(f"Documents saved to: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
