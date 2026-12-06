
import requests
import re
import json
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:3b-instruct"


def build_context(retrieved_chunks):
    """Format retrieved chunks and their source information for the LLM."""
    context_parts = []

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata", {})

        document_id = metadata.get("document_id", "Unknown")
        title = metadata.get("title", "Untitled")
        chunk_id = chunk.get("chunk_id", "Unknown")

        context_parts.append(
            f"""
[Source: {document_id} | Chunk: {chunk_id}]
Title: {title}

{chunk.get("text", "")}
"""
        )

    return "\n\n".join(context_parts)


import re

def validate_citations(answer, retrieved_chunks):
    # Document IDs and chunk IDs actually retrieved
    allowed_documents = set()
    allowed_chunks = {}

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata", {})

        document_id = metadata.get("document_id")
        chunk_id = chunk.get("chunk_id")

        if document_id:
            allowed_documents.add(document_id)

        if chunk_id and document_id:
            allowed_chunks[chunk_id] = document_id

    # Find citations inside square brackets
    citations = re.findall(r"\[([^\]]+)\]", answer)

    if not citations:
        return (
            "I couldn't produce an answer with valid source citations. "
            "Please try again."
        )

    cited_documents = set()

    for citation_group in citations:
        tokens = [
            token.strip()
            for token in citation_group.split(",")
        ]

        for token in tokens:
            # Accept a retrieved document ID directly
            if token in allowed_documents:
                cited_documents.add(token)

            # Convert a retrieved chunk ID into its document ID
            elif token in allowed_chunks:
                cited_documents.add(allowed_chunks[token])

            else:
                return (
                    "The generated answer contained invalid source "
                    "citations. I cannot provide this answer reliably."
                )

    if not cited_documents:
        return (
            "I couldn't produce an answer with valid source citations. "
            "Please try again."
        )

    # Normalize citations to document IDs
    normalized_citations = ", ".join(sorted(cited_documents))

    # Replace each citation group with normalized document IDs
    answer = re.sub(
        r"\[([^\]]+)\]",
        lambda match: (
            "[" + ", ".join(
                sorted(
                    {
                        allowed_chunks.get(token.strip(), token.strip())
                        for token in match.group(1).split(",")
                    }
                )
            ) + "]"
        ),
        answer
    )

    return answer


def check_evidence_sufficiency(question, context):
    """
    Ask the LLM whether the retrieved context contains
    sufficient evidence to answer the question.
    Fail closed if the check is uncertain or fails.
    """

    prompt = f"""
You are an evidence-sufficiency evaluator.

Determine whether the supplied context contains enough
direct evidence to answer the question accurately.

Rules:
1. Topical relevance is NOT sufficient.
2. Do not use your general knowledge.
3. Exact numbers, account details, dates, and names
   must actually appear in the evidence.
4. Do not assume private motives or intentions.
5. Do not claim complete or exhaustive information
   when the context only contains partial records.
6. If any essential part of the question cannot be
   answered from the context, mark it insufficient.
7. Be conservative when uncertain.

Return ONLY valid JSON in this format:
{{
    "sufficient": true,
    "reason": "Brief explanation"
}}

Set sufficient to false if the evidence is inadequate.

QUESTION:
{question}

RETRIEVED EVIDENCE:
{context}
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "stream": False,
        "format": "json",
        "options": {
            "temperature": 0
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )
        response.raise_for_status()

        result = response.json()
        decision = json.loads(result["message"]["content"])

        sufficient = decision.get("sufficient")

        if not isinstance(sufficient, bool):
            return False, "Invalid evidence evaluation."

        reason = decision.get("reason", "")

        return sufficient, reason

    except (requests.exceptions.RequestException,
            json.JSONDecodeError,
            KeyError,
            TypeError):
        return False, "Evidence evaluation failed."


def generate_answer(question, retrieved_chunks):
    """Generate an answer grounded in retrieved evidence."""

    if not retrieved_chunks:
        return "I couldn't find sufficient information in the provided documents."

    context = build_context(retrieved_chunks)
    sufficient, reason = check_evidence_sufficiency(
    question,
    context
    )

    print("\nEVIDENCE SUFFICIENCY CHECK:")
    print("Sufficient:", sufficient)
    print("Reason:", reason)

    if not sufficient:
        return (
        "I couldn't find sufficient information in the "
        "provided documents to answer this question."
        )
    system_prompt = """
You are an evidence-based research assistant.

Answer the user's question using ONLY the supplied context.

Rules:
1. Do not use general knowledge to fill gaps.
2. Do not invent facts, dates, names, figures, or explanations.
3. If evidence is insufficient, explicitly abstain.
4. Cite every paragraph containing factual claims.
5. Use document IDs in this exact format: [doc001].
6. Never cite chunk IDs.
7. Every cited document must appear in the supplied context.
8. Keep answers concise: normally 1-3 sentences.
9. Answer exactly what the question asks.
10. Do not include tangential historical details or examples.
11. For definition questions, explain the identity and
    primary function only.
12. Put citations at the end of the sentence they support.
13. Never begin a sentence with a citation.
14. Distinguish factual connections from allegations.
15. Do not imply that appearing in offshore records
    proves wrongdoing.
"""

    user_prompt = f"""
CONTEXT:
{context}

QUESTION:
{question}

Provide an answer supported by the context. Include source citations.
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=180
        )
        response.raise_for_status()

        result = response.json()
        answer = result["message"]["content"].strip()

        print("\nRAW LLM ANSWER BEFORE VALIDATION:")
        print(repr(answer))

        print("\nALLOWED DOCUMENT IDS:")
        print({
            chunk.get("metadata", {}).get("document_id")
            for chunk in retrieved_chunks
        })

        return validate_citations(answer, retrieved_chunks)

    except requests.exceptions.RequestException as error:
        return f"Error communicating with Ollama: {error}"
