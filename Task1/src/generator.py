
import requests
import re
import json

OLLAMA_URL = "http://localhost:11434/api/chat"

# Model used to evaluate retrieved evidence
EVALUATOR_MODEL = "qwen2.5:7b-instruct"

# Model used to generate final answers
GENERATOR_MODEL = "qwen2.5:3b-instruct"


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



def check_evidence_sufficiency(question, context,model_name=None):
    """
    Evaluate whether retrieved evidence supports an answer.
    Accept explicit evidence, reasonable paraphrases and
    qualified answers. Fail closed if evaluation fails.
    """

    prompt = f"""
You are a strict but fair evidence evaluator for a RAG system.

Determine whether the retrieved evidence contains enough
information to produce an accurate, grounded answer.

IMPORTANT DISTINCTION:
- Sufficient means the question can be answered using the
  retrieved evidence, including a qualified answer.
- Insufficient means an essential fact requested by the
  question is genuinely absent from the evidence.

Do not confuse "not enough detail for an exhaustive answer"
with "not enough evidence to answer the question."

DECISION RULES:

1. Read the entire context before deciding.
2. Accept direct statements and reasonable paraphrases.
3. Combine information across multiple retrieved chunks.
4. Accept aggregate figures when the source provides an
   aggregate figure rather than separate breakdowns.
5. Accept qualified answers that explicitly state the
   limitations of the available evidence.
6. Do not demand information beyond what the question asks.
7. Do not reject a question when the context explicitly
   answers it.
8. Do not use external knowledge or assumptions.
9. For multi-part questions, ensure all essential parts
   are supported.
10. CONSISTENCY CHECK:
    Before returning your decision, check whether your
    explanation itself contains the information requested
    by the question.

    If your explanation identifies the requested names,
    numbers, dates, entities or facts from the evidence,
    you MUST normally classify the evidence as sufficient.

11. Do not reject evidence merely because it does not
    provide additional details beyond the question.

12. For questions asking "which", "who", or "what",
    explicitly check whether the requested entities or
    descriptions appear in the retrieved evidence.

EXAMPLES:

Example 1:
Question: How many banks and bank branches registered
shell companies?

Evidence: More than 500 banks, their subsidiaries and
branches registered nearly 15,600 shell companies.

Decision:
{{"sufficient": true, "reason": "The context provides the
aggregate number of banks, subsidiaries and branches."}}

Example 2:
Question: Why did the firm try to identify clients after
the leak?

Evidence: Employees contacted banks, accountants and
lawyers who introduced clients, trying to fill gaps in
client records after learning of the data breach.

Decision:
{{"sufficient": true, "reason": "The context explains that
the firm was trying to fill gaps in client records."}}

Example 3:
Question: Does being listed in the Offshore Leaks Database
prove wrongdoing?

Evidence: Inclusion in the database is not intended to imply
that a person or entity engaged in illegal or improper conduct.

Decision:
{{"sufficient": true, "reason": "The context explicitly
states that database inclusion does not imply wrongdoing."}}

Example 4:
Question: What was the exact private bank account number
of a person?

Evidence: The context only mentions that the person was
connected to an offshore company. No account number
is provided.

Decision:
{{"sufficient": false, "reason": "The requested account
number is absent from the evidence."}}

Example 5:

Question: Which banks are specifically named?

Evidence: The analysis names HSBC, UBS, Société Générale,
Credit Suisse, Royal Bank of Canada and Commerzbank.

Decision:
{{"sufficient": true, "reason": "The evidence explicitly
names six banks."}}

Now evaluate the actual question and evidence.

QUESTION:
{question}

RETRIEVED EVIDENCE:
{context}

Return ONLY valid JSON with exactly these fields:
{{
    "sufficient": true,
    "reason": "Brief explanation based only on the evidence"
}}

The sufficient field must be a Boolean, not a string.
"""

    payload = {
        "model": model_name or EVALUATOR_MODEL,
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
    print(f"\nEvidence evaluator: {EVALUATOR_MODEL}")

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

        if not isinstance(reason, str):
            return False, "Invalid evidence evaluation."

        return sufficient, reason

    except (
        requests.exceptions.RequestException,
        json.JSONDecodeError,
        KeyError,
        TypeError
    ):
        return False, "Evidence evaluation failed."



def generate_answer(question, retrieved_chunks, return_details=False):
    """Generate an answer grounded in retrieved evidence.

    By default, returns an answer string.
    If return_details=True, returns diagnostic information too.
    """

    def package_result(answer, sufficient, reason):
        details = {
            "answer": answer,
            "evidence_sufficient": sufficient,
            "evidence_reason": reason
        }

        return details if return_details else answer

    if not retrieved_chunks:
        return package_result(
            "I couldn't find sufficient information in the provided documents.",
            False,
            "No chunks were retrieved for this question."
        )

    context = build_context(retrieved_chunks)

    sufficient, reason = check_evidence_sufficiency(
        question,
        context
    )

    print("\nEVIDENCE SUFFICIENCY CHECK:")
    print("Sufficient:", sufficient)
    print("Reason:", reason)

    if not sufficient:
        return package_result(
            "I couldn't find sufficient information in the provided documents to answer this question.",
            sufficient,
            reason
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
        "model": GENERATOR_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }
    print(f"\nAnswer generator: {GENERATOR_MODEL}")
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

        validated_answer = validate_citations(
            answer,
            retrieved_chunks
        )

        return package_result(
            validated_answer,
            sufficient,
            reason
        )

    except requests.exceptions.RequestException as error:
        error_answer = f"Error communicating with Ollama: {error}"

        return package_result(
            error_answer,
            sufficient,
            reason
        )
