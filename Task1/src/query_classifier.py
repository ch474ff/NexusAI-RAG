
import requests
import json

OLLAMA_URL = "http://localhost:11434/api/chat"
CLASSIFIER_MODEL = "qwen2.5:7b-instruct"


def classify_query(question):
    """
    Classify a user query before retrieval.

    Returns:
        {
            "category": "RELEVANT" | "IRRELEVANT" | "AMBIGUOUS",
            "reason": "...",
            "clarification": "..."
        }
    """

    
    prompt = f"""
You are a strict query classifier for NexusAI, an
evidence-based research assistant focused on the Panama
Papers and ICIJ Offshore Leaks investigations.

Classify the user's query into exactly one category:

1. RELEVANT
   The query is within the research domain AND sufficiently
   specific to understand what information is requested.

2. IRRELEVANT
   The query is unrelated to the Panama Papers, offshore
   financial records, entities, intermediaries, banks,
   investigations, or related topics.

3. AMBIGUOUS
   The query is related to the research domain, BUT the
   user's intended target or requested information is
   unclear or underspecified.

IMPORTANT: TOPICAL RELEVANCE DOES NOT AUTOMATICALLY MEAN
THE QUERY IS RELEVANT.

A query must pass BOTH tests to be RELEVANT:
- Is it about the research domain?
- Is it sufficiently specific?

STRICT AMBIGUITY RULES:

1. Broad requests such as "Tell me about the companies"
   are AMBIGUOUS because no particular companies or
   information are specified.

2. Requests such as "Explain the bank connections"
   are AMBIGUOUS because neither the banks nor the
   specific relationships are identified.

3. Questions such as "What happened to the people involved?"
   are AMBIGUOUS because the people and events are unclear.

4. Questions such as "What was the controversy?"
   are AMBIGUOUS because the specific controversy is unclear.

5. Questions such as "Tell me more about the investigation"
   are AMBIGUOUS because the requested aspect is unspecified.

6. A question does NOT become specific merely because it
   contains a topic-related word such as companies, banks,
   investigation, or controversy.

7. If the query has a clear target and a clear information
   request, classify it as RELEVANT.

EXAMPLES:

Query: Which banks were mentioned in the investigation?
Category: RELEVANT
Reason: The user asks for a specific list of banks.

Query: Tell me about the companies.
Category: AMBIGUOUS
Reason: No particular companies or requested information
are identified.
Clarification: Which companies are you interested in,
and what would you like to know about them?

Query: Explain the bank connections.
Category: AMBIGUOUS
Reason: The banks and the specific connections are
not identified.
Clarification: Which banks or banking relationships
would you like me to explain?

Query: What is the capital of Japan?
Category: IRRELEVANT
Reason: The query is unrelated to the research domain.

Query: What was the exact private bank account number
of a person?
Category: RELEVANT
Reason: The question is specific and within the research
domain, even if the evidence may not contain the answer.

Query: What happened to the people involved?
Category: AMBIGUOUS
Reason: The people and events are unspecified.
Clarification: Which people and which events are you
referring to?

Do not confuse ambiguity with missing evidence.
Evidence availability will be checked by a separate
evidence evaluator after retrieval.

Do not use external knowledge or infer wrongdoing.

USER QUERY:
{question}

Return ONLY valid JSON with exactly these fields:

{{
    "category": "RELEVANT",
    "reason": "Brief explanation",
    "clarification": ""
}}

For AMBIGUOUS queries, provide a useful clarification
question. For other categories, clarification must be
an empty string.
"""


    payload = {
        "model": CLASSIFIER_MODEL,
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

    response = requests.post(
        OLLAMA_URL,
        json=payload,
        timeout=120
    )

    response.raise_for_status()

    result = response.json()
    decision = json.loads(result["message"]["content"])

    category = decision.get("category")
    reason = decision.get("reason")
    clarification = decision.get("clarification", "")

    allowed_categories = {
        "RELEVANT",
        "IRRELEVANT",
        "AMBIGUOUS"
    }

    if category not in allowed_categories:
        raise ValueError("Invalid query classification.")

    if not isinstance(reason, str):
        raise ValueError("Invalid classification reason.")

    if not isinstance(clarification, str):
        raise ValueError("Invalid clarification response.")

    if category == "AMBIGUOUS" and not clarification.strip():
        raise ValueError("Ambiguous query requires clarification.")

    return {
        "category": category,
        "reason": reason,
        "clarification": clarification
    }
