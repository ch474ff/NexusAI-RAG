# NexusAI — Evidence-Based AI Research Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that answers questions using a curated Panama Papers / ICIJ research corpus. NexusAI combines semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and locally hosted LLMs to generate evidence-grounded answers with document citations.

The system is designed to prioritize **factual grounding, source attribution, and reliable abstention** over generating an answer when sufficient evidence is unavailable.

---
## 🎥 Project Demo

[Watch the NexusAI-RAG Demo](https://drive.google.com/file/d/1PdIzlZUocn8fWo_b3XDENR5zslZdyZkE/view?usp=sharing)

This demo demonstrates NexusAI-RAG working with three questions across three different query categories.

---
## Features

- **Document ingestion:** Extracts, cleans, and chunks research documents while preserving metadata.
- **Semantic retrieval:** Uses Sentence Transformers to generate document embeddings.
- **Vector database:** Stores and searches embeddings using ChromaDB.
- **Keyword retrieval:** Uses BM25 to identify relevant documents through lexical matching.
- **Hybrid search:** Combines semantic and BM25 rankings using Reciprocal Rank Fusion.
- **Evidence evaluation:** Uses an LLM to assess whether retrieved information is sufficient to answer a question.
- **Grounded generation:** Generates answers using retrieved evidence rather than unrestricted model knowledge.
- **Citation validation:** Checks whether generated citations refer to retrieved documents.
- **Abstention:** Refuses to answer when the available evidence is insufficient.
- **Interactive interface:** Provides a Streamlit-based interface for asking questions and inspecting retrieved evidence.

---

## Architecture

```text
                  USER
                    |
                    v
             STREAMLIT UI
                 app.py
                    |
                    v
             USER QUESTION
                    |
                    v
           HYBRID RETRIEVER
             /          \
            v            v
     SEMANTIC SEARCH   BM25 SEARCH
            \            /
             \          /
              v        v
          RECIPROCAL RANK
             FUSION
                 |
                 v
          TOP-K DOCUMENTS
                 |
                 v
         EVIDENCE EVALUATOR
           (Qwen 2.5 7B)
                 |
           +-----+-----+
           |           |
       Sufficient   Insufficient
           |           |
           v           v
      ANSWER       ABSTENTION
      GENERATION
     (Qwen 2.5 3B)
           |
           v
    CITATION VALIDATION
           |
           v
      FINAL RESPONSE
           |
           v
       STREAMLIT UI
```

### Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| Frontend | Streamlit |
| Embedding model | `all-MiniLM-L6-v2` |
| Vector database | ChromaDB |
| Semantic retrieval | Sentence Transformers |
| Keyword retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| Evidence evaluator | Qwen 2.5 7B Instruct |
| Answer generator | Qwen 2.5 3B Instruct |
| Local LLM runtime | Ollama |

---

## Project Structure

```text
NexusAI-RAG/
│
├── data/
│   ├── documents/
│   ├── metadata.csv
│   ├── benchmark_questions.csv
│   ├── sources.md
│   └── chunks.jsonl
│
├── src/
│   ├── __init__.py
│   ├── ingest.py
│   ├── embed_store.py
│   ├── retriever.py
│   ├── hybrid_retriever.py
│   └── generator.py
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_pipeline.py
│   ├── diagnose_abstentions.py
│   ├── llm_comparison.csv
│   └── pipeline_results.csv
│
├── tests/
│
├── vector_store/
│
├── app.py
├── requirements.txt
├── .env
├── .gitignore
└── README.md
```

Generated files such as the vector database and chunked data are created locally and need not be committed to Git.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NexusAI-RAG
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install and configure Ollama

Install Ollama from:

https://ollama.com/

Download the required models:

```bash
ollama pull qwen2.5:7b-instruct
ollama pull qwen2.5:3b-instruct
```

Ensure the Ollama service is running before starting the application.

---

## Running the Project

Run commands from the project root.

### Step 1: Document ingestion

```bash
python -m src.ingest
```

This processes the source documents, splits them into chunks, and preserves document metadata.

### Step 2: Generate embeddings and build the vector store

```bash
python -m src.embed_store
```

This generates embeddings using Sentence Transformers and stores them in ChromaDB.

### Step 3: Launch the application

```bash
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, usually:

`http://localhost:8501`

---

## Retrieval Methodology

NexusAI uses hybrid retrieval to combine the strengths of semantic and lexical search.

### Semantic Retrieval

The embedding model converts text into numerical vectors. Similarity search identifies chunks that are semantically related to the user's question.

### BM25 Retrieval

BM25 identifies relevant chunks through keyword matching and term frequency.

### Reciprocal Rank Fusion

The two rankings are combined using Reciprocal Rank Fusion:

\[
RRF(d)=\sum_{r \in R}\frac{1}{k+\operatorname{rank}_r(d)}
\]

Where:

- \(d\) represents a document.
- \(R\) represents the retrieval systems.
- \(k\) is a ranking constant, set to 60.

This allows semantic and keyword retrieval results to contribute to a unified ranking.

---

## Evidence-Based Answer Generation

NexusAI uses a two-stage LLM pipeline.

**Stage 1: Evidence evaluation**

Qwen 2.5 7B evaluates whether the retrieved context contains sufficient information to answer the question.

**Stage 2: Answer generation**

If the evidence is sufficient, Qwen 2.5 3B generates an answer using the retrieved context.

Otherwise, the system returns an abstention response:

> I couldn't find sufficient information in the provided documents to answer this question.

Generated citations are also checked against the retrieved document IDs.

### Why Two LLMs?

NexusAI uses two models because evidence evaluation and answer generation are different tasks:

- **Qwen 2.5 7B Instruct — evidence evaluator:** A larger model assesses whether the retrieved chunks contain enough information to answer the question. This stage needs careful interpretation of evidence, including paraphrases, information spread across multiple chunks, and questions that require a qualified answer.
- **Qwen 2.5 3B Instruct — answer generator:** A smaller model generates the final response from the retrieved evidence after the evaluator approves it. This keeps the more demanding reasoning task with the larger model while using a lighter model for answer generation.

#### What happened with one model?

Initially, the same Qwen 2.5 3B Instruct model was used for both evidence evaluation and answer generation. In the comparable full-pipeline run, it answered **12 of the 29 answerable questions** and incorrectly abstained on **17**. It still correctly rejected all **4 of the 4 unanswerable questions**.

The main observed weakness was over-abstention: the 3B evaluator sometimes rejected evidence that contained enough information to answer.

#### What changed with two models?

We compared the 3B and 7B models as evidence evaluators on a seven-question diagnostic subset, using the same retrieved context for both. In the initial comparison:

| Evaluator | Correct decisions |
|---|---:|
| Qwen 2.5 3B | 1 / 7 |
| Qwen 2.5 7B | 6 / 7 |

After refining the evaluator instructions to check whether its own explanation already identified the requested facts, a targeted recheck also showed both models accepting the bank-identification question and rejecting the unanswerable Wintris account-number question.

In the final full-pipeline run, using **Qwen 2.5 7B for evidence evaluation and Qwen 2.5 3B for answer generation**, the system:

- Answered **25 of 29** answerable questions.
- Incorrectly abstained on **4 of 29** answerable questions.
- Correctly rejected **4 of 4** unanswerable questions.
- Produced **25 answers** that passed the mechanical citation validation.

This reduced false abstentions from 17 to 4 compared with the earlier single-model full-pipeline run. The trade-off was higher latency: the final run averaged **34.62 seconds per question**, compared with approximately **16.23 seconds** in the earlier run.

These results are from our benchmark runs, not a universal guarantee that a larger evaluator will always perform better. The two-model design was selected because it substantially improved evidence decisions on this dataset, while retaining a smaller model for answer generation.

---

## Evaluation Results

The system was evaluated using a benchmark of 33 questions:

- 29 answerable questions.
- 4 unanswerable questions.

### Retrieval Performance

| Metric | Result |
|---|---:|
| Precision@3 | 45.98% |
| Recall@3 | 82.76% |
| Mean Reciprocal Rank | 79.89% |

### End-to-End Pipeline Performance

| Metric | Result |
|---|---:|
| Answerable questions answered | 25 / 29 |
| Unanswerable questions correctly rejected | 4 / 4 |
| False abstentions | 4 |
| Generated answers passing citation validation | 25 / 25 |
| Average response time | 34.62 seconds |

*Citation validation is mechanical: it verifies that cited document IDs belong to the retrieved evidence. It does not independently establish that every claim is supported by its cited source.*

---

## Example Queries

**1. Entity identification**

Question:

"Which banks were specifically named in the Panama Papers?"

**2. Numerical extraction**

Question:

"How many shell companies were associated with HSBC entities and UBS, respectively?"

**3. Unanswerable question**

Question:

"What was the exact bank account number associated with Wintris?"

Expected behaviour: the system abstains rather than inventing an answer.

---

## Limitations

- Answers are limited by the coverage and quality of the supplied research corpus.
- Retrieval can miss relevant evidence even when it exists in the dataset.
- LLM-based evidence evaluation can incorrectly accept or reject evidence.
- Citation validation checks document membership, not semantic correctness.
- Local inference performance depends on available hardware.
- An offshore entity's appearance in the corpus does not, by itself, establish wrongdoing.

---





