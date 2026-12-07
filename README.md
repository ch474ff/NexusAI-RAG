# NexusAI — Evidence-Based AI Research Assistant

An end-to-end Retrieval-Augmented Generation (RAG) system that answers questions using a curated Panama Papers / ICIJ research corpus. NexusAI combines query classification, semantic search, BM25 keyword retrieval, Reciprocal Rank Fusion (RRF), and locally hosted LLMs to generate evidence-grounded answers with document citations.

The system is designed to prioritize **factual grounding, source attribution, and reliable abstention** over generating an answer when sufficient evidence is unavailable.

---

## 🎥 Project Demo

[Watch the NexusAI-RAG Demo](https://drive.google.com/file/d/1PdIzlZUocn8fWo_b3XDENR5zslZdyZkE/view?usp=sharing)

This demo demonstrates NexusAI-RAG working with three questions across three different query categories.

---

## Features

- **Document ingestion:** Extracts, cleans, and chunks research documents while preserving metadata.
- **Query classification:** Classifies incoming questions as relevant, irrelevant, or ambiguous before retrieval.
- **Semantic retrieval:** Uses Sentence Transformers to generate document embeddings.
- **Vector database:** Stores and searches embeddings using ChromaDB.
- **Keyword retrieval:** Uses BM25 to identify relevant documents through lexical matching.
- **Hybrid search:** Combines semantic and BM25 rankings using Reciprocal Rank Fusion.
- **Cross-encoder reranking:** Experiments with reranking retrieved candidates to improve relevance and ranking quality.
- **Evidence evaluation:** Uses an LLM to assess whether retrieved information is sufficient to answer a question.
- **Grounded generation:** Generates answers using retrieved evidence rather than unrestricted model knowledge.
- **Citation validation:** Checks whether generated citations refer to retrieved documents.
- **Abstention:** Refuses to answer when the available evidence is insufficient.
- **Interactive interface:** Provides a Streamlit-based interface for asking questions and inspecting retrieved evidence.
- **Retrieval experiments:** Compares embedding models, chunk sizes, overlap configurations, and reranking strategies.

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
            QUERY CLASSIFIER
             (Qwen 2.5 7B)
                    |
          +---------+---------+
          |         |         |
       Relevant  Ambiguous  Irrelevant
          |         |         |
          v         v         v
       RETRIEVAL  CLARIFICATION  REJECT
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
          +----+----+
          |         |
      Sufficient  Insufficient
          |         |
          v         v
       ANSWER   ABSTENTION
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
| Experimental embedding model | `all-mpnet-base-v2` |
| Vector database | ChromaDB |
| Semantic retrieval | Sentence Transformers |
| Keyword retrieval | BM25 |
| Ranking fusion | Reciprocal Rank Fusion |
| Reranking | Cross-Encoder |
| Query classifier | Qwen 2.5 7B Instruct |
| Evidence evaluator | Qwen 2.5 7B Instruct |
| Answer generator | Qwen 2.5 3B Instruct |
| Local LLM runtime | Ollama |
| Data processing | Pandas, NumPy |
| Testing | Pytest |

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
│   ├── generator.py
│   └── query_classifier.py
│
├── evaluation/
│   ├── __init__.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_pipeline.py
│   ├── diagnose_abstentions.py
│   ├── evaluate_query_categories.py
│   ├── evaluate_classifier.py
│   ├── experiment_embeddings.py
│   ├── experiment_chunking.py
│   ├── experiment_reranking.py
│   ├── query_categories.csv
│   ├── embedding_model_results.csv
│   ├── chunking_results.csv
│   ├── reranking_results.csv
│   └── *_summary.csv
│
├── tests/
│   ├── test_abstention.py
│   ├── test_answerable.py
│   ├── test_generator.py
│   └── test_query_classifier.py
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
git clone https://github.com/ch474ff/NexusAI-RAG.git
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

## Query Classification

Before retrieving documents, NexusAI classifies the user's question into one of three categories using Qwen 2.5 7B Instruct.

| Category | Expected Behaviour |
|---|---|
| Relevant | Proceed to hybrid retrieval |
| Ambiguous | Ask the user for clarification |
| Irrelevant | Reject the query as outside the corpus scope |

The classifier distinguishes between query relevance and evidence availability.

For example, a question asking for an exact private bank account number is still relevant to the Panama Papers domain, even if the corpus does not contain that information. Such a question proceeds to retrieval and is subsequently handled by the evidence evaluator.

This separation prevents the classifier from confusing an unanswerable question with an irrelevant one.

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

### Cross-Encoder Reranking

An additional experiment evaluates a cross-encoder reranking stage.

Instead of relying only on the initial hybrid ranking, the cross-encoder evaluates query-document relevance for the retrieved candidate chunks and reorders them.

The experiment uses:

- Candidate pool: 10 chunks.
- Reranking model: `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- Final output: Top 3 unique documents.

The objective is to improve the ordering of relevant evidence before passing it to the generation pipeline.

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

### 1. Retrieval Performance

Baseline comparison between semantic, BM25, and hybrid retrieval on the 29 answerable questions:

| Metric | Semantic | BM25 | Hybrid |
|---|---:|---:|---:|
| Precision@3 | 0.4253 | 0.3793 | **0.4483** |
| Recall@3 | 0.7759 | 0.7069 | **0.7931** |
| MRR | **0.7989** | 0.7816 | 0.7874 |

Hybrid retrieval achieved the highest Precision@3 and Recall@3 among the three approaches.

### 2. Embedding Model Experiment

Compared two embedding models under the same baseline chunking configuration (800 characters with 120-character overlap).

| Metric | MiniLM | MPNet |
|---|---:|---:|
| Precision@3 | 0.4253 | **0.4368** |
| Recall@3 | 0.7759 | **0.8276** |
| MRR | 0.7989 | **0.8908** |
| Embedding generation time | **0.81 s** | 4.18 s |
| Average query latency | **0.0097 s** | 0.0248 s |

MPNet achieved better retrieval quality on this dataset, while MiniLM was faster and lighter.

### 3. Chunk Size and Overlap Experiment

Compared three chunk-size and overlap configurations using MiniLM embeddings.

| Configuration | Number of chunks | Precision@3 | Recall@3 | MRR |
|---|---:|---:|---:|---:|
| 400 / 60 | 130 | 0.3563 | 0.6667 | 0.7184 |
| 800 / 120 | 60 | 0.4253 | 0.7759 | 0.7989 |
| 1200 / 180 | 47 | **0.4368** | **0.8161** | **0.8103** |

The 1200/180 configuration achieved the best retrieval metrics in this experiment.

*Experimental caveat: the candidate retrieval pool was fixed at 60, but the configurations had different total numbers of chunks. Therefore, candidate-pool coverage was not identical.*

### 4. Cross-Encoder Reranking Experiment

Evaluated cross-encoder reranking against a hybrid retrieval baseline using the same candidate pool.

| Metric | Hybrid Baseline | Reranked |
|---|---:|---:|
| Precision@3 | 0.4598 | **0.4828** |
| Recall@3 | 0.8276 | **0.8793** |
| MRR | 0.7816 | **0.9310** |

The reranking experiment improved all three reported aggregate retrieval metrics.

**Latency:**

| Stage | Average latency |
|---|---:|
| Hybrid retrieval | 0.0131 s |
| Reranking | 0.1302 s |
| Combined | 0.1433 s |

These results apply to the specific candidate-pool configuration used in this experiment and should be compared within that experiment's evaluation protocol.

### 5. End-to-End Pipeline Performance

| Metric | Result |
|---|---:|
| Answerable questions answered | 25 / 29 |
| Unanswerable questions correctly rejected | 4 / 4 |
| False abstentions | 4 |
| Generated answers passing citation validation | 25 / 25 |
| Generation errors | 0 |
| Average response time | 34.62 seconds |

*Citation validation is mechanical: it verifies that cited document IDs belong to the retrieved evidence. It does not independently establish that every claim is supported by its cited source.*

### 6. Query Classifier Evaluation

The query classifier was evaluated on 43 questions:
- 33 relevant questions from the benchmark dataset.
- 5 irrelevant questions.
- 5 ambiguous questions.

The classifier uses Qwen 2.5 7B Instruct to categorize queries into `RELEVANT`, `IRRELEVANT`, and `AMBIGUOUS`.

#### Overall Results

| Metric | Result |
|---|---:|
| Total questions | 43 |
| Correct predictions | 42 |
| Incorrect predictions | 1 |
| Accuracy | **97.67%** |
| Average classification latency | 9.32 seconds |
| Inference errors | 0 |

#### Per-Class Performance

| Category | Precision | Recall | F1-score |
|---|---:|---:|---:|
| RELEVANT | 1.000 | 0.970 | 0.985 |
| IRRELEVANT | 1.000 | 1.000 | 1.000 |
| AMBIGUOUS | 0.833 | 1.000 | 0.909 |

#### Confusion Matrix

Rows represent actual categories and columns represent predicted categories.

| Actual / Predicted | RELEVANT | IRRELEVANT | AMBIGUOUS |
|---|---:|---:|---:|
| RELEVANT | 32 | 0 | 1 |
| IRRELEVANT | 0 | 5 | 0 |
| AMBIGUOUS | 0 | 0 | 5 |

#### Analysis

- All 5 irrelevant queries were correctly identified and rejected.
- All 5 ambiguous queries were correctly identified.
- 32 out of 33 relevant queries were correctly classified.
- The only misclassification was Q16: *"What was the private motive of every person named in the Panama Papers?"* It was classified as `AMBIGUOUS` instead of `RELEVANT`.

This demonstrates that the classifier performs well on the evaluated dataset, although broad domain-relevant questions can sometimes be confused with ambiguous queries.

**Note:** These results are based on a curated dataset of 43 questions and should not be interpreted as a guarantee of equivalent accuracy on unseen user queries.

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

