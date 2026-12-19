# Video Link
https://drive.google.com/file/d/1vfPtTe9n7PPaTAVE8iKZZqstU19k7Pmm/view?usp=sharing

# NexusAI – AI Investigation Agent (Task 2)

An AI-powered investigation agent that searches a collection of documents, performs multi-step reasoning, and connects information across multiple sources to answer complex questions.

Unlike a basic Retrieval-Augmented Generation (RAG) system, this project uses an agent that can decide what information it needs, perform additional searches, and combine evidence from different documents to reach a conclusion.

## Features

- **Agentic Question Answering:** Uses a LangChain agent capable of deciding when and how to search for information.
- **Document Retrieval Tool:** Provides the agent with a document search tool backed by ChromaDB.
- **Multi-Hop Investigation:** Supports multiple searches to identify relationships between entities, companies, projects, and people.
- **Semantic Search:** Uses HuggingFace Sentence Transformers to generate embeddings and retrieve relevant document chunks.
- **Evidence-Grounded Responses:** Instructs the agent to base its answers on retrieved documents instead of fabricating information.
- **Source References:** Includes document references in the generated answers to make the investigation traceable.
- **Abstention:** Attempts to avoid unsupported conclusions and acknowledges when the available evidence is insufficient.
- **Local LLM Support:** Uses Ollama to run the language model locally.

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Agent Framework | LangChain |
| LLM | Qwen3 8B |
| LLM Runtime | Ollama |
| Embedding Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector Database | ChromaDB |
| Retrieval | Semantic Similarity Search |
| Dataset | MultiHop-RAG |

## Architecture

```text
                 USER QUESTION
                       |
                       v
              LANGCHAIN AGENT
                       |
                       v
             INVESTIGATION PLAN
                       |
                       v
             SEARCH DOCUMENTS TOOL
                       |
                       v
                CHROMADB STORE
                       |
                       v
             RELEVANT DOCUMENTS
                       |
                       v
              EVIDENCE ANALYSIS
                       |
           +-----------+-----------+
           |                       |
     More information         Evidence enough
       is required                  |
           |                       |
           v                       v
    Additional Search        FINAL ANSWER
           |                       |
           +----> Agent <----------+
                                   |
                                   v
                          SOURCE REFERENCES
```

### How It Works

1. **Dataset Preparation:** The MultiHop-RAG dataset is loaded and converted into text documents that can be processed by the retrieval pipeline.
2. **Document Ingestion:** Documents are loaded, split into smaller chunks, and prepared for embedding generation.
3. **Embedding Generation:** Each document chunk is converted into a vector using the `all-MiniLM-L6-v2` embedding model.
4. **Vector Storage:** The embeddings and associated metadata are stored in ChromaDB.
5. **Question Analysis:** The LangChain agent receives the user's question and determines what information needs to be investigated.
6. **Document Search:** The agent calls the `search_documents` tool to retrieve relevant chunks from the vector database.
7. **Multi-Step Investigation:** If the initial evidence is insufficient, the agent can perform additional searches to identify connections and combine facts from multiple documents.
8. **Answer Generation:** The agent generates a final response using the retrieved evidence and includes references to the supporting documents.

## Dataset

This project uses the [MultiHop-RAG Dataset](https://github.com/yixuantt/MultiHop-RAG), designed for questions that require information retrieval and reasoning across multiple sources.

The dataset contains:

- 609 source articles in the corpus
- 2,556 questions
- Documents containing information that can be used for multi-hop investigations

The dataset is used to build the document collection and test the agent's ability to answer questions that require connecting multiple pieces of information.

## Project Structure

```text
Task2/
│
├── data/
│   ├── documents/
│   └── multihop/
│       ├── corpus.json
│       ├── questions.json
│       └── eval_results.json
│
├── src/
│   ├── prepare_dataset.py
│   ├── ingest.py
│   ├── retrieval.py
│   ├── tools.py
│   ├── agent.py
│   ├── evaluate_dataset.py
│   └── test_retrieval_depth.py
│
├── vector_db/          # Generated locally
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd NexusAI-RAG/Task2
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Install Ollama

Download and install Ollama from:

https://ollama.com/

Pull the required model:

```bash
ollama pull qwen3:8b
```

Ensure Ollama is running before starting the agent.

## Running the Project

Run the following commands from the `Task2` directory.

### Step 1: Prepare the Dataset

```bash
python src/prepare_dataset.py
```

This prepares the dataset and generates the text documents required for ingestion.

### Step 2: Ingest Documents

```bash
python src/ingest.py
```

This loads the documents, splits them into chunks, generates embeddings, and stores them in ChromaDB.

### Step 3: Run the Investigation Agent

```bash
python src/agent.py
```

The agent can now investigate questions using the document retrieval tool.

### Step 4: Run Evaluation

```bash
python src/evaluate_dataset.py
```

This evaluates the agent against a selected set of questions and saves the results for analysis.

## Sample Investigation

### Question

Find the connection between Company Alpha and Company Beta. Are there any common employees or shared projects?

### Investigation

The agent searches for information about Company Alpha, relevant employees, and associated projects. It then performs additional searches to investigate possible connections with Company Beta.

### Sample Evidence

- `company_a.txt` contains information about Company Alpha, its founding year, and Project Phoenix.
- `company_b.txt` contains information about Company Beta and the employees involved in the project.

### Sample Output

The agent identifies a connection between the two companies through the people and project information found in the documents.

It presents its conclusion along with references to the supporting source files.

*Note: This example illustrates the agent's multi-step investigation workflow using sample documents.*

## Evaluation

The project includes a reproducible evaluation pipeline that tests the agent's ability to answer questions requiring investigation across documents.

Evaluation covers:

- Multi-hop inference
- Entity and relationship identification
- Comparison questions
- Questions requiring multiple pieces of evidence
- Questions where information is insufficient

The evaluation output is stored in:

```text
data/multihop/eval_results.json
```

The results can be used to inspect generated answers, source references, and the agent's handling of different question types.

## Limitations

- Retrieval quality depends on the embedding model and the relevance of retrieved document chunks.
- The agent may fail to identify a connection if supporting evidence is not retrieved.
- Multi-step reasoning can introduce errors when the evidence is ambiguous or incomplete.
- Source references indicate retrieved documents but do not guarantee that every claim is fully supported by them.
- The current evaluation uses a limited sample and does not represent performance across every possible investigation question.
- The system is intended as an experimental document investigation agent rather than a production-ready research platform.

## Future Improvements

- Improve retrieval quality through hybrid search and reranking.
- Introduce stronger evidence verification for individual claims.
- Improve multi-hop question decomposition.
- Expand evaluation to cover a larger and more diverse question set.
- Add a user interface for interactive investigations and evidence inspection.

## References

- [MultiHop-RAG Dataset](https://github.com/yixuantt/MultiHop-RAG)
- [LangChain Documentation](https://python.langchain.com/docs/introduction/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama](https://ollama.com/)
