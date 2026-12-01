# AI Knowledge Agent

AI Knowledge Agent is a local command-line assistant for asking questions across a collection of PDFs. It addresses a common problem with general-purpose chat models: a fluent answer can be hard to verify against your own documents. In retrieval mode the agent searches your corpus, asks Ollama to answer from the retrieved passages, and displays the cited text alongside the answer.

## Features

- Ingest a directory of PDFs or a single file. Unchanged files skip embedding, and modified files update their existing chunk IDs.
- Ask document questions with filename, chunk number, and source text in the answer.
- Ask general questions through the direct Ollama tool. Automatic routing uses recent history, and explicit modes let you choose the tool.
- Ask follow-up questions within a session. Retrieval mode can rewrite a follow-up as a standalone search query.
- Inspect the rewritten query and ranked Chroma distances for troubleshooting.

## Architecture

```mermaid
flowchart LR
    PDF[PDF files] --> Extract[pypdf extraction and chunking]
    Extract --> Embed[Ollama embeddings]
    Embed --> Chroma[(ChromaDB)]
    User[CLI question] --> Route{Tool selection}
    Memory[Session history] --> Route
    Route -->|Direct| LLM[Ollama chat]
    Route -->|Retrieve| Query[Standalone search query]
    Query --> Search[Embed and search]
    Chroma --> Search
    Search --> Context[Numbered source passages]
    Context --> LLM
    LLM --> Answer[Answer and cited passages when available]
    Answer --> Memory
```

The Python package uses pypdf for extraction, Ollama for chat and embeddings, ChromaDB for vector storage, and Pydantic Settings for configuration. Docker Compose runs the Chroma server with a persistent volume.

## Requirements and installation

Use Python 3.10 or newer, an Ollama installation with enough disk and memory for your selected models, and Docker with Compose v2 or an existing Chroma server.

From the repository root, create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
Copy-Item .env.example .env
New-Item -ItemType Directory -Force data
```

On macOS or Linux, activate with `source .venv/bin/activate` and use `cp .env.example .env` and `mkdir -p data`.

## Start the services

Start Ollama through its desktop app or run `ollama serve` in another terminal if it is not already running. Then run:

```text
ollama pull gemma3:4b
ollama pull nomic-embed-text
docker compose up -d
```

Compose binds Chroma to localhost on port 8000 and stores data in its named volume. If you already have a Chroma server, set its address in `.env` and skip Compose. `docker compose stop` stops the service while keeping its data.

Environment variables override `.env` values.

| Setting | Default | Purpose |
| --- | --- | --- |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama endpoint |
| `CHAT_MODEL` | `gemma3:4b` | Routing, rewriting, and generation |
| `EMBEDDING_MODEL` | `nomic-embed-text` | Document and query embeddings |
| `CHROMA_HOST` / `CHROMA_PORT` | `127.0.0.1` / `8000` | Chroma HTTP server |
| `COLLECTION_NAME` | `documents` | Vector collection |
| `DATA_DIR` | `data` | Directory of PDFs |
| `RETRIEVAL_TOP_K` | `3` | Maximum retrieved passages per question |

Use a new collection and re-ingest the corpus if you switch embedding models. Changing the model can make stored vectors incompatible with new query vectors.

## Ingest and ask questions

Put text-based PDFs directly in `data/`, then run:

```text
ai-knowledge-agent ingest
ai-knowledge-agent chat
```

Use `ai-knowledge-agent ingest path/to/manual.pdf` to ingest one file. Re-run ingestion after edits. Batch ingestion continues after an unreadable or empty PDF and returns a nonzero exit status if any file failed. A missing PDF's index entries are retained as a safeguard and may still appear in retrieval.

Use `ai-knowledge-agent chat --mode retrieve` to always search PDFs, or `ai-knowledge-agent chat --mode direct` to bypass Chroma and the router. Type `exit` to leave the session.

Illustrative interaction for a PDF containing a warranty policy:

```text
Ask a question: How long is the warranty in the policy?
Retrieval query: How long is the warranty in the policy?
  Rank 1: warranty.pdf, chunk 0, distance 0.2300
Tool selected: RETRIEVE

Answer
------------------------------------------------------------
The standard warranty lasts two years [Source 1].

Sources
[Source 1] warranty.pdf, chunk 0
The standard warranty lasts two years.

Ask a question: What does it exclude?
```

Distances describe vector similarity and are diagnostic values. Citation labels identify the passages used by the answer.

## Tests

```text
python -m unittest discover -s tests -v
python -m compileall -q src tests
```

The test suite creates synthetic PDFs, uses an in-process Chroma collection, and mocks the Ollama calls. It needs neither a Docker daemon nor downloaded models.

## Limitations and future improvements

PDF extraction requires a text layer. Scans need OCR, and tables or multi-column layouts can extract out of order. Citations are chunk-level and label validation cannot prove that a claim follows from its cited passage. Routing and rewriting can misclassify ambiguous questions. Chat history lasts for the current process. Run ingestion serially for a given collection.

Legacy rows from previous versions are preserved and may appear alongside newly indexed chunks. For a clean rebuild, set a fresh collection name and ingest the desired corpus. Future work could add page-level citations, explicit deletion with a preview, and a small relevance evaluation dataset.

## License

MIT. See [LICENSE](LICENSE).
