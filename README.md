<div align="center">

# 🧠 TraceRAG

### *Privacy-First · Local-Compute · Zero Hallucination*

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Ollama](https://img.shields.io/badge/Ollama-black?style=for-the-badge&logo=ollama)](https://ollama.com/)
[![FAISS](https://img.shields.io/badge/FAISS-044F88?style=for-the-badge&logo=facebook)](https://github.com/facebookresearch/faiss)
[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![LangSmith](https://img.shields.io/badge/LangSmith-Tracing-orange?style=for-the-badge)](https://smith.langchain.com/)
[![gitcgr](https://gitcgr.com/badge/KolipakaRamesh/TraceRAG.svg)](https://gitcgr.com/KolipakaRamesh/TraceRAG)

</div>

---

## 🔭 Why TraceRAG?

**TraceRAG** gives you the full power of Retrieval-Augmented Generation without sending a single byte to the cloud. Built for developers, researchers, and enterprises who need document intelligence with data sovereignty guarantees.

Runs on **consumer-grade hardware (16 GB RAM, no GPU required)**.

### Core Pillars

| | |
|--|--|
| 🔒 **Radical Privacy** | Fully local — no API keys, no cloud egress, no telemetry |
| ⚡ **Resource Efficient** | CPU inference with Phi-2 and FAISS `IndexFlatIP` |
| 🔍 **Verbatim Transparency** | See exactly which chunk was retrieved and its similarity score |
| 🛡️ **Hallucination Guard** | LLM is never called when context is absent |
| 🔎 **Prompt Injection Shield** | Regex-based guard on every query before embedding |

---

## ⚙️ How It Works

### Ingestion Pipeline
1. **Parse** — PDF (PyMuPDF), DOCX (python-docx), plain TXT
2. **Chunk** — `RecursiveCharacterTextSplitter` with 512-char chunks, 64-char overlap
3. **Embed** — `nomic-embed-text` via Ollama (768-dim), with `search_document:` task prefix
4. **Store** — FAISS `IndexFlatIP` on L2-normalised vectors (cosine similarity). Persisted to disk with `.bak` rotation on every write

### Query Pipeline

```mermaid
sequenceDiagram
    participant U as User
    participant A as FastAPI
    participant G as Injection Guard
    participant E as Embedder (nomic-embed-text)
    participant V as FAISS Vector Store
    participant L as LLM (Phi)

    U->>A: POST /api/query
    A->>G: Sanitize query
    G-->>A: Clean query
    A->>E: embed (search_query: prefix)
    E-->>A: 768-dim vector
    A->>V: top-k cosine search
    V-->>A: chunks + similarity scores

    alt score < MIN_SIMILARITY (0.40)
        A->>L: General knowledge prompt
        L-->>A: Fallback answer
        A-->>U: JSON {error_code: GENERAL_KNOWLEDGE}
    else score >= 0.40
        A->>L: Context prompt (chunks + query)
        L-->>A: Grounded answer
        A-->>U: JSON {answer, retrieved_context, confidence}
    end
```

---

## 🚀 Setup

```bash
# 1. Pull models
ollama pull phi
ollama pull nomic-embed-text

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure (copy and edit)
cp .env.example .env   # or edit .env directly

# 4. Run
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

API docs available at **http://localhost:8000/docs**

---

## 📁 Project Structure

```
TraceRAG/
├── api/                  # FastAPI app, routes, middleware
│   └── routes/           # upload, query, chunks endpoints
├── retrieval/            # retrieve() — embed, search, threshold filter
├── services/
│   ├── embedding_service.py  # nomic-embed-text via Ollama
│   ├── chunking_service.py   # RecursiveCharacterTextSplitter
│   ├── vector_store.py       # FAISS index management + persistence
│   ├── upload_service.py     # End-to-end ingestion orchestration
│   └── llm_service.py        # Phi streaming inference
├── parsers/              # PDF, DOCX, TXT extractors
├── models/               # Pydantic request/response models
├── formatters/           # Confidence scoring & response assembly
├── config/               # Settings (pydantic-settings + .env)
├── logging_config/       # Structured logging (structlog)
└── storage/              # Runtime: FAISS index + metadata (gitignored)
```

---

## ⚙️ Configuration (`.env`)

| Variable | Default | Description |
|:---|:---|:---|
| `LLM_MODEL` | `phi` | Ollama model for generation |
| `EMBED_MODEL` | `nomic-embed-text` | Ollama model for embeddings |
| `MIN_SIMILARITY` | `0.40` | Cosine threshold; chunks below this are discarded |
| `TOP_K` | `5` | Max chunks passed to the LLM |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |
| `LANGSMITH_TRACING` | `false` | Enable LangSmith trace logging |

---

## 🔌 API Endpoints

| Method | Path | Description |
|:---|:---|:---|
| `POST` | `/api/upload` | Upload a PDF, DOCX, or TXT file |
| `POST` | `/api/query` | Query the RAG system |
| `GET` | `/api/chunks` | List all indexed chunks |

### Query Request / Response

```json
// POST /api/query
{ "query": "What is the premium amount?", "top_k": 5, "min_similarity": 0.40 }

// Response
{
  "query": "...",
  "retrieved_context": [
    { "source": "policy.pdf", "page": 2, "chunk_id": "...", "similarity_score": 0.72, "text": "..." }
  ],
  "llm_generated_answer": "...",
  "confidence": "Medium",
  "retrieval_count": 3,
  "latency_ms": 4200.5
}
```

---

## 🧪 Observability

When `LANGSMITH_TRACING=true`, every `embed_query`, `retrieve`, and LLM call is traced end-to-end in [LangSmith](https://smith.langchain.com/) under the project named in `LANGSMITH_PROJECT`.

Locally, all queries are appended to `logging_config/query_log.jsonl` with full latency breakdown.
