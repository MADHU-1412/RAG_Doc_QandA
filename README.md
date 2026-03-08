# 🧠 DocMind — RAG Document Q&A Chatbot

> *"I built a system that chunks documents, embeds them with open-source models,
> stores vectors in FAISS, and retrieves context to answer questions accurately."*

## ✨ What This Does

Upload any PDF → ask natural-language questions → get accurate answers with source citations.

No OpenAI API key. No paid services. Runs entirely on your machine.

## Home Page
<img width="1366" height="692" alt="2" src="https://github.com/user-attachments/assets/194f4203-baa6-45c5-becc-5bbd5ed5f8f7" />


##Working 
<img width="1366" height="692" alt="1" src="https://github.com/user-attachments/assets/7f4891c1-3b6c-4f88-9597-b280e32d90ff" />


---

## 🏗️ Architecture

```
PDF Upload
    │
    ▼
PyPDFLoader  →  RecursiveCharacterTextSplitter
                  chunk_size=800, overlap=150
    │
    ▼
HuggingFace Embeddings
  model: all-MiniLM-L6-v2  (384-dim, ~80MB, CPU-fast)
    │
    ▼
FAISS Vector Index  ──────────────────────────────┐
  - Cosine similarity search                      │
  - MMR retrieval (diversity-aware, top-5 chunks) │
    │                                             │
    ▼                                             │
Prompt Template                                   │
  + Chat History (last 3 turns)                   │
  + Retrieved Context  ◄────────────────────────--┘
    │
    ▼
Ollama LLM  (local, private)
  Supported: llama3.2, mistral, phi3, gemma2
    │
    ▼
Streamed Answer  +  Source Attribution
```

---

## 🚀 Quick Start


## 🧩 Tech Stack

| Component | Technology | Why |
|-----------|-----------|-----|
| **UI** | Streamlit | Rapid prototyping, chat interface |
| **PDF Parsing** | PyPDF (LangChain) | Reliable page-by-page extraction |
| **Chunking** | RecursiveCharacterTextSplitter | Preserves sentence context |
| **Embeddings** | `all-MiniLM-L6-v2` (HuggingFace) | Fast, accurate, ~80MB, CPU-only |
| **Vector Store** | FAISS (CPU) | Sub-millisecond similarity search |
| **Retrieval** | MMR (Maximal Marginal Relevance) | Diverse, non-redundant chunks |
| **LLM** | Ollama (local) | Private, free, no API key |
| **Chaining** | LangChain | Prompt management, memory |

---

## 📂 Project Structure

```
rag-chatbot/
├── app.py            # Streamlit UI & chat logic
├── rag_engine.py     # Core RAG pipeline
├── requirements.txt  # Dependencies
├── setup.sh          # One-command setup
├── README.md
└── faiss_indices/    # Auto-created: persisted vector indices
```

---

## 💡 Key Concepts Demonstrated

### Embeddings
Dense vector representations of text. Similar meaning → similar vectors.
`all-MiniLM-L6-v2` maps any text to a 384-dimensional float vector in ~2ms on CPU.

### Vector Database (FAISS)
Facebook AI Similarity Search — an in-memory index for fast nearest-neighbor lookup
across millions of vectors. Here we use it to find the most relevant document chunks
for any query.

### Chunking Strategy
Documents are split into 800-token chunks with 150-token overlap so no sentence is
split across a chunk boundary, preserving context.

### MMR Retrieval
Maximal Marginal Relevance balances relevance *and* diversity — avoiding 5 nearly
identical chunks and instead surfacing different angles of the answer.

### RAG Chain
Retrieved chunks + user question + conversation history are assembled into a
structured prompt and sent to the LLM, which answers only from the provided context.

---

## 🎨 Features

- **Multi-PDF** — upload and query across multiple documents simultaneously
- **Source attribution** — every answer shows which page/document it came from
- **Chat history** — multi-turn conversations with context memory
- **Retrieval-only mode** — works without any LLM (just shows best matching chunks)
- **Persistent index** — FAISS index saved to disk, survives restarts
- **Stats panel** — chunk counts, processing times, document metadata

---

## 🔧 Configuration

Edit `rag_engine.py` to tune:

```python
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # swap for larger model
CHUNK_SIZE      = 800    # tokens per chunk
CHUNK_OVERLAP   = 150    # overlap between chunks
RETRIEVAL_K     = 5      # chunks retrieved per query
```

Alternative embedding models (better accuracy, slower):
- `sentence-transformers/all-mpnet-base-v2` — 768-dim, more accurate
- `BAAI/bge-large-en-v1.5` — state-of-the-art retrieval
- `nomic-ai/nomic-embed-text-v1` — long context (8192 tokens)

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Embedding speed | ~500 chunks/sec (CPU) |
| FAISS query latency | < 5ms |
| End-to-end (no LLM) | ~200ms |
| End-to-end (Ollama llama3.2) | 3–10s |
| Memory per 100-page PDF | ~50MB |

---

## 🗺️ Roadmap

- [ ] ChromaDB persistent backend (alternative to FAISS)
- [ ] Re-ranking with cross-encoder
- [ ] Multi-modal: image extraction from PDFs
- [ ] REST API endpoint
- [ ] Docker compose for one-command deploy

---

## License

