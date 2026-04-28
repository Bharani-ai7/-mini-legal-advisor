# ⚖️ Mini Legal Advisor

> Multi-Agent AI System using **RAG + MCP** for Context-Aware Indian Legal Assistance

---

## 📊 Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│                        FRONTEND (index.html)                     │
│  Dark-theme chat UI · Domain selector · Quick Qs · Upload        │
└───────────────────────────┬──────────────────────────────────────┘
                            │ HTTP (POST /query, POST /upload, etc.)
                            ▼
┌──────────────────────────────────────────────────────────────────┐
│                    FastAPI Backend (main.py)                      │
│  CORS · Pydantic validation · Async lifespan startup             │
└───────┬───────────────────────────────────────┬──────────────────┘
        │                                       │
        ▼                                       ▼
┌───────────────────┐                 ┌─────────────────────┐
│  LegalRAGPipeline │                 │  MCPContextManager  │
│  (rag_pipeline.py)│                 │  (mcp_context.py)   │
│                   │                 │                     │
│  Agent 1          │                 │  Session JSON files │
│  Domain Detector  │                 │  data/sessions/     │
│                   │                 └─────────────────────┘
│  Agent 2          │
│  Retriever        │──────────► ChromaDB (data/chroma_db/)
│                   │           10 pre-loaded Indian law docs
│  Agent 3          │
│  MCP Agent        │──────────► Session history merge
│                   │
│  Agent 4          │
│  Generator        │──────────► Groq API / OpenAI / Ollama / Fallback
└───────────────────┘
```

---

## 🤖 4-Agent Pipeline

| # | Agent | Role |
|---|-------|------|
| 1 | **Domain Detector** | Identifies legal field from query keywords (Criminal, Civil, Corporate…) |
| 2 | **Retriever** | Fetches top-4 relevant chunks from ChromaDB vector store |
| 3 | **MCP Context Agent** | Injects last-5-turns conversation history into the prompt |
| 4 | **Generator** | Produces structured legal answer via Groq LLM or fallback |

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend framework | FastAPI 0.115 |
| ASGI server | Uvicorn |
| LLM orchestration | LangChain 0.3.x |
| LLM (primary) | Groq API — `llama3-8b-8192` (free) |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) |
| Vector database | ChromaDB 0.5.3 (persisted to disk) |
| Session memory | MCP — JSON files on disk |
| Frontend | Pure HTML/CSS/JS (single file) |
| Python | 3.13 compatible |

---

## 📁 Project Structure

```
mini-legal-advisor/
├── backend/
│   ├── main.py           # FastAPI app, all endpoints
│   ├── rag_pipeline.py   # 4-agent RAG pipeline
│   └── mcp_context.py    # MCP session manager
├── frontend/
│   └── index.html        # Complete chat UI (single file)
├── data/
│   ├── legal_docs/       # Uploaded documents stored here
│   ├── chroma_db/        # ChromaDB persisted vector store
│   └── sessions/         # MCP session JSON files
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚙️ Setup & Run

### 1. Install dependencies
```bash
cd mini-legal-advisor
pip install -r requirements.txt
```

### 2. Configure environment
```bash
copy .env.example .env
# Edit .env and add your GROQ_API_KEY (free at console.groq.com)
```

### 3. Start the backend
```bash
cd backend
uvicorn main:app --reload --port 8000
```

### 4. Open the frontend
Open `frontend/index.html` directly in your browser — no build step needed.

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/query` | Submit legal question → structured answer |
| `POST` | `/upload-document` | Upload PDF/TXT/DOCX for indexing |
| `GET` | `/domains` | List available legal domains |
| `GET` | `/session/{id}/history` | Retrieve MCP session history |
| `DELETE` | `/session/{id}` | Clear session memory |
| `GET` | `/health` | System health check |

**POST /query payload:**
```json
{
  "query": "What are the grounds for divorce?",
  "session_id": "abc-123",
  "legal_domain": "Family"
}
```

**Response:**
```json
{
  "answer": "Under Hindu Marriage Act 1955...",
  "sources": [{"source": "Hindu Marriage Act, 1955", "domain": "Family"}],
  "legal_domain": "Family",
  "confidence": 0.87,
  "disclaimer": "For informational purposes only...",
  "session_id": "abc-123"
}
```

---

## 🔍 How RAG Works

```
Phase 1 — INDEXING
  Raw legal text → RecursiveCharacterTextSplitter (500 chars, 50 overlap)
  → HuggingFace embeddings (all-MiniLM-L6-v2, local)
  → ChromaDB (persisted to data/chroma_db/)

Phase 2 — RETRIEVAL
  User query → embed query → similarity search in ChromaDB
  → Top 4 most relevant chunks returned

Phase 3 — GENERATION
  Retrieved chunks + conversation history + system prompt
  → Groq LLM (llama3-8b-8192) → structured legal answer
```

---

## 🧠 How MCP Works

| Feature | Detail |
|---------|--------|
| **Session storage** | JSON files in `data/sessions/` |
| **History** | Last 10 query-answer pairs per session |
| **Persistence** | Survives server restarts |
| **Context injection** | Last 5 turns injected into each LLM prompt |
| **Domain tracking** | Active legal domain tracked per session |

---

## 📚 Pre-loaded Indian Legal Knowledge Base

10 topics indexed on first startup:

1. Indian Contract Act 1872
2. IPC Section 302 (Murder)
3. IPC Section 376 (Rape) + POCSO
4. IPC Section 420 (Cheating)
5. Consumer Protection Act 2019
6. RTI Act 2005
7. Labour Laws (Gratuity, Min Wages, Maternity, Factories)
8. Transfer of Property Act 1882
9. Hindu Marriage Act 1955
10. Companies Act 2013
11. Constitution — Articles 14, 15, 19, 21, 32
12. IT Act 2000

---

## ⚠️ Disclaimer

> This system provides **educational and informational** content about Indian law.
> It does **not** constitute formal legal advice.
> Always consult a qualified advocate or legal professional for advice specific to your situation.
