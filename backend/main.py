"""
Mini Legal Advisor — FastAPI Backend
Run: uvicorn main:app --reload --port 8000
"""

import logging
import os
import shutil
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

load_dotenv()

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, os.getenv("LOG_LEVEL", "INFO")),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mini-legal-advisor")

# ── Paths (resolved relative to this file so it works from any cwd) ──────────
BASE_DIR = Path(__file__).resolve().parent.parent
CHROMA_PATH = os.getenv("CHROMA_DB_PATH") or str(BASE_DIR / "data" / "chroma_db")
SESSIONS_PATH = os.getenv("SESSIONS_PATH") or str(BASE_DIR / "data" / "sessions")
UPLOAD_DIR = BASE_DIR / "data" / "legal_docs"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── Legal Domains ─────────────────────────────────────────────────────────────
LEGAL_DOMAINS: List[str] = [
    "General",
    "Criminal",
    "Civil",
    "Corporate",
    "Family",
    "Property",
    "Labour",
    "Constitutional",
]

# ── Globals (set during startup) ──────────────────────────────────────────────
pipeline = None
mcp_manager = None


# ── Lifespan (replaces on_event) ──────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, mcp_manager
    logger.info("=" * 60)
    logger.info("  Mini Legal Advisor — starting up …")
    logger.info("=" * 60)

    try:
        from mcp_context import MCPContextManager
        from rag_pipeline import LegalRAGPipeline

        logger.info("Loading MCP Context Manager …")
        mcp_manager = MCPContextManager(sessions_dir=Path(SESSIONS_PATH))

        logger.info("Loading RAG Pipeline (this may take a minute on first run) …")
        pipeline = LegalRAGPipeline(chroma_path=CHROMA_PATH)

        logger.info("All systems ready. ✅")
    except Exception as exc:
        logger.error("Startup failed: %s", exc, exc_info=True)
        # Allow app to start so /health still responds
    yield
    logger.info("Mini Legal Advisor — shutting down.")


# ── FastAPI App ────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Mini Legal Advisor",
    description="Multi-Agent RAG + MCP system for Indian legal assistance.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic Models ────────────────────────────────────────────────────────────
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=3, max_length=2000, description="Legal question")
    session_id: Optional[str] = Field(default=None, description="Session identifier")
    legal_domain: Optional[str] = Field(default="General", description="Legal domain hint")


class QueryResponse(BaseModel):
    answer: str
    sources: List[Dict[str, str]]
    legal_domain: str
    confidence: float
    disclaimer: str
    session_id: str


class UploadResponse(BaseModel):
    status: str
    filename: str
    chunks: int
    message: str


class HealthResponse(BaseModel):
    status: str
    pipeline_ready: bool
    mcp_ready: bool
    app_name: str
    version: str


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """System health check."""
    return HealthResponse(
        status="ok",
        pipeline_ready=pipeline is not None,
        mcp_ready=mcp_manager is not None,
        app_name=os.getenv("APP_NAME", "Mini Legal Advisor"),
        version="1.0.0",
    )


@app.get("/domains", response_model=List[str], tags=["System"])
async def get_domains() -> List[str]:
    """Return available legal domains."""
    return LEGAL_DOMAINS


@app.post("/query", response_model=QueryResponse, tags=["Query"])
async def query_legal(request: QueryRequest) -> QueryResponse:
    """
    Main query endpoint — runs the 4-agent RAG pipeline and returns
    a structured legal answer with sources and confidence.
    """
    if pipeline is None or mcp_manager is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready. Please try again in a moment.")

    # Ensure session id
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # Get MCP context for this session
        history_summary = mcp_manager.get_history_summary(session_id)

        # Run RAG pipeline
        result: Dict[str, Any] = pipeline.query(
            query=request.query,
            session_id=session_id,
            legal_domain=request.legal_domain or "General",
            context=history_summary,
        )

        # Persist exchange to MCP session
        mcp_manager.update_context(
            session_id,
            {
                "query": request.query,
                "answer": result["answer"],
                "domain": result["domain"],
                "confidence": result["confidence"],
            },
        )

        return QueryResponse(
            answer=result["answer"],
            sources=result["sources"],
            legal_domain=result["domain"],
            confidence=round(result["confidence"], 2),
            disclaimer=(
                "⚠️ This response is for educational and informational purposes only. "
                "It does not constitute formal legal advice. Please consult a qualified "
                "advocate or legal professional for advice specific to your situation."
            ),
            session_id=session_id,
        )

    except Exception as exc:
        logger.error("Query error [session=%s]: %s", session_id, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Query processing failed: {exc}") from exc


@app.post("/upload-document", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Upload a PDF, TXT, or DOCX legal document and index it into ChromaDB.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not ready.")

    allowed_extensions = {".pdf", ".txt", ".docx"}
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: PDF, TXT, DOCX.",
        )

    # Save to disk
    save_path = UPLOAD_DIR / (file.filename or f"upload_{uuid.uuid4()}{suffix}")
    try:
        with open(save_path, "wb") as fh:
            shutil.copyfileobj(file.file, fh)
    except OSError as exc:
        raise HTTPException(status_code=500, detail=f"Could not save file: {exc}") from exc
    finally:
        await file.close()

    # Index into ChromaDB
    try:
        index_result = pipeline.index_document(str(save_path))
        return UploadResponse(
            status="success",
            filename=file.filename or save_path.name,
            chunks=index_result.get("chunks", 0),
            message=f"Document indexed successfully with {index_result.get('chunks', 0)} chunks.",
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/session/{session_id}/history", tags=["Session"])
async def get_session_history(session_id: str) -> Dict[str, Any]:
    """Return the full MCP session context for a given session id."""
    if mcp_manager is None:
        raise HTTPException(status_code=503, detail="MCP manager not ready.")
    try:
        return mcp_manager.get_context(session_id)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.delete("/session/{session_id}", tags=["Session"])
async def delete_session(session_id: str) -> Dict[str, str]:
    """Clear a session and all its history."""
    if mcp_manager is None:
        raise HTTPException(status_code=503, detail="MCP manager not ready.")
    success = mcp_manager.clear_context(session_id)
    if success:
        return {"status": "cleared", "session_id": session_id}
    raise HTTPException(status_code=500, detail="Failed to clear session.")
