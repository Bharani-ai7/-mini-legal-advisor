"""
Mini Legal Advisor — MCP Context Manager
Manages per-session conversation memory persisted as JSON files on disk.
"""

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

SESSIONS_DIR = Path(os.getenv("SESSIONS_PATH", "../data/sessions"))


class MCPContextManager:
    """
    Model Context Protocol (MCP) session manager.
    Each session is stored as a JSON file on disk so that state
    survives server restarts.
    """

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        self.sessions_dir = Path(sessions_dir) if sessions_dir else SESSIONS_DIR
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        logger.info("MCPContextManager initialised — sessions dir: %s", self.sessions_dir)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _session_path(self, session_id: str) -> Path:
        safe_id = "".join(c for c in session_id if c.isalnum() or c in "-_")
        return self.sessions_dir / f"{safe_id}.json"

    def _load_session(self, session_id: str) -> Dict[str, Any]:
        path = self._session_path(session_id)
        if path.exists():
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except (json.JSONDecodeError, OSError) as exc:
                logger.warning("Corrupt session %s — resetting. Error: %s", path, exc)
        return {
            "session_id": session_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "history": [],
            "user_profile": {},
            "document_context": [],
            "active_domain": "General",
        }

    def _save_session(self, session_id: str, data: Dict[str, Any]) -> None:
        path = self._session_path(session_id)
        data["updated_at"] = datetime.now(timezone.utc).isoformat()
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
        except OSError as exc:
            logger.error("Failed to save session %s: %s", session_id, exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update_context(self, session_id: str, data: Dict[str, Any]) -> None:
        """Append a query entry to the session history (keeps last 10)."""
        session = self._load_session(session_id)
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "query": data.get("query", ""),
            "answer": data.get("answer", ""),
            "domain": data.get("domain", "General"),
            "confidence": data.get("confidence", 0.0),
        }
        session["history"].append(entry)
        session["history"] = session["history"][-10:]

        if data.get("domain"):
            session["active_domain"] = data["domain"]
        if data.get("user_profile"):
            session["user_profile"].update(data["user_profile"])
        if data.get("document_context"):
            existing = set(session["document_context"])
            for doc in data["document_context"]:
                if doc not in existing:
                    session["document_context"].append(doc)
                    existing.add(doc)

        self._save_session(session_id, session)
        logger.debug("Session %s updated (history: %d entries)", session_id, len(session["history"]))

    def get_context(self, session_id: str) -> Dict[str, Any]:
        """Return the full session dict."""
        return self._load_session(session_id)

    def get_history_summary(self, session_id: str) -> str:
        """Return a concise string of the last 5 conversation turns."""
        session = self._load_session(session_id)
        history: List[Dict[str, Any]] = session.get("history", [])
        if not history:
            return "No prior conversation history."
        lines: List[str] = []
        for idx, entry in enumerate(history[-5:], start=1):
            lines.append(f"[Turn {idx}] User: {entry.get('query', '')[:120]}")
            lines.append(f"           AI: {entry.get('answer', '')[:120]}")
        return "\n".join(lines)

    def clear_context(self, session_id: str) -> bool:
        """Delete the session file. Returns True on success."""
        path = self._session_path(session_id)
        if path.exists():
            try:
                path.unlink()
                logger.info("Session %s cleared.", session_id)
                return True
            except OSError as exc:
                logger.error("Could not delete session %s: %s", session_id, exc)
                return False
        return True

    def list_sessions(self) -> List[str]:
        """Return all known session ids."""
        return [p.stem for p in self.sessions_dir.glob("*.json")]
