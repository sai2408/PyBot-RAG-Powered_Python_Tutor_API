from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn
from rag import index_documents, reindex_documents, is_indexed
from chat import get_response
import asyncio
from concurrent.futures import ThreadPoolExecutor


# ── App setup ─────────────────────────────────────────
app = FastAPI(
    title="PyBot API",
    description="RAG-powered Python tutor chatbot",
    version="1.0.0"
)

# ── In-memory session store ───────────────────────────
# session_id → conversation history
sessions = {}

# ── Index documents on startup ────────────────────────
'''@app.on_event("startup")
async def startup():
    print("\n[PyBot API] Starting up...")
    index_documents()
    print("[PyBot API] Ready!\n")'''

executor = ThreadPoolExecutor(max_workers=1)
@app.on_event("startup")
async def startup():
    print("\n[PyBot API] Starting up...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(executor, index_documents)
    print("[PyBot API] Ready!\n")

# ── Request / Response models ─────────────────────────
class ChatRequest(BaseModel):
    message:    str
    session_id: Optional[str] = "default"

class ChatResponse(BaseModel):
    reply:      str
    source:     str
    tokens:     int
    session_id: str
    turns:      int

class ReindexResponse(BaseModel):
    status:  str
    message: str

class HealthResponse(BaseModel):
    status:   str
    indexed:  bool
    sessions: int


# ── Endpoints ─────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health():
    """Check if the API is running and documents are indexed."""
    return HealthResponse(
        status   = "ok",
        indexed  = is_indexed(),
        sessions = len(sessions)
    )


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Send a message and get a reply.
    Pass the same session_id to maintain conversation memory.
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    # Get or create session history
    session_id = request.session_id
    if session_id not in sessions:
        sessions[session_id] = []

    history = sessions[session_id]

    try:
        result = get_response(request.message, history)

        # Update session with new history
        sessions[session_id] = result["history"]

        return ChatResponse(
            reply      = result["reply"],
            source     = result["source"],
            tokens     = result["tokens"],
            session_id = session_id,
            turns      = len(sessions[session_id]) // 2
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/reindex", response_model=ReindexResponse)
async def reindex():
    """Reindex all documents in the data/ folder."""
    try:
        reindex_documents()
        return ReindexResponse(
            status  = "ok",
            message = "Documents reindexed successfully."
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/session/{session_id}")
async def clear_session(session_id: str):
    """Clear conversation history for a session."""
    if session_id in sessions:
        del sessions[session_id]
        return {"status": "ok", "message": f"Session {session_id} cleared."}
    return {"status": "ok", "message": "Session not found."}


@app.get("/sessions")
async def list_sessions():
    """List all active sessions and their turn counts."""
    return {
        sid: len(hist) // 2
        for sid, hist in sessions.items()
    }


# ── Run ───────────────────────────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8080, reload=True)
