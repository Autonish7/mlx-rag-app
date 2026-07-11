"""
Phase 5 — FastAPI backend for the local RAG agent.

Run:  uvicorn server:app --host 127.0.0.1 --port 8000
Then: GET  /health           -> status + counts
      GET  /documents         -> list of documents
      POST /chat {question, history?}  -> streamed answer (Server-Sent Events)

The model is loaded ONCE when the server starts (see lifespan), then reused for
every request — loading per request would add seconds of latency each time.
"""

import json
import queue
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from engine import Engine

engine: Engine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load models + connect to DB once.
    global engine
    print("Loading models + connecting to DB (once)...")
    engine = Engine()
    print("Engine ready.")
    yield
    # (shutdown cleanup could go here)


app = FastAPI(title="local-mlx-rag", lifespan=lifespan)

# Allow a browser front-end (React dev server) to call us during development.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # dev only; tighten to the real origin in production
    allow_methods=["*"],
    allow_headers=["*"],
)


class Turn(BaseModel):
    role: str        # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    question: str
    history: list[Turn] = []      # prior conversation, client-managed


@app.get("/health")
def health():
    return {"status": "ok", **engine.stats()}


@app.get("/documents")
def documents():
    return {"documents": engine.list_document_names()}


@app.post("/chat")
def chat(req: ChatRequest):
    """Stream the agent's response as Server-Sent Events.

    Each SSE message is one JSON event from engine.run(): a route decision,
    optional sources, then a stream of token events, then done. Starlette runs
    this sync generator in a threadpool, so the blocking MLX generation doesn't
    freeze the server's event loop.
    """
    history = [t.model_dump() for t in req.history]
    events: queue.Queue = queue.Queue()
    DONE = object()

    # Producer thread: runs the engine to completion on its OWN schedule, pushing
    # events into the queue. Because it's self-driven (not driven by the client
    # pulling), a client disconnect can't freeze it mid-generation — it always
    # finishes and releases the engine lock. It just fills the queue.
    def produce():
        try:
            for event in engine.run(req.question, history):
                events.put(event)
        finally:
            events.put(DONE)

    threading.Thread(target=produce, daemon=True).start()

    # Consumer: drain the queue to the client as SSE. If the client disconnects,
    # this generator stops, but the producer thread keeps going and cleans up.
    def event_stream():
        while True:
            event = events.get()
            if event is DONE:
                break
            yield f"data: {json.dumps(event)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")
