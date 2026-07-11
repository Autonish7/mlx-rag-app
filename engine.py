"""
The RAG engine — the shared "brain" used by BOTH the terminal CLI (rag_agent.py)
and the web API (server.py). Loads the models once, then answers questions with
tool use: route -> run a tool -> stream the answer.

Engine.run(question, history) is a generator of event dicts:
  {"type": "route",   "tool": ..., "arguments": {...}}   # which tool was chosen
  {"type": "sources", "sources": [...]}                   # retrieval receipts (if any)
  {"type": "token",   "text": "..."}                      # streamed answer, piece by piece
  {"type": "done"}
Interfaces just consume these events (print them, or send them over HTTP).
"""

import re
import json
import threading
import numpy as np

from rag_core import load_embedder, embed
from mlx_lm import load as load_llm, generate, stream_generate
from mlx_lm.sample_utils import make_sampler
from db import connect, search

LLM_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
TOP_K = 3

TOOLS = [
    {"name": "search_documents",
     "description": ("Search the CONTENT of the documents to answer questions about what they "
                     "say (facts, details, explanations, topics)."),
     "arguments": {"query": "a short search phrase"}},
    {"name": "find_documents_about",
     "description": ("Find WHICH documents cover a topic, ranked by relevance. Use for 'which "
                     "document/book/file is about / discusses / gives advice on X'. Finds ALL "
                     "relevant documents, not just one."),
     "arguments": {"topic": "the topic, as a short phrase"}},
    {"name": "list_documents",
     "description": ("List the names of all documents and how many there are. For 'what documents "
                     "do I have', 'name all documents', 'how many documents'."),
     "arguments": {}},
    {"name": "count_chunks",
     "description": "Get the total number of text chunks stored. For 'how many chunks are there'.",
     "arguments": {}},
]

ROUTER_SYSTEM = (
    "You are a router. Choose exactly ONE tool to answer the user's question. "
    "Respond with ONLY a JSON object of the form "
    '{"tool": "<tool_name>", "arguments": {...}} and nothing else.'
)
ANSWER_SYSTEM = (
    "You are a helpful assistant. Answer the user's question using ONLY the information "
    "provided below. Be concise. If it doesn't contain the answer, say you don't know."
)


class Engine:
    def __init__(self):
        self.conn = connect()
        self.llm, self.llm_tok = load_llm(LLM_MODEL)
        self.emb_model, self.emb_tok = load_embedder()
        self.sampler = make_sampler(temp=0.0)
        # MLX generation isn't safe to run concurrently; serialize requests.
        self._lock = threading.Lock()

    # ---------- introspection (used by /health and /documents) ----------
    def stats(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT count(*) FROM documents")
            docs = cur.fetchone()[0]
            cur.execute("SELECT count(*) FROM chunks")
            chunks = cur.fetchone()[0]
        return {"documents": docs, "chunks": chunks}

    def list_document_names(self):
        with self.conn.cursor() as cur:
            cur.execute("SELECT path FROM documents ORDER BY path")
            return [r[0].split("/")[-1] for r in cur.fetchall()]

    # ---------- tools ----------
    def _embed_query(self, text):
        return np.asarray(embed(self.emb_model, self.emb_tok, [text])[0].tolist(), dtype=np.float32)

    def _tool_search_documents(self, query):
        hits = search(self.conn, self._embed_query(query), k=TOP_K)
        info = "\n\n".join(f"[from {p.split('/')[-1]}]\n{c}" for c, p, _ in hits)
        sources = [f"{p.split('/')[-1]} ({s:0.3f})" for _, p, s in hits]
        return info, sources

    def _tool_find_documents_about(self, topic):
        q_vec = self._embed_query(topic)
        with self.conn.cursor() as cur:
            cur.execute(
                "SELECT d.path, max(1 - (c.embedding <=> %s)) AS best "
                "FROM chunks c JOIN documents d ON d.id = c.document_id "
                "GROUP BY d.path ORDER BY best DESC",
                (q_vec,),
            )
            scored = [(p.split("/")[-1], float(b)) for p, b in cur.fetchall()]
        top = scored[0][1]
        relevant = [n for n, s in scored if s >= top - 0.06]
        listing = "\n".join(f"- {n}: {s:.3f}" for n, s in scored)
        info = (f"Per-document relevance to '{topic}':\n{listing}\n\n"
                f"Documents clearly about this topic: {', '.join(relevant)}")
        return info, []

    def _tool_list_documents(self):
        names = self.list_document_names()
        listing = "\n".join(f"- {n}" for n in names) if names else "(none)"
        return f"There are {len(names)} document(s):\n{listing}", []

    def _tool_count_chunks(self):
        return f"There are {self.stats()['chunks']} text chunk(s) stored.", []

    # ---------- router ----------
    def _router_prompt(self, question):
        tool_lines = "\n".join(
            f'- {t["name"]}({", ".join(t["arguments"])}): {t["description"]}' for t in TOOLS)
        examples = (
            'Question: What is the warranty period?\n'
            '{"tool": "search_documents", "arguments": {"query": "warranty period"}}\n\n'
            'Question: Which documents give advice on finance?\n'
            '{"tool": "find_documents_about", "arguments": {"topic": "finance advice"}}\n\n'
            'Question: How many documents do I have?\n'
            '{"tool": "list_documents", "arguments": {}}\n\n'
            'Question: How many chunks are stored?\n'
            '{"tool": "count_chunks", "arguments": {}}'
        )
        user = f"Available tools:\n{tool_lines}\n\nExamples:\n{examples}\n\nQuestion: {question}"
        messages = [{"role": "system", "content": ROUTER_SYSTEM},
                    {"role": "user", "content": user}]
        return self.llm_tok.apply_chat_template(messages, add_generation_prompt=True)

    def route(self, question):
        raw = generate(self.llm, self.llm_tok, prompt=self._router_prompt(question),
                       max_tokens=120, sampler=make_sampler(temp=0.0), verbose=False)
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        call = None
        if m:
            try:
                call = json.loads(m.group(0))
            except json.JSONDecodeError:
                call = None
        valid = {t["name"] for t in TOOLS}
        if not call or call.get("tool") not in valid:
            return {"tool": "search_documents", "arguments": {"query": question}}
        return call

    def _run_tool(self, tool, args, question):
        if tool == "find_documents_about":
            return self._tool_find_documents_about(args.get("topic", question))
        if tool == "list_documents":
            return self._tool_list_documents()
        if tool == "count_chunks":
            return self._tool_count_chunks()
        return self._tool_search_documents(args.get("query", question))

    # ---------- main entry point ----------
    def run(self, question, history=None):
        history = history or []
        # Serialize generations (MLX isn't concurrency-safe). Acquire with a
        # timeout so a wedged request can never hang new ones forever, and use
        # try/finally so a client disconnect (GeneratorExit) always frees the lock.
        if not self._lock.acquire(timeout=180):
            yield {"type": "error", "message": "engine busy, try again"}
            return
        try:
            call = self.route(question)
            tool, args = call["tool"], call.get("arguments", {})
            yield {"type": "route", "tool": tool, "arguments": args}

            info, sources = self._run_tool(tool, args, question)
            if sources:
                yield {"type": "sources", "sources": sources}

            messages = ([{"role": "system", "content": ANSWER_SYSTEM}] + history
                        + [{"role": "user", "content": f"Information:\n{info}\n\nQuestion: {question}"}])
            prompt = self.llm_tok.apply_chat_template(messages, add_generation_prompt=True)

            for c in stream_generate(self.llm, self.llm_tok, prompt,
                                     max_tokens=500, sampler=self.sampler):
                yield {"type": "token", "text": c.text}
            yield {"type": "done"}
        finally:
            self._lock.release()
