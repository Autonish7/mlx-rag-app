"""
Phase 4 — Interactive RAG chat backed by Postgres + pgvector.

Difference from rag_chat.py: it does NOT read or embed any documents at
startup. All chunks + embeddings already live in the database (put there by
ingest.py). We just connect and query. It also searches across your WHOLE
library of ingested documents at once.

  1) python ingest.py       # embed documents into the DB (once / on change)
  2) python rag_chat_db.py   # chat against everything in the DB

Commands: /exit  /reset  /sources  /help
"""

import sys
import time
import select
import numpy as np

from rag_core import load_embedder, embed
from mlx_lm import load as load_llm, stream_generate
from mlx_lm.sample_utils import make_sampler
from db import connect, search

LLM_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
TOP_K = 3

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about the user's documents. "
    "Use ONLY the provided context to answer. If the answer is not in the context, "
    "say you don't know. Be concise and do not invent details."
)


def read_user_input(prompt: str) -> str:
    sys.stdout.write(prompt); sys.stdout.flush()
    first = sys.stdin.readline()
    if not first:
        raise EOFError
    lines = [first.rstrip("\n")]
    while select.select([sys.stdin], [], [], 0.05)[0]:
        nxt = sys.stdin.readline()
        if not nxt:
            break
        lines.append(nxt.rstrip("\n"))
    return "\n".join(lines).strip()


def main():
    print("Connecting to database + loading models...")
    conn = connect()
    llm, llm_tok = load_llm(LLM_MODEL)
    emb_model, emb_tok = load_embedder()
    sampler = make_sampler(temp=0.0)

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM chunks")
        n = cur.fetchone()[0]
    if n == 0:
        print("\n⚠ No chunks in the database. Run `python ingest.py` first.")
        return

    history = [{"role": "system", "content": SYSTEM_PROMPT}]
    show_sources = True

    print("\n" + "=" * 64)
    print(f"  RAG chat (DB-backed) — {n} chunks indexed in Postgres")
    print("  Commands: /exit  /reset  /sources  /help")
    print("=" * 64 + "\n")

    while True:
        try:
            q = read_user_input("\033[1;36mYou:\033[0m ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!"); break
        if not q:
            continue
        if q in ("/exit", "/quit"):
            print("Bye!"); break
        if q == "/reset":
            history = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[memory cleared]\n"); continue
        if q == "/sources":
            show_sources = not show_sources
            print(f"[showing sources: {show_sources}]\n"); continue
        if q == "/help":
            print("  /exit  /reset  /sources  /help\n"); continue

        # RETRIEVE from the DB: embed the question, let Postgres find closest chunks.
        # numpy float32 array so pgvector sends it as a 'vector' param (not float[]).
        q_vec = np.asarray(embed(emb_model, emb_tok, [q])[0].tolist(), dtype=np.float32)
        hits = search(conn, q_vec, k=TOP_K)   # [(content, path, similarity), ...]

        if show_sources:
            print("\033[2m  retrieved:\033[0m")
            for content, path, sim in hits:
                name = path.split("/")[-1]
                print(f"\033[2m   [{sim:0.3f}] ({name}) {content[:70].strip()}...\033[0m")

        context = "\n\n".join(
            f"[Context {i+1} — from {path.split('/')[-1]}]\n{content}"
            for i, (content, path, _) in enumerate(hits)
        )
        turn = {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}
        prompt = llm_tok.apply_chat_template(history + [turn], add_generation_prompt=True)

        print("\033[1;32mAI:\033[0m ", end="", flush=True)
        parts, last, t0 = [], None, time.time()
        for c in stream_generate(llm, llm_tok, prompt, max_tokens=400, sampler=sampler):
            print(c.text, end="", flush=True)
            parts.append(c.text); last = c
        answer = "".join(parts)

        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})

        if last:
            print(f"\n\033[2m[{last.generation_tokens} tok · {last.generation_tps:.1f} tok/s "
                  f"· {time.time() - t0:.1f}s]\033[0m\n")
        else:
            print()

    conn.close()


if __name__ == "__main__":
    main()
