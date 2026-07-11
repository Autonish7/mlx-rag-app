"""
Phase 3 (step 3) — Interactive RAG chatbot in the terminal.

Point it at a document and chat with it. Everything local (MLX).

  python rag_chat.py                         # uses the sample handbook
  python rag_chat.py path/to/your.pdf        # or your own PDF / .txt / .md

Commands while chatting:
  /exit          quit
  /reset         forget the conversation (keeps the loaded document)
  /sources       toggle showing which chunks were retrieved
  /help          list commands
"""

import mlx.core as mx
mx.metal.device_info = mx.device_info            # root-cause fix for deprecation warning
import truststore; truststore.inject_into_ssl()  # Zscaler TLS fix

import sys
import time
import select
from pathlib import Path
from mlx_lm import load as load_llm, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_embeddings import load as load_emb, generate as embed_texts

LLM_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
EMB_MODEL = "mlx-community/bge-small-en-v1.5-bf16"
CHUNK_WORDS, OVERLAP_WORDS, TOP_K = 80, 15, 3

SYSTEM_PROMPT = (
    "You are a helpful assistant answering questions about the user's document. "
    "Use ONLY the provided context to answer. If the answer is not in the context, "
    "say you don't know. Be concise and do not invent details."
)


# ---------- document -> chunks -> vectors ----------
def read_document(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8")


def chunk_text(text: str):
    words = text.split()
    chunks, start, step = [], 0, CHUNK_WORDS - OVERLAP_WORDS
    while start < len(words):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        start += step
    return chunks


def embed(emb_model, emb_tok, texts):
    vecs = embed_texts(emb_model, emb_tok, texts).text_embeds
    return vecs / mx.linalg.norm(vecs, axis=1, keepdims=True)  # normalize -> dot == cosine


# ---------- paste-aware input (from chat.py) ----------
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
    doc_path = sys.argv[1] if len(sys.argv) > 1 else "sample_docs/meridian_handbook.md"

    print("Loading models (chat + embeddings)...")
    llm, llm_tok = load_llm(LLM_MODEL)
    emb_model, emb_tok = load_emb(EMB_MODEL)
    sampler = make_sampler(temp=0.0)   # factual, repeatable answers

    # Build the index ONCE at startup (this is the work Phase 4 will make persistent).
    print(f"Reading and indexing: {doc_path}")
    chunks = chunk_text(read_document(doc_path))
    chunk_vecs = embed(emb_model, emb_tok, chunks)

    history = [{"role": "system", "content": SYSTEM_PROMPT}]  # conversation memory
    show_sources = True

    print("\n" + "=" * 64)
    print(f"  RAG chat ready — {len(chunks)} chunks from {Path(doc_path).name}")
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
            print("[conversation memory cleared]\n"); continue
        if q == "/sources":
            show_sources = not show_sources
            print(f"[showing sources: {show_sources}]\n"); continue
        if q == "/help":
            print("  /exit  /reset  /sources  /help\n"); continue

        # RETRIEVE: embed the question, score against every chunk, take top-k.
        # NOTE: retrieval uses only the current question. A vague follow-up like
        # "what about its weight?" may retrieve poorly — that's the 'query
        # rewriting' problem we can tackle later.
        q_vec = embed(emb_model, emb_tok, [q])[0]
        scores = chunk_vecs @ q_vec
        order = [int(i) for i in mx.argsort(-scores)[:TOP_K]]
        hits = [(float(scores[i]), chunks[i]) for i in order]

        if show_sources:
            print("\033[2m  retrieved:\033[0m")
            for score, ch in hits:
                print(f"\033[2m   [{score:0.3f}] {ch[:80].strip()}...\033[0m")

        # AUGMENT: build this turn's message (context + question), then send the
        # whole conversation (system + prior turns + this one) to the model.
        context = "\n\n".join(f"[Context {i+1}]\n{ch}" for i, (_, ch) in enumerate(hits))
        turn = {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"}
        prompt = llm_tok.apply_chat_template(history + [turn], add_generation_prompt=True)

        # GENERATE (streamed).
        print("\033[1;32mAI:\033[0m ", end="", flush=True)
        parts, last, t0 = [], None, time.time()
        for c in stream_generate(llm, llm_tok, prompt, max_tokens=400, sampler=sampler):
            print(c.text, end="", flush=True)
            parts.append(c.text); last = c
        answer = "".join(parts)

        # Save to memory WITHOUT the bulky context (keeps history lean); the plain
        # question + answer are enough for follow-up coherence.
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})

        if last:
            print(f"\n\033[2m[{last.generation_tokens} tok · {last.generation_tps:.1f} tok/s "
                  f"· {time.time() - t0:.1f}s]\033[0m\n")
        else:
            print()


if __name__ == "__main__":
    main()
