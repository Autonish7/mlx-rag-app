"""
Phase 3 (step 2) — A complete, minimal RAG pipeline (in memory, terminal).

Flow:
  LOAD a document -> CHUNK it -> EMBED each chunk (build an index)
  then per question:  EMBED question -> RETRIEVE closest chunks
                      -> AUGMENT a prompt with them -> GENERATE an answer.

Everything runs locally: bge-small for embeddings, Qwen2.5-7B for generation.
"""

import mlx.core as mx
mx.metal.device_info = mx.device_info
import truststore; truststore.inject_into_ssl()

from pathlib import Path
from mlx_lm import load as load_llm, stream_generate
from mlx_lm.sample_utils import make_sampler
from mlx_embeddings import load as load_emb, generate as embed_texts

LLM_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
EMB_MODEL = "mlx-community/bge-small-en-v1.5-bf16"

CHUNK_WORDS = 80      # target chunk size (in words)
OVERLAP_WORDS = 15    # words shared between neighbouring chunks
TOP_K = 3             # how many chunks to retrieve per question

# Grounding instruction: this is what keeps the model HONEST — it must answer
# from the provided context, and admit when the answer isn't there.
SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using ONLY the "
    "context provided. If the answer is not in the context, say you don't know. "
    "Be concise and do not invent details."
)


# ---------- 1. LOAD ----------
def read_document(path: str) -> str:
    p = Path(path)
    if p.suffix.lower() == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(str(p)).pages)
    return p.read_text(encoding="utf-8")


# ---------- 2. CHUNK ----------
def chunk_text(text: str):
    """Split into overlapping word-windows. Real systems chunk by tokens and
    sentence boundaries; word windows are the same idea, easier to read."""
    words = text.split()
    chunks, start = [], 0
    step = CHUNK_WORDS - OVERLAP_WORDS
    while start < len(words):
        chunks.append(" ".join(words[start:start + CHUNK_WORDS]))
        start += step
    return chunks


# ---------- 3. EMBED (helpers) ----------
def embed(emb_model, emb_tok, texts):
    """L2-normalized embeddings so dot product == cosine similarity."""
    vecs = embed_texts(emb_model, emb_tok, texts).text_embeds
    return vecs / mx.linalg.norm(vecs, axis=1, keepdims=True)


# ---------- 4. RETRIEVE ----------
def retrieve(question, chunks, chunk_vecs, emb_model, emb_tok, k=TOP_K):
    q_vec = embed(emb_model, emb_tok, [question])[0]     # (384,)
    scores = chunk_vecs @ q_vec                          # dot with every chunk -> (n_chunks,)
    order = mx.argsort(-scores)                          # sort high -> low
    top = [int(i) for i in order[:k]]
    return [(float(scores[i]), chunks[i]) for i in top]


def main():
    print("Loading models (chat + embeddings)...")
    llm, llm_tok = load_llm(LLM_MODEL)
    emb_model, emb_tok = load_emb(EMB_MODEL)
    sampler = make_sampler(temp=0.0)   # temp 0 = factual/repeatable for Q&A

    # Build the index ONCE (chunk + embed the document).
    text = read_document("sample_docs/meridian_handbook.md")
    chunks = chunk_text(text)
    chunk_vecs = embed(emb_model, emb_tok, chunks)
    print(f"Indexed {len(chunks)} chunks from the handbook.\n")

    # A couple in the doc, one deliberately NOT in the doc (to test honesty).
    questions = [
        "How much does the accidental damage plan cost and how long do I have to buy it?",
        "How long does the battery last and how big is it?",
        "What colors does the laptop come in?",   # not in the document
    ]

    for q in questions:
        print("=" * 70)
        print(f"Q: {q}\n")

        hits = retrieve(q, chunks, chunk_vecs, emb_model, emb_tok)
        print(f"Retrieved top {len(hits)} chunks (score = meaning similarity):")
        for score, ch in hits:
            preview = ch[:90].replace("\n", " ")
            print(f"   [{score:0.3f}] {preview}...")

        # AUGMENT: stitch retrieved chunks into the prompt as context.
        context = "\n\n".join(f"[Context {i+1}]\n{ch}" for i, (_, ch) in enumerate(hits))
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {q}"},
        ]
        prompt = llm_tok.apply_chat_template(messages, add_generation_prompt=True)

        # GENERATE.
        print("\nA: ", end="", flush=True)
        for chunk in stream_generate(llm, llm_tok, prompt, max_tokens=300, sampler=sampler):
            print(chunk.text, end="", flush=True)
        print("\n")


if __name__ == "__main__":
    main()
