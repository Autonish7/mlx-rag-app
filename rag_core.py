"""
Shared RAG building blocks: read a document, chunk it, embed text.
Used by both ingest.py (writing) and the chat (reading), so the chunking/
embedding logic lives in exactly ONE place.
"""

import mlx.core as mx
mx.metal.device_info = mx.device_info            # deprecation fix
import truststore; truststore.inject_into_ssl()  # Zscaler TLS fix

from pathlib import Path
from mlx_embeddings import load as load_emb, generate as embed_texts

EMB_MODEL = "mlx-community/bge-small-en-v1.5-bf16"
EMB_DIM = 384                 # bge-small produces 384-dim vectors
CHUNK_WORDS = 80
OVERLAP_WORDS = 15


def load_embedder():
    """Load the embedding model + tokenizer (no chat model needed to ingest)."""
    return load_emb(EMB_MODEL)


def read_document(path) -> str:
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


def embed(emb_model, emb_tok, texts, batch_size=32):
    """Return L2-normalized embeddings as an MLX array of shape (len(texts), 384).

    We process at most `batch_size` texts per model call. Embedding a huge list
    all at once explodes memory (attention cost grows with the batch), so we
    batch: peak memory stays flat no matter how big the document is. Each batch
    is evaluated (mx.eval) so its intermediate buffers are freed before the next.
    Normalized so cosine distance in Postgres behaves cleanly.
    """
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vecs = embed_texts(emb_model, emb_tok, batch).text_embeds
        vecs = vecs / mx.linalg.norm(vecs, axis=1, keepdims=True)
        mx.eval(vecs)                 # force compute now, release the batch's graph
        out.append(vecs)
    return mx.concatenate(out, axis=0)
