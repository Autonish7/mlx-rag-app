"""
Ingestion pipeline (Level B: folder scan + content hashing).

Run:  python ingest.py            # scans the docs/ folder

For every .pdf/.txt/.md file in docs/:
  • compute a content hash (fingerprint of the file's bytes)
  • if the file is unknown OR its hash changed -> chunk, embed, store
  • if the file is unchanged            -> skip (no re-embedding)

This makes the pipeline IDEMPOTENT: run it as often as you like; it only does
work for files that are actually new or modified. Drop a file into docs/,
re-run, and it gets embedded automatically.
"""

import sys
import hashlib
from pathlib import Path

from rag_core import load_embedder, read_document, chunk_text, embed
from db import connect, init_schema

DOCS_DIR = "docs"
SUPPORTED = {".pdf", ".txt", ".md"}


def file_hash(path) -> str:
    """SHA-256 fingerprint of the file's bytes. Same bytes -> same hash."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ingest_file(conn, emb_model, emb_tok, path: Path) -> str:
    path_str = str(path)
    h = file_hash(path)

    with conn.cursor() as cur:
        cur.execute("SELECT id, content_hash FROM documents WHERE path = %s", (path_str,))
        row = cur.fetchone()

        if row and row[1] == h:
            return "skipped (unchanged)"          # <-- the dedup that avoids re-embedding

        # New or changed -> (re)build this document's chunks.
        chunks = chunk_text(read_document(path))
        print(f"    embedding {len(chunks)} chunks (in batches)...", flush=True)
        vecs = [v.tolist() for v in embed(emb_model, emb_tok, chunks)]  # MLX -> lists

        if row:                                   # changed file: drop old version first
            cur.execute("DELETE FROM documents WHERE id = %s", (row[0],))  # cascades to chunks

        cur.execute(
            "INSERT INTO documents (path, content_hash) VALUES (%s, %s) RETURNING id",
            (path_str, h),
        )
        doc_id = cur.fetchone()[0]

        for i, (text, vec) in enumerate(zip(chunks, vecs)):
            cur.execute(
                "INSERT INTO chunks (document_id, chunk_index, content, embedding) "
                "VALUES (%s, %s, %s, %s)",
                (doc_id, i, text, vec),
            )

    conn.commit()
    verb = "re-ingested (changed)" if row else "ingested (new)"
    return f"{verb} — {len(chunks)} chunks"


def main():
    Path(DOCS_DIR).mkdir(exist_ok=True)
    files = sorted(p for p in Path(DOCS_DIR).rglob("*") if p.suffix.lower() in SUPPORTED)

    conn = connect()
    init_schema(conn)

    print(f"Scanning '{DOCS_DIR}/' — found {len(files)} file(s).")
    if not files:
        print("  (drop .pdf/.txt/.md files into docs/ and re-run)")
        conn.close()
        return

    emb_model, emb_tok = load_embedder()
    for p in files:
        print(f"  {p.name}: {ingest_file(conn, emb_model, emb_tok, p)}")

    with conn.cursor() as cur:
        cur.execute("SELECT count(*) FROM documents")
        ndocs = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM chunks")
        nchunks = cur.fetchone()[0]
    print(f"\nDatabase now holds {ndocs} document(s) and {nchunks} chunk(s).")
    conn.close()


if __name__ == "__main__":
    main()
