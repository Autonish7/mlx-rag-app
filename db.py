"""
Database layer: connect to Postgres and create the schema.

We use psycopg (v3) as the driver and the pgvector adapter so Python lists
translate to/from the Postgres `vector` column automatically.
"""

import os
import psycopg
from pgvector.psycopg import register_vector
from rag_core import EMB_DIM

# Local brew Postgres uses your OS user with trust auth over the unix socket,
# so no password is needed. Override with DATABASE_URL if you ever need to.
DB_URL = os.environ.get("DATABASE_URL", "postgresql:///mlxrag")


def connect():
    conn = psycopg.connect(DB_URL)
    register_vector(conn)     # teach psycopg about the pgvector 'vector' type
    return conn


def init_schema(conn):
    """Create tables + a vector index if they don't exist (safe to call anytime)."""
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")

        # One row per file. content_hash is the fingerprint that lets us skip
        # files we've already ingested unchanged.
        cur.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id            SERIAL PRIMARY KEY,
                path          TEXT UNIQUE NOT NULL,
                content_hash  TEXT NOT NULL,
                ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
            );
        """)

        # Many rows per document. Each chunk stores its text AND its embedding.
        # ON DELETE CASCADE: deleting a document auto-deletes its chunks.
        cur.execute(f"""
            CREATE TABLE IF NOT EXISTS chunks (
                id           SERIAL PRIMARY KEY,
                document_id  INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
                chunk_index  INTEGER NOT NULL,
                content      TEXT NOT NULL,
                embedding    vector({EMB_DIM}) NOT NULL
            );
        """)

        # HNSW index = an "approximate nearest neighbour" index. It makes
        # similarity search fast at large scale (finds close vectors without
        # comparing against every row). vector_cosine_ops => optimized for the
        # <=> cosine-distance operator we'll query with.
        cur.execute("""
            CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw
            ON chunks USING hnsw (embedding vector_cosine_ops);
        """)
    conn.commit()


def search(conn, query_vec, k=3):
    """Return the k chunks whose embeddings are closest to query_vec.

    The database does the similarity search for us:
      embedding <=> query_vec   is cosine DISTANCE (0 = identical, 2 = opposite)
      ORDER BY that ascending    puts the most similar chunks first
      1 - distance               converts to a friendlier 'similarity' score

    This searches across ALL ingested documents at once, so answers can draw
    from your whole library — not just one file.
    """
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT c.content,
                   d.path,
                   1 - (c.embedding <=> %s) AS similarity
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s
            LIMIT %s
            """,
            (query_vec, query_vec, k),
        )
        return cur.fetchall()   # list of (content, path, similarity)
