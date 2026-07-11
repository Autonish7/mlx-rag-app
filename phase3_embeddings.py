"""
Phase 3 (step 1) — Embeddings: turning text into "meaning vectors".

Goal: build intuition for the ONE idea that powers RAG. We turn sentences into
vectors (lists of 384 numbers) and measure how close they are. Texts with
similar MEANING end up close together — even when they share no words.
"""

import mlx.core as mx
mx.metal.device_info = mx.device_info          # (root-cause fix for the deprecation)
import truststore; truststore.inject_into_ssl()  # (Zscaler TLS fix)

from mlx_embeddings import load, generate

# A small, fast, high-quality English embedding model. bf16 = near-full
# precision (we DON'T 4-bit-quantize embedding models — accurate vectors matter).
EMB_MODEL = "mlx-community/bge-small-en-v1.5-bf16"


def embed(model, tokenizer, texts):
    """Return one L2-normalized 384-dim vector per input text.

    Normalizing (making each vector length 1) means the dot product of two
    vectors equals their COSINE SIMILARITY: 1.0 = identical meaning,
    0.0 = unrelated, negative = opposite. Clean and easy to compare.
    """
    out = generate(model, tokenizer, texts)
    vecs = out.text_embeds                       # shape: (num_texts, 384)
    norms = mx.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / norms                          # each row now has length 1


def cosine(a, b):
    """Cosine similarity of two already-normalized vectors = their dot product."""
    return float(mx.sum(a * b))


def main():
    print(f"Loading embedding model {EMB_MODEL} ...")
    model, tokenizer = load(EMB_MODEL)

    # ---- Demo 1: what does an embedding even look like? ----
    v = embed(model, tokenizer, ["The cat sat on the mat."])[0]
    print("\n1) A single sentence becomes a vector:")
    print(f"   dimensions: {v.shape[0]}")
    print(f"   first 8 numbers: {[round(float(x), 3) for x in v[:8]]}")

    # ---- Demo 2: meaning-similarity, NOT keyword matching ----
    query = "How do I reset my password?"
    candidates = [
        "I forgot my login credentials and can't sign in.",   # same meaning, no shared words
        "Steps to change your account passcode.",             # same topic, different words
        "My favorite recipe is banana bread.",                # unrelated
        "The weather in Bangalore is warm today.",            # unrelated
    ]

    all_vecs = embed(model, tokenizer, [query] + candidates)
    q_vec, cand_vecs = all_vecs[0], all_vecs[1:]

    scored = [(cosine(q_vec, cand_vecs[i]), candidates[i]) for i in range(len(candidates))]
    scored.sort(reverse=True)  # highest similarity first

    print(f'\n2) Query: "{query}"')
    print("   Ranked by MEANING similarity (cosine, 1.0 = identical):\n")
    for score, text in scored:
        bar = "█" * int(score * 30)
        print(f"   {score:0.3f} {bar:<30} {text}")

    print("\n💡 Notice: the top match shares almost NO words with the query —")
    print("   it matched on MEANING. That is what makes RAG search work.")


if __name__ == "__main__":
    main()
