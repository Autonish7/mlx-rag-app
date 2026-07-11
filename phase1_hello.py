"""
Phase 1 — "Hello, local AI."

The smallest possible MLX program that loads a real language model and
generates text. Run this once; it downloads the model (~4.3 GB) the first
time and caches it in ~/.cache/huggingface for all future runs.
"""

# --- Fix a harmless deprecation warning from inside mlx_lm (root-cause fix): ---
# point the old function name at the new one before importing mlx_lm.
import mlx.core as mx
mx.metal.device_info = mx.device_info

# --- Corporate TLS fix (Zscaler) ---
# Must run BEFORE any network call. Makes Python trust the macOS keychain,
# so Hugging Face downloads work behind the company's SSL-inspecting proxy.
import truststore
truststore.inject_into_ssl()

from mlx_lm import load, generate

# The model we want. "mlx-community/..." repos are pre-converted for MLX.
MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

print(f"Loading {MODEL} ...")
print("(first run downloads ~4.3 GB — later runs are instant)\n")

# load() returns two things:
#   model     — the neural network (the weights, on the GPU)
#   tokenizer — the translator between human text and the numbers ("tokens")
#               the model actually reads and writes.
model, tokenizer = load(MODEL)

# Chat/instruct models expect input wrapped in a specific "chat template"
# (special markers that say "here starts the user's turn", etc.). The tokenizer
# knows the correct template for THIS model, so we let it build the prompt.
messages = [
    {"role": "user", "content": "In two sentences, explain what a token is in an LLM."}
]
prompt = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,  # append the marker that says "now you, assistant, reply"
)

print("=" * 60)
# generate() runs the model and returns the reply.
# verbose=True prints the text as it's produced, plus tokens/sec at the end.
response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=200,   # stop after at most 200 tokens
    verbose=True,
)
print("=" * 60)
print("\n✅ Done. The model ran entirely on your Mac.")
