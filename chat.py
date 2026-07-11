"""
Phase 1 — an interactive, streaming terminal chatbot (100% local, via MLX).

Concepts shown here:
  • Streaming    — print each token the instant it's generated.
  • Chat memory  — the model is stateless; WE keep the message history and
                   feed the whole conversation back every turn.
  • System prompt— a hidden first message that sets the assistant's behavior.
  • Sampling     — 'temperature' controls how creative vs. focused replies are.

Run:  python chat.py
Quit: type /exit   (also: /reset to clear memory, /help for commands)
"""

# --- Fix a harmless deprecation warning from inside mlx_lm. ---
# mlx_lm calls the renamed function mx.metal.device_info(), which prints a
# deprecation notice. Rather than suppress the message, we point the old name
# at the new one (mx.device_info) BEFORE importing mlx_lm — so the deprecated
# path is never taken and no warning is ever produced. (Root-cause fix.)
import mlx.core as mx
mx.metal.device_info = mx.device_info

# --- Corporate TLS fix (Zscaler) — must run before any network call. ---
import truststore
truststore.inject_into_ssl()

import sys
import time
import select
from mlx_lm import load, stream_generate
from mlx_lm.sample_utils import make_sampler

MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# The system prompt defines the assistant's persona/rules. It's the first
# message in the history and is sent every turn (the model re-reads it each time).
SYSTEM_PROMPT = (
    "You are a helpful, concise assistant running locally on the user's Mac. "
    "Answer clearly. If you are unsure, say so."
)

# 'temperature': 0.0 = deterministic/focused, higher = more varied/creative.
# 0.7 is a good conversational middle ground.
TEMPERATURE = 0.7
MAX_TOKENS = 800  # safety cap on how long a single reply can get


def read_user_input(prompt: str) -> str:
    """Read a message, correctly handling PASTED multi-line text.

    Why this exists: input() returns one line per Enter. When you paste code,
    the terminal sends many lines at once, so a naive loop would treat each
    line as a separate question. Trick: after reading the first line, we peek
    at stdin with select(); if more lines are ALREADY waiting (a paste, which
    arrives instantly), we keep reading and join them into one message. When
    you type normally, the human pause means nothing is waiting, so we submit
    after one line — single-line typing feels exactly the same as before.
    """
    sys.stdout.write(prompt)
    sys.stdout.flush()
    first = sys.stdin.readline()
    if not first:                       # Ctrl-D / end of input
        raise EOFError
    lines = [first.rstrip("\n")]
    # 0.05s is imperceptible when typing, but long enough to catch buffered
    # paste content (which is already sitting in the OS input buffer).
    while select.select([sys.stdin], [], [], 0.05)[0]:
        nxt = sys.stdin.readline()
        if not nxt:
            break
        lines.append(nxt.rstrip("\n"))
    return "\n".join(lines).strip()


def main():
    print(f"Loading {MODEL} (cached, so this is quick)...")
    model, tokenizer = load(MODEL)
    sampler = make_sampler(temp=TEMPERATURE)

    # The conversation history. Each item is {"role": ..., "content": ...}.
    # This list IS the chatbot's "memory".
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("\n" + "=" * 62)
    print("  Local chatbot ready.  Commands: /exit  /reset  /help")
    print("=" * 62 + "\n")

    while True:
        try:
            user_input = read_user_input("\033[1;36mYou:\033[0m ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # --- handle slash commands ---
        if user_input in ("/exit", "/quit"):
            print("Bye!")
            break
        if user_input == "/reset":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            print("[memory cleared]\n")
            continue
        if user_input == "/help":
            print("  /exit  — quit\n  /reset — forget the conversation\n  /help  — this help\n")
            continue

        # 1) Add the user's message to history.
        messages.append({"role": "user", "content": user_input})

        # 2) Turn the whole history into a single prompt string using THIS
        #    model's chat template (adds the special role markers the model
        #    was trained on). add_generation_prompt=True appends the cue that
        #    says "assistant, your turn".
        prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)

        # 3) Stream the reply, printing each chunk as it arrives.
        print("\033[1;32mAI:\033[0m ", end="", flush=True)
        reply_parts = []
        last = None
        t0 = time.time()
        for chunk in stream_generate(
            model, tokenizer, prompt, max_tokens=MAX_TOKENS, sampler=sampler
        ):
            print(chunk.text, end="", flush=True)
            reply_parts.append(chunk.text)
            last = chunk  # keep the final chunk for its stats

        # 4) Add the assistant's full reply back into history, so the NEXT
        #    turn has this context. (This is what makes it multi-turn.)
        full_reply = "".join(reply_parts)
        messages.append({"role": "assistant", "content": full_reply})

        # Small stats footer so you can watch performance while learning.
        if last is not None:
            print(
                f"\n\033[2m[{last.generation_tokens} tokens · "
                f"{last.generation_tps:.1f} tok/s · {time.time() - t0:.1f}s]\033[0m\n"
            )
        else:
            print()


if __name__ == "__main__":
    main()
