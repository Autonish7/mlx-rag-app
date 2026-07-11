"""
Terminal CLI for the RAG agent — now a THIN wrapper over engine.py.
All the real logic (routing, tools, generation) lives in the Engine, shared
with the web API (server.py). This file only handles terminal input/output.

  python rag_agent.py     (documents must already be ingested via ingest.py)
Commands: /exit  /reset  /help
"""

import sys
import select

from engine import Engine


def read_user_input(prompt):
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
    print("Loading engine (model + embeddings + DB)...")
    engine = Engine()
    if engine.stats()["chunks"] == 0:
        print("\n⚠ No chunks in the DB. Run `python ingest.py` first.")
        return

    history = []

    print("\n" + "=" * 64)
    print("  RAG agent (tool use) — ask about content OR the library itself")
    print("  Commands: /exit  /reset  /help")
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
            history = []
            print("[memory cleared]\n"); continue
        if q == "/help":
            print("  /exit  /reset  /help\n"); continue

        parts = []
        for event in engine.run(q, history):
            kind = event["type"]
            if kind == "route":
                a = event["arguments"]
                print(f"\033[2m  [router → {event['tool']}({a if a else ''})]\033[0m")
            elif kind == "sources":
                print(f"\033[2m  sources: {', '.join(event['sources'])}\033[0m")
            elif kind == "token":
                if not parts:
                    print("\033[1;32mAI:\033[0m ", end="", flush=True)
                print(event["text"], end="", flush=True)
                parts.append(event["text"])
            elif kind == "done":
                print("\n")

        answer = "".join(parts)
        history.append({"role": "user", "content": q})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
