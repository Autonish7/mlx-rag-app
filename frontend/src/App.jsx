import { useState, useEffect, useRef } from "react";
import "./App.css";

// Where our FastAPI backend lives (Phase 5).
const API = "http://127.0.0.1:8000";

export default function App() {
  // --- STATE: change these and React redraws the screen automatically ---
  const [messages, setMessages] = useState([]); // [{role, content, tool?, sources?}]
  const [input, setInput] = useState("");        // the text box contents
  const [busy, setBusy] = useState(false);        // is a request in flight?
  const [docs, setDocs] = useState([]);           // the document library
  const scrollRef = useRef(null);                 // handle to the scroll area

  // --- EFFECT: runs once on load — fetch the document list from the backend ---
  useEffect(() => {
    fetch(`${API}/documents`)
      .then((r) => r.json())
      .then((d) => setDocs(d.documents))
      .catch(() => setDocs([]));
  }, []);

  // --- EFFECT: whenever messages change, scroll to the newest one ---
  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages]);

  // Update the LAST message (the assistant's) as streamed events arrive.
  function applyEvent(ev) {
    setMessages((prev) => {
      const next = [...prev];
      const last = { ...next[next.length - 1] };
      if (ev.type === "route") last.tool = ev.tool;
      else if (ev.type === "sources") last.sources = ev.sources;
      else if (ev.type === "token") last.content += ev.text;
      next[next.length - 1] = last;
      return next;
    });
  }

  async function send() {
    const question = input.trim();
    if (!question || busy) return;
    setInput("");
    setBusy(true);

    // History = prior turns as {role, content}, for the backend's memory.
    const history = messages.map((m) => ({ role: m.role, content: m.content }));

    // Show the user's message + an empty assistant bubble we'll fill in live.
    setMessages((prev) => [
      ...prev,
      { role: "user", content: question },
      { role: "assistant", content: "", tool: null, sources: [] },
    ]);

    try {
      const res = await fetch(`${API}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question, history }),
      });

      // --- STREAMING: read the response body piece by piece ---
      const reader = res.body.getReader();     // a stream of raw bytes
      const decoder = new TextDecoder();        // bytes -> text
      let buffer = "";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // SSE events are separated by a blank line ("\n\n").
        const parts = buffer.split("\n\n");
        buffer = parts.pop(); // last piece may be incomplete; keep for next read
        for (const part of parts) {
          const line = part.trim();
          if (!line.startsWith("data:")) continue;
          applyEvent(JSON.parse(line.slice(5).trim()));
        }
      }
    } catch (e) {
      applyEvent({ type: "token", text: `\n\n[error: ${e.message}]` });
    } finally {
      setBusy(false);
    }
  }

  // --- The UI (JSX) ---
  return (
    <div className="app">
      <header>
        <h1>📚 Chat with your documents</h1>
        <span className="docs">{docs.length} documents · local &amp; private</span>
      </header>

      <div className="messages" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="empty">
            Ask a question about your {docs.length} documents.
            <br />
            Try: “Which documents give advice on finance?”
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            {m.role === "assistant" && m.tool && (
              <div className="tool">🔧 {m.tool}</div>
            )}
            <div className="bubble">
              {m.content || (m.role === "assistant" && busy ? "…" : "")}
            </div>
            {m.sources && m.sources.length > 0 && (
              <div className="sources">sources: {m.sources.join(", ")}</div>
            )}
          </div>
        ))}
      </div>

      <div className="composer">
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => e.key === "Enter" && send()}
          placeholder="Ask about your documents…"
          disabled={busy}
        />
        <button onClick={send} disabled={busy}>
          {busy ? "…" : "Send"}
        </button>
      </div>
    </div>
  );
}
