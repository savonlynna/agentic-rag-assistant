// HTTP backend for the web UI (served by the FastAPI app).
// The desktop demo replaces this file with an offline backend that has the
// same methods, so app.js is shared unchanged.
window.KB = {
  async info() {
    const r = await fetch("/api/v1/info");
    const j = await r.json();
    return { company: j.company, mode: `${j.llm_provider} · ${j.model}`, live: true };
  },

  suggestions() {
    return [
      "What is the refund policy?",
      "How many vacation days do new employees get?",
      "Which plans include priority support?",
    ];
  },

  async listDocuments() {
    const r = await fetch("/api/v1/documents");
    if (!r.ok) throw new Error("Could not load the document list.");
    return (await r.json()).documents;
  },

  async upload(file, collection) {
    const body = new FormData();
    body.append("file", file);
    body.append("collection", collection);
    const r = await fetch("/api/v1/documents", { method: "POST", body });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `Upload failed (${r.status}).`);
    return j;
  },

  async deleteDocument(docId) {
    const r = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!r.ok) throw new Error("Could not remove the document.");
  },

  async ask(query) {
    const r = await fetch("/api/v1/ask-agentic", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, top_k: 4, use_hybrid: true }),
    });
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(j.detail || `Request failed (${r.status}).`);
    return j; // { answer, citations[], reasoning_steps[], retrieval_attempts, rewritten_query }
  },
};
