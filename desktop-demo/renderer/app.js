// Knowledge Assistant UI. Talks only to window.KB (see backend.js).
(() => {
  "use strict";
  const KB = window.KB;
  const $ = (s) => document.querySelector(s);
  const h = (tag, attrs = {}, ...kids) => {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "class") el.className = v;
      else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
      else if (v != null && v !== false) el.setAttribute(k, v === true ? "" : v);
    }
    for (const c of kids.flat()) if (c != null) el.append(c.nodeType ? c : String(c));
    return el;
  };

  function toast(msg) {
    const t = $("#toast");
    t.textContent = msg;
    t.classList.add("show");
    clearTimeout(toast.t);
    toast.t = setTimeout(() => t.classList.remove("show"), 2600);
  }

  // ------------------------------------------------------------- library
  async function refreshDocs() {
    let docs = [];
    try { docs = await KB.listDocuments(); } catch (e) { toast(e.message); }
    $("#doc-count").textContent = docs.length ? `${docs.length} document${docs.length > 1 ? "s" : ""}` : "";
    const list = $("#docs");
    if (!docs.length) {
      list.replaceChildren(h("li", { class: "empty" }, "No documents yet. Add a policy, handbook or FAQ below."));
      return;
    }
    list.replaceChildren(...docs.map((d) =>
      h("li", { class: "doc" },
        h("b", {}, d.title),
        h("small", {}, `${cap(d.collection)} · ${d.chunks} passage${d.chunks === 1 ? "" : "s"}`),
        h("button", {
          class: "rm", "aria-label": `Remove ${d.title}`, title: "Remove from knowledge base",
          onclick: async () => {
            try { await KB.deleteDocument(d.doc_id); toast(`Removed ${d.title}`); refreshDocs(); }
            catch (e) { toast(e.message); }
          },
        }, "Remove"))));
  }
  const LABELS = { hr: "HR", it: "IT" };
  const cap = (s) => LABELS[s] || (s || "general").replace(/^./, (c) => c.toUpperCase());

  async function uploadFile(file) {
    const drop = $("#drop");
    drop.classList.add("busy");
    $("#upload-hint").textContent = `Adding ${file.name}…`;
    try {
      const r = await KB.upload(file, $("#collection").value);
      toast(`Added “${r.title}”: ${r.chunks_indexed} passages${r.vector_search === false ? " (keyword search)" : ""}`);
      refreshDocs();
    } catch (e) {
      toast(e.message);
    } finally {
      drop.classList.remove("busy");
      $("#upload-hint").textContent = "PDF, Markdown or TXT. Drop here or browse.";
      $("#file-input").value = "";
    }
  }
  $("#file-input").addEventListener("change", (e) => e.target.files[0] && uploadFile(e.target.files[0]));
  const drop = $("#drop");
  drop.addEventListener("dragover", (e) => { e.preventDefault(); drop.classList.add("over"); });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    if (e.dataTransfer.files[0]) uploadFile(e.dataTransfer.files[0]);
  });

  // ------------------------------------------------------------- answers
  // Render plain text with paragraphs, "- " lists and [n] citation tabs.
  function renderAnswer(text, citations, turnId) {
    const byRef = new Map(citations.map((c) => [c.ref, c]));
    const frag = document.createDocumentFragment();
    const blocks = text.trim().split(/\n{2,}/);
    const bullet = /^\s*[-*•]\s+/;
    for (const block of blocks) {
      // A block may be "lead-in line(s)" followed by bullet lines: render as <p> + <ul>.
      const lines = block.split("\n");
      const firstBullet = lines.findIndex((l) => bullet.test(l));
      const lead = firstBullet === -1 ? lines : lines.slice(0, firstBullet);
      const items = firstBullet === -1 ? [] : lines.slice(firstBullet);
      if (lead.length) frag.append(h("p", {}, inline(lead.join("\n").replace(/\*\*/g, ""), byRef, turnId)));
      if (items.length) {
        frag.append(h("ul", {}, items.map((l) => h("li", {}, inline(l.replace(bullet, "").replace(/\*\*/g, ""), byRef, turnId)))));
      }
    }
    return frag;
  }

  function inline(text, byRef, turnId) {
    const out = [];
    let last = 0;
    for (const m of text.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)) {
      out.push(text.slice(last, m.index));
      for (const n of m[1].split(",").map((x) => Number(x.trim()))) {
        const c = byRef.get(n);
        out.push(c ? citeButton(c, turnId) : `[${n}]`);
      }
      last = m.index + m[0].length;
    }
    out.push(text.slice(last));
    return out;
  }

  function citeButton(c, turnId) {
    return h("button", {
      class: "cite", "aria-expanded": "false", "aria-controls": "sheet",
      title: `${c.title}${c.section ? " — " + c.section : ""}`,
      "data-turn": turnId, "data-ref": c.ref,
      onclick: (e) => openSheet(c, e.currentTarget),
    }, c.ref);
  }

  function openSheet(c, btn) {
    document.querySelectorAll(".cite[aria-expanded='true']").forEach((b) => b.setAttribute("aria-expanded", "false"));
    if (btn) btn.setAttribute("aria-expanded", "true");
    $("#sheet-ref").textContent = `Source ${c.ref}`;
    $("#sheet-title").textContent = c.title;
    $("#sheet-section").textContent = c.section || "";
    $("#sheet-text").textContent = c.snippet || "(excerpt not available)";
    $("#sheet-meta").textContent = c.relevance_score ? `Search relevance ${Number(c.relevance_score).toFixed(2)}` : "";
    $("#sheet").hidden = false;
    $("#sheet-close").focus();
  }
  $("#sheet-close").addEventListener("click", () => {
    $("#sheet").hidden = true;
    const open = document.querySelector(".cite[aria-expanded='true']");
    if (open) { open.setAttribute("aria-expanded", "false"); open.focus(); }
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape" && !$("#sheet").hidden) $("#sheet-close").click(); });

  let turnSeq = 0;
  async function ask(query) {
    query = query.trim();
    if (!query) return;
    $("#welcome")?.remove();
    const id = ++turnSeq;
    const answer = h("div", { class: "a" }, h("p", { class: "thinking" }, "Searching the knowledge base…"));
    const turn = h("article", { class: "turn" }, h("div", { class: "q" }, query), answer);
    $("#thread").append(turn);
    turn.scrollIntoView({ block: "end" });
    $("#ask-btn").disabled = true;
    try {
      const r = await KB.ask(query);
      const cites = r.citations || [];
      const usedRefs = new Set([...r.answer.matchAll(/\[(\d+(?:\s*,\s*\d+)*)\]/g)].flatMap((m) => m[1].split(",").map((x) => Number(x.trim()))));
      answer.replaceChildren(renderAnswer(r.answer, cites, id));
      if (!cites.length) answer.classList.add("notfound");
      const used = cites.filter((c) => usedRefs.has(c.ref));
      if (used.length) {
        turn.append(h("div", { class: "sources", "aria-label": "Sources" },
          used.map((c) => h("button", { class: "src", onclick: (e) => openSheet(c, turn.querySelector(`.cite[data-ref="${c.ref}"]`)) },
            h("b", {}, c.ref), c.title, c.section ? ` — ${c.section}` : ""))));
      }
      const steps = r.reasoning_steps || [];
      if (steps.length) {
        turn.append(h("details", { class: "trace" },
          h("summary", {}, `How the agent answered (${steps.length} ${steps.length === 1 ? "step" : "steps"}${r.retrieval_attempts > 1 ? `, ${r.retrieval_attempts} searches` : ""})`),
          h("ol", {}, steps.map((s) => h("li", {}, s))),
          r.rewritten_query ? h("p", {}, `Rewrote the search as: “${r.rewritten_query}”`) : null));
      }
    } catch (e) {
      answer.replaceChildren(h("p", { class: "err" }, e.message));
    } finally {
      $("#ask-btn").disabled = false;
      turn.scrollIntoView({ block: "end" });
    }
  }

  const q = $("#q");
  $("#ask-form").addEventListener("submit", (e) => { e.preventDefault(); const v = q.value; q.value = ""; autosize(); ask(v); });
  q.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("#ask-form").requestSubmit(); } });
  const autosize = () => { q.style.height = "auto"; q.style.height = q.scrollHeight + "px"; };
  q.addEventListener("input", autosize);

  // ----------------------------------------------------------------- boot
  (async () => {
    try {
      const info = await KB.info();
      $("#company").textContent = `${info.company} knowledge assistant`;
      document.title = `${info.company} · Knowledge Assistant`;
      const mode = $("#mode");
      mode.textContent = info.mode;
      mode.classList.toggle("live", !!info.live);
    } catch { /* API not reachable yet; leave defaults */ }
    $("#suggest").replaceChildren(...KB.suggestions().map((s) => h("button", { class: "chip", onclick: () => ask(s) }, s)));
    refreshDocs();
    q.focus();
  })();

  window.KBUI = { ask, openSheet, refreshDocs }; // used by the desktop demo's screenshot mode
})();
