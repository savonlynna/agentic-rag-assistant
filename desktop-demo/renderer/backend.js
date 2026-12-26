// Offline backend for the desktop demo. Same methods as src/web/backend.js,
// so the shared app.js works unchanged.
//
// It mirrors the server's agent graph in miniature:
//   guardrail → retrieve (BM25) → grade → [rewrite → retrieve] → generate
// Demo mode writes an extractive answer from the best-matching sentences.
// Live mode asks Claude (via the main process) to write the answer.
(() => {
  "use strict";

  const COMPANY = "Larkspur Outdoor Co.";
  const desk = window.svlynnaDesktop;
  let mode = "demo";

  // ------------------------------------------------------------ text tools
  const STOP = new Set(("a an and are as at be by can could do does for from get got have how i if in into is it its " +
    "me my of on or our so than that the their them then there these they this to up us was we what when where " +
    "which who why will with would you your about any much many tell please").split(" "));
  const stem = (w) => w.replace(/(ies)$/, "y").replace(/(ing|ed|es|s)$/, "").replace(/(.)\1$/, "$1");
  const tokens = (t) => (t.toLowerCase().match(/[a-z0-9£]+/g) || []).filter((w) => !STOP.has(w)).map(stem).filter(Boolean);

  // Query rewriting: policy vocabulary for common phrasings.
  const SYNONYMS = {
    refund: ["return", "money back", "reimburse"], return: ["refund"], vacation: ["time off", "holiday", "leave", "day off"],
    holiday: ["vacation"], sick: ["ill", "illness"], ship: ["delivery", "shipping"], delivery: ["shipping"],
    price: ["cost", "plan"], cost: ["price"], support: ["help", "ticket"], gift: ["present"], broken: ["faulty", "damaged"],
    expense: ["receipt", "reimburse"], password: ["reset", "login"], remote: ["home", "wfh"],
    money: ["refund"], boot: ["footwear"], shoe: ["footwear"], faulty: ["damaged", "repair"], discount: ["off", "bulk"],
  };

  function rewrite(query) {
    const extra = [];
    for (const t of tokens(query)) for (const [k, v] of Object.entries(SYNONYMS)) if (stem(k) === t) extra.push(...v);
    return extra.length ? `${query} ${[...new Set(extra)].join(" ")}` : `${query} policy`;
  }

  // ------------------------------------------------------- documents/index
  let docs = []; // { doc_id, title, collection, chunks: [{ref?, section, text, toks}] }

  function parseMarkdown(text, fallbackTitle) {
    let title = null, heading = "", buf = [];
    const sections = [];
    const flush = () => { const b = buf.join("\n").trim(); if (b) sections.push([heading, b]); buf = []; };
    for (const line of text.split(/\r?\n/)) {
      const m = line.match(/^(#{1,3})\s+(.+?)\s*#*\s*$/);
      if (m) {
        if (m[1].length === 1 && title === null) { title = m[2]; flush(); heading = ""; continue; }
        flush(); heading = m[2];
      } else buf.push(line);
    }
    flush();
    return { title: title || fallbackTitle, sections };
  }

  const titleFromFile = (f) => f.replace(/\.[^.]+$/, "").replace(/[_-]+/g, " ").replace(/^./, (c) => c.toUpperCase());

  function addDocument(filename, text, collection) {
    const isMd = /\.(md|markdown)$/i.test(filename);
    const parsed = isMd ? parseMarkdown(text, titleFromFile(filename)) : { title: titleFromFile(filename), sections: [["", text.trim()]] };
    const chunks = [];
    for (const [section, body] of parsed.sections) {
      // Long sections are split on paragraphs (~220 words max per passage).
      let cur = [];
      const push = () => { if (cur.length) { const t = cur.join("\n\n"); chunks.push({ section, text: t, toks: tokens(section + " " + t) }); cur = []; } };
      for (const para of body.split(/\n{2,}/)) {
        if ((cur.join(" ") + " " + para).split(/\s+/).length > 220) push();
        cur.push(para.trim());
      }
      push();
    }
    if (!chunks.length) throw new Error("No readable text found in this file.");
    const doc_id = filename.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
    docs = docs.filter((d) => d.doc_id !== doc_id); // re-upload replaces
    docs.push({ doc_id, title: parsed.title, collection, chunks });
    rebuild();
    return { doc_id, title: parsed.title, chunks_indexed: chunks.length, vector_search: false };
  }

  // BM25 over all passages.
  let index = { N: 0, avgdl: 1, df: new Map(), passages: [] };
  function rebuild() {
    const passages = docs.flatMap((d) => d.chunks.map((c) => ({ ...c, doc: d })));
    const df = new Map();
    for (const p of passages) for (const t of new Set(p.toks)) df.set(t, (df.get(t) || 0) + 1);
    const avgdl = passages.reduce((a, p) => a + p.toks.length, 0) / Math.max(1, passages.length);
    index = { N: passages.length, avgdl, df, passages };
  }

  function search(query, k = 4) {
    const q = [...new Set(tokens(query))];
    const { N, avgdl, df, passages } = index;
    const k1 = 1.4, b = 0.75;
    const scored = passages.map((p) => {
      let s = 0;
      for (const t of q) {
        const n = df.get(t);
        if (!n) continue;
        const tf = p.toks.filter((x) => x === t).length;
        if (!tf) continue;
        const idf = Math.log(1 + (N - n + 0.5) / (n + 0.5));
        s += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (p.toks.length / avgdl)));
      }
      return { p, s };
    }).filter((x) => x.s > 0).sort((a, b) => b.s - a.s).slice(0, k);
    return scored.map(({ p, s }, i) => ({
      ref: i + 1, doc_id: p.doc.doc_id, title: p.doc.title, section: p.section,
      snippet: p.text, relevance_score: s,
    }));
  }

  // ---------------------------------------------------------------- agent
  const OUT_OF_SCOPE = `I can only answer questions using ${COMPANY}'s knowledge base: policies, the handbook, product documentation and FAQs.\n\nTry asking something like:\n- "What is our refund policy?"\n- "How do I request time off?"\n- "Which plans include priority support?"`;

  const synonymsOf = (t) => Object.entries(SYNONYMS).filter(([k]) => stem(k) === t).flatMap(([, v]) => v.flatMap(tokens));

  // Share of the question's terms the knowledge base knows (directly or via a synonym).
  function guardrail(query) {
    const q = [...new Set(tokens(query))];
    if (!q.length) return 0;
    const known = q.filter((t) => index.df.has(t) || synonymsOf(t).some((x) => index.df.has(x))).length;
    return Math.round((known / q.length) * 100);
  }

  // Greedy coverage: pick sentences that each add query terms not yet covered,
  // so a two-part question gets both parts answered. Questions (FAQ prompts)
  // are skipped; synonyms count half.
  function extractive(query, cites) {
    const direct = new Set(tokens(query));
    const expanded = new Set(tokens(rewrite(query)).filter((t) => !direct.has(t)));
    const weight = (t) => (direct.has(t) ? 1 : expanded.has(t) ? 0.5 : 0);
    const candidates = [];
    for (const c of cites) {
      // Split on sentence ends followed by whitespace, so "£14.95" and URLs stay whole.
      for (const raw of c.snippet.replace(/\n+/g, " ").split(/(?<=[.!?])\s+/)) {
        const text = raw.trim();
        if (text.endsWith("?")) continue;
        const terms = new Set(tokens(text).filter((t) => weight(t) > 0));
        if (terms.size) candidates.push({ text, ref: c.ref, terms, rank: c.ref });
      }
    }
    const covered = new Set(), picked = [];
    while (picked.length < 3) {
      let best = null, bestGain = 0;
      for (const cand of candidates) {
        if (picked.includes(cand)) continue;
        let gain = 0;
        for (const t of cand.terms) if (!covered.has(t)) gain += weight(t);
        gain -= cand.rank * 0.01; // prefer higher-ranked passages on ties
        if (gain > bestGain) { best = cand; bestGain = gain; }
      }
      if (!best || bestGain < 0.4) break;
      picked.push(best);
      best.terms.forEach((t) => covered.add(t));
    }
    if (!picked.length) return null;
    return picked.map((s) => `${s.text} [${s.ref}]`).join("\n\n");
  }

  async function ask(query) {
    const steps = [];
    const score = guardrail(query);
    if (score < 40) {
      steps.push(`Guardrail: scored ${score}/100, so outside the knowledge base`);
      return { answer: OUT_OF_SCOPE, citations: [], reasoning_steps: steps, retrieval_attempts: 0 };
    }
    steps.push(`Guardrail: scored ${score}/100, so the question is in scope`);

    let attempts = 1, searchQuery = query, rewritten = null;
    let cites = search(searchQuery);
    steps.push(`Searched the knowledge base: ${cites.length} passage${cites.length === 1 ? "" : "s"} found`);
    const relevant = (c) => c.length && c[0].relevance_score >= 1.2;
    if (!relevant(cites)) {
      rewritten = rewrite(query);
      attempts = 2;
      cites = search(rewritten);
      steps.push(`Graded the results as weak, rewrote the search and tried again: ${cites.length} found`);
    } else {
      steps.push("Graded the passages as relevant");
    }
    if (!relevant(cites)) {
      steps.push("Still nothing relevant, so answered “not found” instead of guessing");
      return {
        answer: `I couldn't find this in the knowledge base after ${attempts} searches. It may not be documented yet, or it may use different wording. Try rephrasing, or ask the document owner.`,
        citations: [], reasoning_steps: steps, retrieval_attempts: attempts, rewritten_query: rewritten,
      };
    }

    let answer;
    if (mode === "live") {
      const r = await desk.answer({
        company: COMPANY, question: query,
        excerpts: cites.map((c) => ({ ref: c.ref, title: c.title, section: c.section, text: c.snippet })),
      });
      answer = r.answer;
      steps.push(`Claude (${r.model}) wrote the answer from the ${cites.length} numbered passages: ${r.usage.input_tokens} in / ${r.usage.output_tokens} out tokens`);
    } else {
      answer = extractive(query, cites) || "The passages found don't state this directly. Open the sources below to check.";
      steps.push("Demo mode: built an extractive answer from the best-matching sentences (no AI). Switch to Live for Claude-written answers.");
    }
    return { answer, citations: cites, reasoning_steps: steps, retrieval_attempts: attempts, rewritten_query: rewritten };
  }

  // --------------------------------------------------------- settings UI
  function settingsDialog() {
    let dlg = document.getElementById("settings");
    if (!dlg) {
      dlg = document.createElement("dialog");
      dlg.id = "settings";
      dlg.innerHTML = `
        <form method="dialog" class="settings">
          <h2>Settings</h2>
          <fieldset><legend>Answer mode</legend>
            <label><input type="radio" name="m" value="demo"> <b>Demo</b>: offline, extractive answers from the passages. Free.</label>
            <label><input type="radio" name="m" value="live"> <b>Live</b>: Claude (claude-haiku-5-5) writes the answer, using your own API key.</label>
          </fieldset>
          <fieldset><legend>Anthropic API key</legend>
            <p class="hint">Stored encrypted on this computer with your system keychain. Only the question and the found passages are sent.</p>
            <div class="keyrow"><input id="key" type="password" placeholder="sk-ant-…" aria-label="Anthropic API key" autocomplete="off">
            <button type="button" id="key-save" class="btn">Save key</button><button type="button" id="key-clear" class="btn ghost">Remove</button></div>
            <p id="key-status" role="status"></p>
          </fieldset>
          <p class="about">Built by <b>svlynna</b>. Based on <a href="https://github.com/jamwithai/production-agentic-rag-course" target="_blank">production-agentic-rag-course</a> by Jam With AI (MIT). Source: <a href="https://github.com/savonlynna/svlynna_agentic-rag-assistant" target="_blank">GitHub</a></p>
          <div class="actions"><button class="btn" value="close">Done</button></div>
        </form>`;
      document.body.append(dlg);
      const status = dlg.querySelector("#key-status");
      const refresh = async () => {
        const s = await desk.keyStatus();
        status.textContent = s.hasKey ? "A key is saved." : s.canEncrypt ? "No key saved." : "Secure key storage is unavailable on this computer.";
        dlg.querySelectorAll("input[name=m]").forEach((r) => (r.checked = r.value === mode));
        return s;
      };
      dlg.refresh = refresh;
      dlg.querySelectorAll("input[name=m]").forEach((r) => r.addEventListener("change", async () => {
        if (r.value === "live" && !(await desk.keyStatus()).hasKey) {
          status.textContent = "Save an API key first, then switch to Live.";
          dlg.querySelector("input[value=demo]").checked = true;
          return;
        }
        setMode(r.value);
      }));
      dlg.querySelector("#key-save").addEventListener("click", async () => {
        try { await desk.saveKey(dlg.querySelector("#key").value); dlg.querySelector("#key").value = ""; status.textContent = "Key saved. You can switch to Live now."; }
        catch (e) { status.textContent = e.message; }
      });
      dlg.querySelector("#key-clear").addEventListener("click", async () => { await desk.clearKey(); if (mode === "live") setMode("demo"); refresh(); });
    }
    dlg.refresh();
    dlg.showModal();
  }

  function setMode(m) {
    mode = m;
    const pill = document.getElementById("mode");
    pill.textContent = m === "live" ? "Live: Claude API · change" : "Demo mode, offline · change";
    pill.classList.toggle("live", m === "live");
  }

  // ------------------------------------------------------------- startup
  for (const d of window.SAMPLE_DOCS || []) addDocument(d.filename, d.text, d.collection);
  window.addEventListener("DOMContentLoaded", () => {
    const pill = document.getElementById("mode");
    pill.setAttribute("role", "button");
    pill.tabIndex = 0;
    pill.style.cursor = "pointer";
    pill.addEventListener("click", settingsDialog);
    pill.addEventListener("keydown", (e) => (e.key === "Enter" || e.key === " ") && settingsDialog());
    const hint = document.getElementById("upload-hint");
    if (hint) hint.textContent = "Markdown or TXT. Drop here or browse.";
  });

  window.KB = {
    async info() { setTimeout(() => setMode(mode)); return { company: COMPANY, mode: "Demo mode, offline · change", live: false }; },
    suggestions: () => ["How long do refunds take, and can I return a gift?", "How many vacation days do new employees get?", "Which plans include priority support?"],
    async listDocuments() { return docs.map((d) => ({ doc_id: d.doc_id, title: d.title, collection: d.collection, chunks: d.chunks.length })); },
    async upload(file, collection) {
      if (!/\.(md|markdown|txt)$/i.test(file.name)) throw new Error("The desktop demo reads Markdown and TXT. The full server also reads PDF.");
      return addDocument(file.name, await file.text(), collection);
    },
    async deleteDocument(id) { docs = docs.filter((d) => d.doc_id !== id); rebuild(); },
    ask,
  };
})();
