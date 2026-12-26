# Portfolio: company knowledge assistant with cited answers

A portfolio build by svlynna. It is a working demo, not client work: the
documents describe a fictional company.

## Upwork portfolio entry (ready to paste)

**Project title**
AI knowledge assistant: cited answers from your company documents

**Your role**
Solo developer: agent design, backend, web UI, deployment, desktop demo

**Project description**
I built a private assistant that answers questions from a company's own documents. Every claim cites its source passage, one click away, and unanswerable questions get "not found" instead of a guess. An agent checks the question is in scope, searches by keyword and meaning, grades the results and retries with a better query. You upload PDF or Markdown files. It runs in Docker on your servers and has an API for helpdesks and bots. Portfolio demo with a sample knowledge base.

**Skills**
AI Agent Development · AI App Development · Chatbot Development · Software Architecture · Software Integration

**Media to upload, in this order**

| # | File | Caption |
|---|---|---|
| 1 | `screenshots/3-source-sheet.png` | A cited answer with the source passage open |
| 2 | `screenshots/2-cited-answer.png` | Every claim carries a numbered citation |
| 3 | `screenshots/4-agent-steps.png` | The steps the agent took to find the answer |
| 4 | `screenshots/5-out-of-scope.png` | Off-topic questions are turned away politely |
| 5 | `screenshots/1-welcome.png` | Welcome screen with suggested questions |

**Links**
- Code: https://github.com/savonlynna/svlynna_agentic-rag-assistant
- Windows demo: https://github.com/savonlynna/svlynna_agentic-rag-assistant/releases/latest

## Case study

### The problem

Staff and customers ask the same questions again and again: leave policy,
returns, setup steps. The answers exist in documents nobody can find. A
generic chatbot is worse than nothing if it makes answers up.

### What I built

I started from Jam With AI's
[production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course),
a teaching codebase that answers questions about research papers. I turned it
into a company knowledge assistant:

- **Answers people can check.** Each claim has a numbered citation that
  opens the exact document, section and passage it came from.
- **Answers only from your documents.** The model may use only the
  numbered passages it is given. A guardrail turns away off-topic questions. A grader
  checks whether the found passages are really relevant, and the assistant
  says "not found" when they aren't.
- **Better results on vague questions.** If the first search misses, the agent
  rewrites the question in the documents' own vocabulary and tries again (at
  most twice).
- **Upload and go.** PDF, Markdown and text files are split by section and
  indexed straight away. You can group them into collections (HR, IT, support) and
  limit a question to one collection.
- **Self-hosted.** It runs as four Docker containers, and your documents and
  index stay on your servers. With the Claude API (the default), only the
  question and the passages found for it are sent to Claude. With a local
  Ollama model, nothing leaves the building.
- **An HTTP API** for plugging the assistant into a helpdesk, an intranet,
  Slack, Telegram or n8n.
- **A Windows desktop demo** that works offline on a sample knowledge base.

### How it works

```
question → guardrail ─off-topic→ polite refusal + example questions
              │
           retrieve (keyword + meaning search, fused) ◀─┐
              │                                         │
           grade passages ─not relevant→ rewrite question
              │ relevant
           answer with [n] citations → answer + sources + agent steps
```

An "agent" here means the assistant decides its own next step: search
again, rewrite the question or answer. It is built as a LangGraph state graph, and each step is small and tested on its
own. Decisions such as the guardrail score, the relevance grade and the
rewritten query use Claude's structured outputs, so the graph never parses
free text.

### Fixed along the way

The upstream course code had bugs that stopped it working as a product. I
fixed them:

- The agent crashed on its first model call with Ollama.
- Answers came back without sources.
- The PDF parser and the text chunker crashed on some inputs.
- The API ignored the requested model, collection filter and result count.
- The tests hung trying to reach real services.

### What's real and what's sample

- **Sample:** the documents, which describe a fictional outdoor-gear company.
- **Real:**
  - the agent, search, upload, API and web UI
  - live mode in the desktop app, where Claude writes the answers with your
    own key

### What I verified

- 143 unit and API tests pass. They include an end-to-end run of the real
  agent graph with a scripted model, covering citations, the rewrite loop and
  the off-topic path.
- The packaged Windows app was run end to end; its screenshots come from that
  build.
- Not yet run: the full Docker stack with live Claude or Ollama answers. The
  agent tests use a scripted model in place of a real one.

### Tech stack

- **Backend:** Python, FastAPI, LangGraph
- **Search:** OpenSearch (BM25 plus vector search, fused)
- **Storage:** PostgreSQL, Redis
- **AI:** the Claude API (`claude-haiku-5-5`) or Ollama
- **Deployment:** Docker Compose
- **Desktop demo:** Electron

### Credits

Built on [production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course)
by Jam With AI (MIT). The company-assistant features, the bug fixes, the web UI
and the desktop demo are my additions, also under MIT.

## For proposals

> I built a private assistant that answers from a company's own documents.
> Every claim cites its source passage, and it says "not found" instead of
> guessing. It runs in Docker on your servers and has an API for your helpdesk
> or bots. Try the offline Windows demo, with no account or key needed: https://github.com/savonlynna/svlynna_agentic-rag-assistant/releases/latest
> (code: https://github.com/savonlynna/svlynna_agentic-rag-assistant). I'd set
> it up over your documents and connect it to the tools your team uses.
