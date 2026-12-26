# Company knowledge assistant with cited answers (agentic RAG)

A private assistant that answers staff and customer questions from your own
documents: policies, handbooks, product docs and FAQs. Every answer cites the
passage it came from, and questions the documents can't answer get a straight
"not found" instead of a guess.

**Try it without installing anything:** download the Windows demo from
[Releases](../../releases/latest) and double-click it. It runs offline on a
sample knowledge base and needs no account or API key.

![A cited answer with the source passage open](screenshots/3-source-sheet.png)

## What a business gets

- **Answers people can check.** Each sentence carries a numbered citation; one
  click opens the exact passage, document and section it came from.
- **No made-up answers.** A guardrail turns away off-topic questions, a grader
  checks the found passages are really relevant, and the assistant says
  "not found" when they aren't.
- **Better recall on vague questions.** If the first search misses, the agent
  rewrites the question in the documents' own vocabulary and searches again.
- **Upload and go.** Drop in PDF, Markdown or text files. They are split by
  section, indexed and searchable in seconds; remove them just as easily.
- **Collections** (HR, IT, support, product…): tag documents on upload, then
  limit a question to one collection, for example an HR bot that only sees the
  handbook.
- **Runs on your servers.** Four Docker containers. The language model is the
  Claude API by default, or a local Ollama model when nothing may leave the
  building.
- **An HTTP API** for plugging the assistant into a helpdesk, intranet, Slack or
  Telegram bot, or an n8n workflow.

## How it works

```
question
   │
   ▼
guardrail ──off-topic──▶ polite "I can only answer about …" + example questions
   │ in scope
   ▼
retrieve ◀───────────────┐   hybrid search in OpenSearch:
   │                     │   BM25 keywords + vector similarity (RRF fusion)
   ▼                     │
grade passages ──not relevant──▶ rewrite question (max 2 tries)
   │ relevant
   ▼
generate answer with [n] citations ──▶ answer + sources + agent steps
```

The agent is a [LangGraph](https://langchain-ai.github.io/langgraph/) state
graph (`src/services/agents/`). Each node is small and tested on its own:

| Step | What it does | Where |
|---|---|---|
| Guardrail | Scores 0–100 whether the question belongs to the knowledge base | `nodes/guardrail_node.py` |
| Retrieve | Calls the `retrieve_documents` tool (hybrid search, BM25 fallback) | `tools.py` |
| Grade | Asks the model whether the passages answer the question | `nodes/grade_documents_node.py` |
| Rewrite | Rephrases the question for a second search | `nodes/rewrite_query_node.py` |
| Generate | Writes the answer using only numbered passages, cites each claim | `nodes/generate_answer_node.py` |

Structured decisions (guardrail score, relevance grade, rewritten query) use
Claude's structured outputs, so the graph never has to parse free text.

## Screens

| | |
|---|---|
| ![Welcome screen with suggested questions](screenshots/1-welcome.png) | ![Answer with numbered citations](screenshots/2-cited-answer.png) |
| ![The steps the agent took](screenshots/4-agent-steps.png) | ![Off-topic question turned away](screenshots/5-out-of-scope.png) |

The same interface ships in the web app (`src/web/`, served by the API at
`http://localhost:8000`) and in the desktop demo.

## Run it

### 1. Desktop demo (Windows, no setup)

Download `svlynna-Knowledge-Assistant-Demo-1.0.0.exe` from
[Releases](../../releases/latest). It is unsigned, so Windows SmartScreen may
ask you to confirm ("More info" → "Run anyway").

- **Demo mode** (default) runs fully offline: BM25 search over the sample
  documents and extractive answers built from the best-matching sentences.
- **Live mode** lets Claude write the answers. Click the mode pill (top right),
  paste your own Anthropic API key and choose Live. The key is encrypted with
  the Windows keychain and only the question and found passages are sent.
- You can add your own `.md` or `.txt` files to try it on your documents.

To run the demo from source instead: `make desktop-demo` (needs Node.js 20+).

### 2. Full stack with Docker

```bash
cp .env.example .env          # then set ANTHROPIC_API_KEY (and COMPANY_NAME)
make lite-up                  # docker compose -f compose.lite.yml up -d --build
make seed                     # optional: load the sample knowledge base
```

Open `http://localhost:8000` for the assistant and `http://localhost:8000/docs`
for the API reference.

`compose.lite.yml` runs four containers: the API with the web UI, OpenSearch,
PostgreSQL and Redis. The upstream `compose.yml` with Airflow, Langfuse
tracing, Ollama and the Telegram bot is still there for the full course setup.

Settings in `.env`:

| Variable | Default | Purpose |
|---|---|---|
| `LLM_PROVIDER` | `anthropic` | `anthropic` (Claude API) or `ollama` (local model) |
| `ANTHROPIC_API_KEY` | – | Needed for `anthropic` |
| `ANTHROPIC_MODEL` | `claude-haiku-5-5` | Any Claude model ID |
| `COMPANY_NAME` | `Larkspur Outdoor Co.` | Shown in the UI and used in the prompts |
| `JINA_API_KEY` | – | Optional. Adds vector search; without it search is BM25 only |
| `MAX_UPLOAD_MB` | `20` | Upload size limit |

OpenSearch runs with its security plugin off and is only reachable inside the
compose network. Turn security on and put the API behind your SSO or a reverse
proxy before exposing it to the internet.

### 3. API

```bash
# add a document to the "hr" collection
curl -F file=@samples/knowledge-base/employee-handbook.md -F collection=hr \
     http://localhost:8000/api/v1/documents

# ask a question
curl -X POST http://localhost:8000/api/v1/ask-agentic \
     -H "Content-Type: application/json" \
     -d '{"query": "How many vacation days do new employees get?", "categories": ["hr"]}'
```

The answer comes back with `answer`, `citations` (ref, document, section,
snippet, score), `reasoning_steps`, `retrieval_attempts` and `rewritten_query`.
Other endpoints: `GET /api/v1/documents`, `DELETE /api/v1/documents/{doc_id}`,
`GET /api/v1/info`, `GET /api/v1/health`.

## Tests

```bash
uv sync
uv run pytest tests/unit tests/api
```

143 unit and API tests, including an end-to-end run of the real LangGraph
graph with a scripted model (citations, rewrite loop, off-topic path). They
need no network or Docker. The upstream integration tests in
`tests/integration` need the Docker stack running.

## What changed from the upstream course project

This project is built on Jam With AI's
[production-agentic-rag-course](https://github.com/jamwithai/production-agentic-rag-course),
a teaching codebase that answers questions about arXiv papers. svlynna turned
it into a company knowledge assistant:

- Claude API client with structured outputs, selectable with `LLM_PROVIDER`
  (`src/services/llm/`); Ollama still works.
- Document upload, listing and deletion for PDF, Markdown and text
  (`src/routers/documents.py`, `src/services/documents/`).
- Prompts rewritten for company documents, with numbered citations, an
  off-topic message and a "not found" message.
- Answers return structured citations and the rewritten query, and the
  `categories` and `top_k` request fields now actually narrow the search.
- A web UI served by the API, a lean `compose.lite.yml`, a sample knowledge
  base and an offline Windows desktop demo (`desktop-demo/`).

Upstream bugs fixed along the way:

- The Ollama client had no `get_langchain_model`, so the agent crashed on its
  first model call.
- `relevant_sources` was never filled, so answers came back without sources.
- The PDF parser awaited a synchronous function.
- The text chunker crashed on documents under 100 words.
- `/ask-agentic` ignored the requested model, `categories` and `top_k`, and
  dropped the rewritten query.
- The API tests patched the wrong import paths and hung trying to reach real
  services; several unit tests used fixtures that didn't exist.
- `uv.lock` was out of date with `pyproject.toml`.

The original course README is kept in
[docs/upstream-README.md](docs/upstream-README.md), and the course notebooks
are still in `notebooks/`.

## Credits and licence

MIT licence. Original work © 2025 Jam With AI; additions © 2026 svlynna. The
sample documents describe a fictional company.

Built by **svlynna**. Need an assistant like this over your own documents?
[Hire me on Upwork](https://www.upwork.com/freelancers/svlynna).
