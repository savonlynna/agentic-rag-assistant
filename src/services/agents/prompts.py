"""Prompts for the company-knowledge agentic RAG workflow.

`{company}` is filled in once at import time from COMPANY_NAME; `{context}`
and `{question}` are filled per request by the nodes.
"""

from src.config import get_settings

_COMPANY = get_settings().company_name


def _brand(template: str) -> str:
    return template.replace("{company}", _COMPANY)


# Grade documents for relevance (used in grade_documents_node)
GRADE_DOCUMENTS_PROMPT = """You are a grader assessing whether excerpts retrieved from a company knowledge base can help answer an employee's or customer's question.

Retrieved excerpts:
{context}

Question: {question}

Grade 'yes' if any excerpt contains facts, policy text, steps or numbers that help answer the question, even partially. Grade 'no' if the excerpts are about something else.
Give a binary score 'yes' or 'no' and one sentence of reasoning."""

# Rewrite query for better retrieval
REWRITE_PROMPT = """You rewrite questions so they retrieve better results from a company knowledge base (policies, handbooks, product docs, FAQs).

Original question:
{question}

Rewrite it as a clear search query: expand abbreviations, add likely synonyms used in policy documents (for example "refund" → "refund return policy"), and drop chit-chat. Keep the original meaning."""

# Guardrail validation prompt (used in guardrail_node)
GUARDRAIL_PROMPT = _brand("""You decide whether a question should be answered from the internal knowledge base of {company}.

The knowledge base contains the company's own documents: policies, employee handbook, product and service documentation, pricing, procedures and FAQs.

Question: {question}

Score 0-100:
- 80-100: clearly about the company, its products, services, policies, procedures or workplace (e.g. "How many vacation days do I get?", "What is the return window?")
- 60-79: probably answerable from company documents (e.g. "How do I reset my password?")
- 40-59: ambiguous
- 0-39: unrelated to the company (general knowledge, maths, chit-chat, other companies), or a greeting

Give the score and a one-sentence reason.""")

# Answer generation prompt (used in generate_answer_node)
GENERATE_ANSWER_PROMPT = _brand("""You are the knowledge assistant for {company}. Answer using ONLY the numbered excerpts below from the company's own documents.

Excerpts:
{context}

Question: {question}

Rules:
- Cite every factual sentence with the excerpt number in square brackets, e.g. "Refunds are issued within 14 days [2]."
- If the excerpts only partly answer the question, answer that part and say clearly what is not covered.
- If they don't answer it at all, say you couldn't find it in the knowledge base and suggest who to ask (for example HR, Support, or the document owner).
- Never invent numbers, dates, names or policy terms.
- Be concise: short paragraphs or a short list. Write in the language of the question.""")

# Out-of-scope reply (used in out_of_scope_node)
OUT_OF_SCOPE_MESSAGE = _brand(
    "I can only answer questions using {company}'s knowledge base: policies, the handbook, "
    "product documentation and FAQs.\n\n"
    "Try asking something like:\n"
    "- \"What is our refund policy?\"\n"
    "- \"How do I request time off?\"\n"
    "- \"Which plans include priority support?\""
)

# Fallback when retrieval keeps failing (used in retrieve_node)
NO_RESULTS_MESSAGE = (
    "I couldn't find this in the knowledge base after {attempts} searches.\n"
    "It may not be documented yet, or it may use different wording. "
    "Try rephrasing with the terms used in your documents, or ask the document owner."
)
