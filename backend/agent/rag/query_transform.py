"""Query transformation techniques for improved RAG retrieval.

Implements:
- **Query rewriting**: Reformulate ambiguous queries for better retrieval
- **HyDE** (Hypothetical Document Embeddings): Generate a hypothetical
  answer, embed it, and use that embedding for retrieval
- **Query decomposition**: Break complex queries into sub-queries
- **Medical term expansion**: Expand abbreviations and add synonyms
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from loguru import logger


@dataclass(frozen=True)
class QueryTransformConfig:
    enable_rewrite: bool = True
    enable_hyde: bool = True
    enable_expansion: bool = True
    hyde_model: str = "gpt-4o-mini"
    rewrite_model: str = "gpt-4o-mini"
    max_sub_queries: int = 3


# ── Medical term expansion ────────────────────────────────────────────

MEDICAL_SYNONYMS: dict[str, list[str]] = {
    "rash": ["skin eruption", "dermatitis", "exanthem"],
    "mole": ["nevus", "melanocytic lesion", "pigmented lesion"],
    "eczema": ["atopic dermatitis", "dermatitis"],
    "psoriasis": ["plaque psoriasis", "psoriatic lesion"],
    "hives": ["urticaria", "wheals", "allergic skin reaction"],
    "acne": ["acne vulgaris", "comedones", "pimples"],
    "ringworm": ["tinea", "dermatophytosis", "fungal infection"],
    "shingles": ["herpes zoster", "varicella zoster reactivation"],
    "cold sore": ["herpes labialis", "oral herpes", "HSV-1"],
    "wart": ["verruca", "HPV lesion"],
    "boil": ["furuncle", "skin abscess"],
    "bruise": ["contusion", "ecchymosis"],
    "blister": ["vesicle", "bulla"],
    "itching": ["pruritus"],
    "swelling": ["edema", "inflammation"],
    "redness": ["erythema"],
    "scaling": ["desquamation", "flaking"],
    "skin cancer": ["melanoma", "basal cell carcinoma", "squamous cell carcinoma"],
    "burning": ["burning sensation", "stinging"],
    "bleeding": ["hemorrhage", "blood loss"],
}

ABBREVIATION_EXPANSIONS: dict[str, str] = {
    "SCC": "squamous cell carcinoma",
    "BCC": "basal cell carcinoma",
    "AD": "atopic dermatitis",
    "HSV": "herpes simplex virus",
    "HPV": "human papillomavirus",
    "UV": "ultraviolet",
    "OTC": "over the counter",
    "Rx": "prescription",
    "ABX": "antibiotics",
    "SJS": "Stevens-Johnson syndrome",
    "TEN": "toxic epidermal necrolysis",
}


def expand_medical_terms(query: str) -> str:
    """Expand medical abbreviations and add synonym context."""
    expanded = query

    # Expand abbreviations
    for abbr, full in ABBREVIATION_EXPANSIONS.items():
        pattern = rf"\b{re.escape(abbr)}\b"
        if re.search(pattern, expanded, re.IGNORECASE):
            expanded = re.sub(pattern, f"{abbr} ({full})", expanded, flags=re.IGNORECASE)

    # Add synonyms for known terms (append, don't replace)
    additions = []
    query_lower = query.lower()
    for term, synonyms in MEDICAL_SYNONYMS.items():
        if term in query_lower:
            additions.extend(synonyms[:2])

    if additions:
        expanded = expanded + " " + " ".join(additions)

    return expanded.strip()


# ── Query rewriting ───────────────────────────────────────────────────


REWRITE_PROMPT = """\
You are a medical search query optimizer. Rewrite the patient's query \
to improve retrieval of relevant dermatology guidelines.

Original query: {query}

Rules:
- Keep medical terms precise
- Add relevant clinical context
- Make the query specific to dermatology
- Keep it under 50 words
- Return ONLY the rewritten query, nothing else.
"""


def rewrite_query(query: str, model: str = "gpt-4o-mini") -> str:
    """Rewrite a query using an LLM for better retrieval."""
    try:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": REWRITE_PROMPT.format(query=query)}],
            temperature=0.3,
            max_tokens=100,
        )
        rewritten = resp.choices[0].message.content.strip()
        logger.debug("Query rewrite: '{}' → '{}'", query[:50], rewritten[:50])
        return rewritten
    except Exception as exc:
        logger.warning("Query rewrite failed: {}. Using original.", exc)
        return query


# ── HyDE (Hypothetical Document Embeddings) ──────────────────────────


HYDE_PROMPT = """\
You are a dermatology reference guide. Given a patient's question, write a \
short paragraph (3-5 sentences) that would appear in a medical guideline \
answering this question. Include triage recommendations and clinical details.

Patient question: {query}

Write the hypothetical guideline paragraph:
"""


def generate_hypothetical_document(query: str, model: str = "gpt-4o-mini") -> str:
    """Generate a hypothetical document for HyDE retrieval.

    HyDE works by:
    1. Generating what the ideal retrieved document would look like
    2. Embedding that hypothetical document
    3. Using its embedding to search (closer to real documents in
       embedding space than the query alone)
    """
    try:
        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": HYDE_PROMPT.format(query=query)}],
            temperature=0.7,
            max_tokens=200,
        )
        hyde_doc = resp.choices[0].message.content.strip()
        logger.debug("HyDE document generated ({} chars)", len(hyde_doc))
        return hyde_doc
    except Exception as exc:
        logger.warning("HyDE generation failed: {}. Using original query.", exc)
        return query


# ── Query decomposition ──────────────────────────────────────────────


DECOMPOSE_PROMPT = """\
Break this dermatology question into {max_sub} simpler sub-questions \
that would each retrieve relevant medical information.

Question: {query}

Return JSON only: {{"sub_queries": ["<q1>", "<q2>", ...]}}
"""


def decompose_query(query: str, max_sub: int = 3, model: str = "gpt-4o-mini") -> list[str]:
    """Decompose a complex query into simpler sub-queries."""
    try:
        import json

        from openai import OpenAI
        client = OpenAI()
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": DECOMPOSE_PROMPT.format(
                query=query, max_sub=max_sub,
            )}],
            temperature=0.3,
            max_tokens=200,
            response_format={"type": "json_object"},
        )
        data = json.loads(resp.choices[0].message.content)
        subs = data.get("sub_queries", [query])
        return subs[:max_sub]
    except Exception as exc:
        logger.warning("Query decomposition failed: {}. Using original.", exc)
        return [query]


# ── Combined transform pipeline ──────────────────────────────────────


@dataclass
class TransformedQuery:
    original: str
    rewritten: str | None = None
    expanded: str | None = None
    hyde_document: str | None = None
    sub_queries: list[str] | None = None

    @property
    def best_query(self) -> str:
        """Return the best available query transformation."""
        return self.rewritten or self.expanded or self.original

    @property
    def all_queries(self) -> list[str]:
        """Return all query variants for multi-query retrieval."""
        queries = [self.original]
        if self.rewritten and self.rewritten != self.original:
            queries.append(self.rewritten)
        if self.sub_queries:
            queries.extend(self.sub_queries)
        return queries


def transform_query(
    query: str,
    config: QueryTransformConfig = QueryTransformConfig(),
) -> TransformedQuery:
    """Apply all enabled query transformations."""
    result = TransformedQuery(original=query)

    if config.enable_expansion:
        result.expanded = expand_medical_terms(query)

    if config.enable_rewrite:
        base = result.expanded or query
        result.rewritten = rewrite_query(base, model=config.rewrite_model)

    if config.enable_hyde:
        result.hyde_document = generate_hypothetical_document(query, model=config.hyde_model)

    return result
