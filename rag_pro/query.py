from __future__ import annotations

import logging

from .llm import LLM
from .text import tokenize

log = logging.getLogger(__name__)


def expand_query(question: str, llm: LLM | None = None, max_variants: int = 3) -> list[str]:
    """Multi-query expansion. Always keeps the original first.

    Offline: adds a keyword-only variant. With an LLM: adds paraphrases to bridge vocabulary mismatch.
    """
    variants = [question.strip()]
    keywords = " ".join(dict.fromkeys(tokenize(question)))
    if keywords and keywords != variants[0].lower():
        variants.append(keywords)
    if llm is not None:
        prompt = (
            f"Rewrite the search query below in {max_variants} different ways using different vocabulary. "
            f"One per line, no numbering, no commentary.\n\nQuery: {question}"
        )
        try:
            lines = [
                ln.strip("-• ").strip()
                for ln in llm.complete("You rewrite search queries.", prompt).splitlines()
            ]
            variants += [ln for ln in lines if ln][:max_variants]
        except Exception:  # any provider error: expansion is optional, so search with what we have
            log.warning("query expansion failed, using the original question", exc_info=True)
    return list(dict.fromkeys(variants))
