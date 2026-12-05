"""Consistent tokenization for BM25 keyword retrieval with technical term and multiword support."""

import re

# Preserve technical symbols inside tokens: +, #, ., -, /
_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[+#.\-/][a-z0-9+#]*)*|[a-z0-9]+")

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "to",
        "was",
        "were",
        "will",
        "with",
        "find",
        "looking",
        "seeking",
        "developer",
        "developers",
        "engineer",
        "engineers",
        "experience",
    }
)


def tokenize_for_bm25(text: str, include_bigrams: bool = True) -> list[str]:
    """Tokenize text consistently for BM25 indexing and querying.

    - Lowercases text.
    - Preserves technical tokens such as ``c++``, ``c#``, ``node.js``, ``ci/cd``.
    - Retains repeated keywords so BM25 term-frequency weighting works properly.
    - Optionally appends adjacent bigrams (e.g. ``machine_learning``, ``spring_boot``)
      to support multiword technical skills.
    """
    if not text:
        return []

    lowered = text.lower()
    raw_tokens = _TOKEN_RE.findall(lowered)

    unigrams: list[str] = []
    for tok in raw_tokens:
        cleaned = tok.strip(".-/")
        if not cleaned or cleaned in _STOPWORDS:
            continue
        unigrams.append(cleaned)

    if not include_bigrams or len(unigrams) < 2:
        return unigrams

    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]
    return unigrams + bigrams
