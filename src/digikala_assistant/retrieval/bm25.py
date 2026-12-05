"""A small BM25 index over tokenized documents (Okapi BM25, Lucene-style idf)."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._ids: list[int] = []
        self._lengths: list[int] = []
        self._avgdl = 1.0
        self._postings: dict[str, list[tuple[int, int]]] = {}
        self._idf: dict[str, float] = {}

    def __len__(self) -> int:
        return len(self._ids)

    def fit(self, doc_ids: Sequence[int], docs: Sequence[Sequence[str]]) -> BM25Index:
        if len(doc_ids) != len(docs):
            raise ValueError("doc_ids and docs must have the same length")
        if not docs:
            raise ValueError("cannot fit an index on an empty corpus")
        self._ids = list(doc_ids)
        self._lengths = [len(tokens) for tokens in docs]
        self._avgdl = (sum(self._lengths) / len(self._lengths)) or 1.0
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for position, tokens in enumerate(docs):
            for term, count in Counter(tokens).items():
                postings[term].append((position, count))
        total = len(docs)
        self._postings = dict(postings)
        self._idf = {
            term: math.log(1.0 + (total - len(entries) + 0.5) / (len(entries) + 0.5))
            for term, entries in self._postings.items()
        }
        return self

    def search(self, query_tokens: Sequence[str], top_k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(query_tokens):
            entries = self._postings.get(term)
            if entries is None:
                continue
            idf = self._idf[term]
            for position, count in entries:
                length_norm = 1.0 - self.b + self.b * self._lengths[position] / self._avgdl
                gain = idf * count * (self.k1 + 1.0)
                scores[position] += gain / (count + self.k1 * length_norm)
        ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [(self._ids[position], score) for position, score in ranked]
