from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from src.preprocess import normalize_text, tokenize

STOPWORDS = {
    "<email>",
    "<num>",
    "<url>",
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "for",
    "from",
    "get",
    "hello",
    "hi",
    "i",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "please",
    "team",
    "thanks",
    "the",
    "to",
    "we",
    "will",
    "with",
    "you",
    "your",
}

DEFAULT_KEYWORDS = [
    "refund",
    "money",
    "cancel",
    "delivery",
    "late",
    "delay",
    "track",
    "invoice",
    "payment",
    "charged",
    "login",
    "password",
    "broken",
    "not working",
    "error",
    "demo",
    "pricing",
    "quote",
    "enterprise",
    "feature",
    "api",
    "kharab",
    "paisa",
    "refund chahiye",
    "jaldi",
]


@dataclass
class FeatureEncoder:
    bow_vocab: dict[str, int]
    embedding_vocab: dict[str, int]
    keywords: list[str]
    max_tokens: int

    @property
    def dense_size(self) -> int:
        return len(self.bow_vocab) + len(self.keywords)

    def encode_text(self, text: str) -> dict[str, np.ndarray]:
        normalized = normalize_text(text)
        tokens = tokenize(text)

        bow = np.zeros(len(self.bow_vocab), dtype=np.float32)
        for token in tokens:
            index = self.bow_vocab.get(token)
            if index is not None:
                bow[index] += 1.0

        if bow.size:
            bow = np.log1p(bow)

        keyword_features = np.array(
            [1.0 if keyword in normalized else 0.0 for keyword in self.keywords],
            dtype=np.float32,
        )

        dense = np.concatenate([bow, keyword_features], axis=0).astype(np.float32)

        token_ids = np.zeros(self.max_tokens, dtype=np.int64)
        attention_mask = np.zeros(self.max_tokens, dtype=np.float32)
        for offset, token in enumerate(tokens[: self.max_tokens]):
            token_ids[offset] = self.embedding_vocab.get(token, self.embedding_vocab["<unk>"])
            attention_mask[offset] = 1.0

        return {
            "dense": dense,
            "token_ids": token_ids,
            "attention_mask": attention_mask,
        }

    def to_vocab_payload(self) -> dict[str, object]:
        return {
            "bow_vocab": self.bow_vocab,
            "embedding_vocab": self.embedding_vocab,
            "keywords": self.keywords,
            "max_tokens": self.max_tokens,
        }


def _most_common_tokens(texts: list[str], size: int, min_freq: int = 2) -> list[str]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(token for token in tokenize(text) if token not in STOPWORDS)

    items = [token for token, freq in counter.most_common() if freq >= min_freq]
    return items[:size]


def _build_keyword_list(texts: list[str], keyword_limit: int) -> list[str]:
    discovered = _most_common_tokens(texts, size=max(keyword_limit * 3, keyword_limit), min_freq=2)
    keywords = list(DEFAULT_KEYWORDS)
    for token in discovered:
        if token in STOPWORDS or len(token) < 4:
            continue
        if token not in keywords:
            keywords.append(token)
        if len(keywords) >= keyword_limit:
            break
    return keywords[:keyword_limit]


def fit_feature_encoder(
    texts: list[str],
    bow_vocab_size: int,
    embedding_vocab_size: int,
    keyword_limit: int,
    max_tokens: int,
) -> FeatureEncoder:
    bow_tokens = _most_common_tokens(texts, size=bow_vocab_size, min_freq=2)
    embedding_tokens = _most_common_tokens(texts, size=max(embedding_vocab_size - 2, 0), min_freq=1)

    bow_vocab = {token: index for index, token in enumerate(bow_tokens)}
    embedding_vocab = {"<pad>": 0, "<unk>": 1}
    embedding_vocab.update({token: index + 2 for index, token in enumerate(embedding_tokens)})

    keywords = _build_keyword_list(texts, keyword_limit)
    return FeatureEncoder(
        bow_vocab=bow_vocab,
        embedding_vocab=embedding_vocab,
        keywords=keywords,
        max_tokens=max_tokens,
    )
