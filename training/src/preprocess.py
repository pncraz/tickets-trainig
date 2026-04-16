from __future__ import annotations

import random
import re
from typing import Iterable

URL_RE = re.compile(r"https?://\S+|www\.\S+")
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
NUMBER_RE = re.compile(r"\b\d+\b")
NON_TOKEN_RE = re.compile(r"[^a-z0-9<> ]+")
SPACE_RE = re.compile(r"\s+")

HINGLISH_NORMALIZATION_MAP = {
    "pls": "please",
    "plz": "please",
    "asap": "urgent",
    "krdo": "please do",
    "kr do": "please do",
    "kar do": "please do",
    "jaldi": "urgent",
    "nahi": "not",
    "nahin": "not",
    "nhi": "not",
    "mila": "received",
    "milaa": "received",
    "paisa": "money",
    "paise": "money",
    "kharab": "broken",
    "bekar": "bad",
    "chahiye": "want",
    "dobara": "again",
    "abhi": "now",
    "kyu": "why",
    "kyun": "why",
}

NOISE_REPLACEMENTS = {
    "please": ["pls", "plz"],
    "because": ["becoz", "bcz"],
    "you": ["u"],
    "are": ["r"],
    "for": ["4"],
    "before": ["b4"],
    "money": ["paisa"],
    "broken": ["kharab"],
    "want": ["chahiye"],
    "not": ["nhi"],
    "urgent": ["jaldi"],
}

DEFAULT_PREPROCESS_CONFIG = {
    "lowercase": True,
    "replace_urls": "<url>",
    "replace_emails": "<email>",
    "replace_numbers": "<num>",
    "hinglish_map": HINGLISH_NORMALIZATION_MAP,
}


def normalize_text(text: str) -> str:
    text = (text or "").strip().lower()
    text = URL_RE.sub(" <url> ", text)
    text = EMAIL_RE.sub(" <email> ", text)
    text = NUMBER_RE.sub(" <num> ", text)

    for source, target in HINGLISH_NORMALIZATION_MAP.items():
        text = re.sub(rf"\b{re.escape(source)}\b", target, text)

    text = text.replace("&", " and ")
    text = NON_TOKEN_RE.sub(" ", text)
    text = SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    return normalized.split(" ")


def contains_any(text: str, phrases: Iterable[str]) -> bool:
    normalized = normalize_text(text)
    return any(phrase in normalized for phrase in phrases)


def inject_typos(text: str, rng: random.Random, probability: float = 0.2) -> str:
    tokens = text.split()
    if not tokens:
        return text

    mutated: list[str] = []
    for token in tokens:
        if rng.random() >= probability or len(token) < 4:
            mutated.append(token)
            continue

        mode = rng.choice(["drop", "swap", "shorthand"])
        if mode == "drop":
            index = rng.randrange(1, len(token) - 1)
            mutated.append(token[:index] + token[index + 1 :])
        elif mode == "swap" and len(token) > 4:
            index = rng.randrange(1, len(token) - 2)
            chars = list(token)
            chars[index], chars[index + 1] = chars[index + 1], chars[index]
            mutated.append("".join(chars))
        elif mode == "shorthand" and token in NOISE_REPLACEMENTS:
            mutated.append(rng.choice(NOISE_REPLACEMENTS[token]))
        else:
            mutated.append(token)

    return " ".join(mutated)


def add_style_noise(text: str, rng: random.Random) -> str:
    text = text.strip()
    if not text:
        return text

    prefixes = ["", "", "hello ", "hi team ", "urgent ", "pls ", "bhai "]
    suffixes = ["", "", " please", " asap", " thanks", " yaar", " kindly"]
    decorated = f"{rng.choice(prefixes)}{text}{rng.choice(suffixes)}".strip()

    if rng.random() < 0.15:
        decorated = decorated.upper()
    elif rng.random() < 0.25:
        decorated = decorated.capitalize()

    if rng.random() < 0.3:
        decorated = inject_typos(decorated, rng)

    return decorated
