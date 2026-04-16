from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Iterable

from src.preprocess import contains_any, normalize_text
from src.synth import generate_synthetic_examples

CANONICAL_INTENTS = [
    "refund",
    "cancellation",
    "order_tracking",
    "delivery_issue",
    "billing_issue",
    "account_access",
    "technical_issue",
    "complaint",
    "demo_request",
    "pricing_inquiry",
    "feature_request",
    "order_change",
    "praise",
    "general_query",
]

DEPARTMENTS = ["general", "billing", "logistics", "technical", "sales"]
SENTIMENTS = ["negative", "neutral", "positive"]
LEAD_INTENTS = ["low", "medium", "high"]
CHURN_RISK_VALUES = ["low", "high"]

INTENT_KEYWORDS = {
    "refund": ["refund", "chargeback", "reimburse", "money back", "returned"],
    "cancellation": ["cancel", "close account", "terminate", "unsubscribe", "stop service"],
    "order_tracking": ["where is", "track", "tracking", "status", "arrive", "arrival"],
    "delivery_issue": ["late", "delay", "delayed", "missing", "not received", "delivery problem"],
    "billing_issue": ["payment", "charged", "invoice", "bill", "deducted", "fee", "card declined"],
    "account_access": ["login", "sign in", "password", "reset link", "otp", "verification code"],
    "technical_issue": ["error", "broken", "not working", "crash", "bug", "failed"],
    "complaint": ["terrible", "bad service", "frustrated", "angry", "awful", "worst"],
    "demo_request": ["demo", "sales call", "contact sales", "walkthrough"],
    "pricing_inquiry": ["pricing", "price", "quote", "subscription cost", "enterprise plan"],
    "feature_request": ["feature", "integration", "api", "roadmap", "add support"],
    "order_change": ["change address", "modify order", "update order", "replace item"],
    "praise": ["thanks", "thank you", "great", "love", "awesome"],
}

DEPARTMENT_BY_INTENT = {
    "refund": "billing",
    "cancellation": "billing",
    "order_tracking": "logistics",
    "delivery_issue": "logistics",
    "billing_issue": "billing",
    "account_access": "technical",
    "technical_issue": "technical",
    "complaint": "general",
    "demo_request": "sales",
    "pricing_inquiry": "sales",
    "feature_request": "technical",
    "order_change": "logistics",
    "praise": "general",
    "general_query": "general",
}

HIGH_LEAD_INTENTS = {"demo_request", "pricing_inquiry"}
MEDIUM_LEAD_INTENTS = {"feature_request", "general_query", "praise"}
HIGH_CHURN_INTENTS = {"refund", "cancellation", "complaint"}
NEGATIVE_WORDS = {
    "angry",
    "annoyed",
    "awful",
    "bad",
    "broken",
    "cancel",
    "delayed",
    "error",
    "frustrated",
    "hate",
    "late",
    "refund",
    "terrible",
    "worst",
}
POSITIVE_WORDS = {"awesome", "great", "happy", "love", "perfect", "thanks"}


def _normalize_label(value: str, allowed: set[str], fallback: str) -> str:
    normalized = normalize_text(value).replace(" ", "_")
    return normalized if normalized in allowed else fallback


def normalize_schema(example: dict[str, str]) -> dict[str, str]:
    text = example.get("text", "").strip()
    if not text:
        raise ValueError("Example is missing text")

    intent = _normalize_label(
        example.get("intent") or infer_intent(text),
        allowed=set(CANONICAL_INTENTS),
        fallback="general_query",
    )
    sentiment = _normalize_label(
        example.get("sentiment") or infer_sentiment(text, intent=intent),
        allowed=set(SENTIMENTS),
        fallback="neutral",
    )
    department = _normalize_label(
        example.get("department") or infer_department(text, intent=intent),
        allowed=set(DEPARTMENTS),
        fallback="general",
    )
    lead_intent = _normalize_label(
        example.get("lead_intent") or infer_lead_intent(text, intent=intent),
        allowed=set(LEAD_INTENTS),
        fallback="low",
    )
    churn_risk = _normalize_label(
        example.get("churn_risk") or infer_churn_risk(text, sentiment=sentiment, intent=intent),
        allowed=set(CHURN_RISK_VALUES),
        fallback="low",
    )

    return {
        "text": text,
        "department": department,
        "sentiment": sentiment,
        "lead_intent": lead_intent,
        "churn_risk": churn_risk,
        "intent": intent,
    }


def infer_intent(text: str, raw_label: str | None = None, sentiment: str | None = None) -> str:
    probe = normalize_text(" ".join(part for part in [text, raw_label or ""] if part))
    for intent, phrases in INTENT_KEYWORDS.items():
        if any(phrase in probe for phrase in phrases):
            return intent

    if sentiment == "positive":
        return "praise"
    if sentiment == "negative":
        return "complaint"
    return "general_query"


def infer_department(text: str, intent: str | None = None) -> str:
    resolved_intent = intent or infer_intent(text)
    return DEPARTMENT_BY_INTENT.get(resolved_intent, "general")


def infer_sentiment(text: str, intent: str | None = None) -> str:
    normalized = normalize_text(text)
    if any(word in normalized.split() for word in POSITIVE_WORDS):
        return "positive"

    if any(word in normalized.split() for word in NEGATIVE_WORDS):
        return "negative"

    if intent in {"refund", "cancellation", "delivery_issue", "billing_issue", "technical_issue", "complaint"}:
        return "negative"
    return "neutral"


def infer_lead_intent(text: str, intent: str | None = None) -> str:
    resolved_intent = intent or infer_intent(text)
    if resolved_intent in HIGH_LEAD_INTENTS:
        return "high"
    if resolved_intent in MEDIUM_LEAD_INTENTS:
        return "medium"

    if contains_any(text, ["buy", "quote", "pricing", "enterprise", "trial", "demo"]):
        return "high"
    return "low"


def infer_churn_risk(text: str, sentiment: str | None = None, intent: str | None = None) -> str:
    resolved_intent = intent or infer_intent(text)
    resolved_sentiment = sentiment or infer_sentiment(text, intent=resolved_intent)
    normalized = normalize_text(text)

    if resolved_intent in HIGH_CHURN_INTENTS:
        return "high"

    if resolved_sentiment == "negative" and contains_any(
        normalized,
        ["switch", "leave", "cancel", "refund", "uninstall", "terrible", "worst"],
    ):
        return "high"

    return "low"


def _load_hf_datasets_module():
    script_dir = Path(__file__).resolve().parent
    filtered_sys_path: list[str] = []
    removed_path = False
    for entry in sys.path:
        try:
            resolved = Path(entry or ".").resolve()
        except Exception:
            filtered_sys_path.append(entry)
            continue
        if resolved == script_dir:
            removed_path = True
            continue
        filtered_sys_path.append(entry)

    existing = sys.modules.get("datasets")
    if existing is not None and Path(getattr(existing, "__file__", "") or "").resolve() == Path(__file__).resolve():
        del sys.modules["datasets"]

    original_sys_path = list(sys.path)
    if removed_path:
        sys.path[:] = filtered_sys_path
    try:
        return importlib.import_module("datasets")
    finally:
        if removed_path:
            sys.path[:] = original_sys_path


def _iter_split_records(split, text_key: str, label_key: str, label_names: Iterable[str]) -> Iterable[dict[str, str]]:
    names = list(label_names)
    for row in split:
        yield {
            "text": str(row[text_key]),
            "raw_label": names[int(row[label_key])],
        }


def _load_banking77(max_samples_per_source: int | None = None) -> list[dict[str, str]]:
    hf_datasets = _load_hf_datasets_module()
    dataset = hf_datasets.load_dataset("banking77")
    label_names = dataset["train"].features["label"].names

    examples: list[dict[str, str]] = []
    for split_name in ("train", "test"):
        split = dataset[split_name]
        if max_samples_per_source:
            split = split.select(range(min(max_samples_per_source, len(split))))
        for row in _iter_split_records(split, "text", "label", label_names):
            intent = infer_intent(row["text"], raw_label=row["raw_label"])
            examples.append(
                normalize_schema(
                    {
                        "text": row["text"],
                        "intent": intent,
                    }
                )
            )
    return examples


def _load_clinc(max_samples_per_source: int | None = None) -> list[dict[str, str]]:
    hf_datasets = _load_hf_datasets_module()
    dataset = hf_datasets.load_dataset("clinc_oos", "small")
    label_names = dataset["train"].features["intent"].names

    examples: list[dict[str, str]] = []
    for split_name in ("train", "validation", "test"):
        split = dataset[split_name]
        if max_samples_per_source:
            split = split.select(range(min(max_samples_per_source, len(split))))
        for row in split:
            raw_label = label_names[int(row["intent"])]
            intent = infer_intent(str(row["text"]), raw_label=raw_label)
            examples.append(
                normalize_schema(
                    {
                        "text": str(row["text"]),
                        "intent": intent,
                    }
                )
            )
    return examples


def _load_tweet_eval(max_samples_per_source: int | None = None) -> list[dict[str, str]]:
    hf_datasets = _load_hf_datasets_module()
    dataset = hf_datasets.load_dataset("tweet_eval", "sentiment")
    label_names = dataset["train"].features["label"].names

    examples: list[dict[str, str]] = []
    for split_name in ("train", "validation", "test"):
        split = dataset[split_name]
        if max_samples_per_source:
            split = split.select(range(min(max_samples_per_source, len(split))))
        for row in _iter_split_records(split, "text", "label", label_names):
            sentiment = row["raw_label"]
            intent = infer_intent(row["text"], sentiment=sentiment)
            examples.append(
                normalize_schema(
                    {
                        "text": row["text"],
                        "sentiment": sentiment,
                        "intent": intent,
                    }
                )
            )
    return examples


def load_local_examples(data_dir: Path) -> list[dict[str, str]]:
    examples: list[dict[str, str]] = []
    for path in sorted(data_dir.glob("*.jsonl")):
        if path.name == "corrections.jsonl":
            continue
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                payload = json.loads(line)
                examples.append(normalize_schema(payload))
    return examples


def load_local_corrections(data_dir: Path) -> list[dict[str, str]]:
    corrections_path = data_dir / "corrections.jsonl"
    if not corrections_path.exists():
        return []

    examples: list[dict[str, str]] = []
    with corrections_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            payload = json.loads(line)
            examples.append(normalize_schema(payload))
    return examples


def load_training_examples(
    data_dir: Path,
    synthetic_count: int,
    seed: int = 42,
    use_hf: bool = True,
    max_samples_per_source: int | None = None,
    correction_boost: int = 3,
) -> tuple[list[dict[str, str]], list[str]]:
    warnings: list[str] = []
    examples: list[dict[str, str]] = []

    if use_hf:
        loaders = [
            ("banking77", _load_banking77),
            ("tweet_eval/sentiment", _load_tweet_eval),
            ("clinc_oos/small", _load_clinc),
        ]
        for name, loader in loaders:
            try:
                examples.extend(loader(max_samples_per_source=max_samples_per_source))
            except Exception as exc:
                warnings.append(f"Unable to load {name}: {exc}")

    try:
        examples.extend(load_local_examples(data_dir))
    except Exception as exc:
        warnings.append(f"Unable to load local JSONL data: {exc}")

    examples.extend(generate_synthetic_examples(synthetic_count, seed=seed))

    corrections = load_local_corrections(data_dir)
    if corrections:
        boosted = corrections * max(correction_boost, 1)
        examples.extend(boosted)

    normalized_examples: list[dict[str, str]] = []
    for example in examples:
        try:
            normalized_examples.append(normalize_schema(example))
        except Exception as exc:
            warnings.append(f"Skipping malformed example: {exc}")

    return normalized_examples, warnings
