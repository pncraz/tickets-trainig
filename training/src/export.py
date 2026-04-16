from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from src.features import FeatureEncoder
from src.preprocess import DEFAULT_PREPROCESS_CONFIG


def _quantize_linear(module: nn.Linear) -> dict[str, object]:
    weight = module.weight.detach().cpu().numpy().astype(np.float32)
    bias = module.bias.detach().cpu().numpy().astype(np.float32) if module.bias is not None else None

    max_abs = np.max(np.abs(weight), axis=1)
    scales = np.where(max_abs < 1e-8, 1.0, max_abs / 127.0).astype(np.float32)
    quantized = np.clip(np.round(weight / scales[:, None]), -127, 127).astype(np.int8)

    return {
        "type": "linear_int8_per_row",
        "in_features": int(weight.shape[1]),
        "out_features": int(weight.shape[0]),
        "weight": quantized.tolist(),
        "scale": scales.tolist(),
        "bias": [] if bias is None else bias.tolist(),
    }


def _serialise_embedding(embedding: nn.Embedding) -> dict[str, object]:
    weights = embedding.weight.detach().cpu().numpy().astype(np.float32)
    return {
        "padding_idx": int(embedding.padding_idx or 0),
        "weights": weights.tolist(),
    }


def export_model_json(
    model: nn.Module,
    feature_encoder: FeatureEncoder,
    label_values: dict[str, list[str]],
    metrics: dict[str, object],
    output_path: Path,
    metadata: dict[str, object],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "version": 1,
        "metadata": metadata,
        "preprocess": DEFAULT_PREPROCESS_CONFIG,
        "vocab": feature_encoder.to_vocab_payload(),
        "labels": label_values,
        "embedding": _serialise_embedding(model.embedding),
        "layers": {
            "base_0": _quantize_linear(model.base[0]),
            "base_1": {"type": "relu"},
            "base_2": _quantize_linear(model.base[2]),
            "base_3": {"type": "relu"},
        },
        "heads": {
            "department": _quantize_linear(model.department),
            "sentiment": _quantize_linear(model.sentiment),
            "lead_intent": _quantize_linear(model.lead_intent),
            "churn_risk": _quantize_linear(model.churn_risk),
            "intent": _quantize_linear(model.intent),
        },
        "metrics": metrics,
    }

    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def export_vocab_json(
    feature_encoder: FeatureEncoder,
    label_values: dict[str, list[str]],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "preprocess": DEFAULT_PREPROCESS_CONFIG,
        "vocab": feature_encoder.to_vocab_payload(),
        "labels": label_values,
    }
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def export_metrics_json(metrics: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def export_summary_json(summary: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
