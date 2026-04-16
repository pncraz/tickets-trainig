from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
SCRIPT_DIR = str(Path(__file__).resolve().parent)
sys.path = [entry for entry in sys.path if entry != SCRIPT_DIR]

from src.datasets import load_training_examples
from src.export import export_metrics_json, export_model_json, export_summary_json, export_vocab_json
from src.features import FeatureEncoder, fit_feature_encoder
from src.model import HybridTinyModel

TASK_NAMES = ["department", "sentiment", "lead_intent", "churn_risk", "intent"]


class EncodedTicketDataset(Dataset):
    def __init__(
        self,
        examples: list[dict[str, str]],
        encoder: FeatureEncoder,
        label_to_index: dict[str, dict[str, int]],
    ) -> None:
        self.examples = examples
        self.encoder = encoder
        self.label_to_index = label_to_index

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        example = self.examples[index]
        encoded = self.encoder.encode_text(example["text"])
        item = {
            "dense": torch.tensor(encoded["dense"], dtype=torch.float32),
            "token_ids": torch.tensor(encoded["token_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.float32),
            "department": torch.tensor(self.label_to_index["department"][example["department"]], dtype=torch.long),
            "sentiment": torch.tensor(self.label_to_index["sentiment"][example["sentiment"]], dtype=torch.long),
            "lead_intent": torch.tensor(self.label_to_index["lead_intent"][example["lead_intent"]], dtype=torch.long),
            "churn_risk": torch.tensor(1.0 if example["churn_risk"] == "high" else 0.0, dtype=torch.float32),
            "intent": torch.tensor(self.label_to_index["intent"][example["intent"]], dtype=torch.long),
        }
        return item


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the hybrid tiny support ticket model.")
    parser.add_argument("--data-dir", type=Path, default=PROJECT_ROOT / "data")
    parser.add_argument("--artifact-dir", type=Path, default=PROJECT_ROOT / "artifacts")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--hidden-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=24)
    parser.add_argument("--bow-vocab-size", type=int, default=1200)
    parser.add_argument("--embedding-vocab-size", type=int, default=2000)
    parser.add_argument("--keyword-limit", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--synthetic-samples", type=int, default=4000)
    parser.add_argument("--max-samples-per-source", type=int, default=None)
    parser.add_argument("--synthetic-only", action="store_true")
    parser.add_argument("--disable-hf", action="store_true")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--validation-size", type=float, default=0.2)
    parser.add_argument("--correction-boost", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_label_maps(examples: list[dict[str, str]]) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    label_values = {
        "department": sorted({example["department"] for example in examples}),
        "sentiment": sorted({example["sentiment"] for example in examples}),
        "lead_intent": sorted({example["lead_intent"] for example in examples}),
        "churn_risk": ["low", "high"],
        "intent": sorted({example["intent"] for example in examples}),
    }
    label_to_index = {
        task: {label: index for index, label in enumerate(values)}
        for task, values in label_values.items()
        if task != "churn_risk"
    }
    return label_values, label_to_index


def split_examples(
    examples: list[dict[str, str]],
    validation_size: float,
    seed: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if len(examples) < 2:
        raise RuntimeError("Need at least 2 examples to create a train/validation split.")

    stratify_labels = [example["intent"] for example in examples]
    label_counts = Counter(stratify_labels)
    can_stratify = all(count >= 2 for count in label_counts.values()) and len(label_counts) > 1

    if len(examples) < 10:
        midpoint = min(len(examples) - 1, max(1, int(len(examples) * (1 - validation_size))))
        return examples[:midpoint], examples[midpoint:]

    train_examples, valid_examples = train_test_split(
        examples,
        test_size=validation_size,
        random_state=seed,
        stratify=stratify_labels if can_stratify else None,
    )
    return train_examples, valid_examples


def compute_class_weights(
    examples: list[dict[str, str]],
    label_to_index: dict[str, dict[str, int]],
) -> dict[str, torch.Tensor]:
    weights: dict[str, torch.Tensor] = {}
    for task in ("department", "sentiment", "lead_intent", "intent"):
        counts = Counter(label_to_index[task][example[task]] for example in examples)
        num_classes = len(label_to_index[task])
        total = sum(counts.values())
        values = []
        for class_index in range(num_classes):
            count = counts.get(class_index, 1)
            values.append(total / (num_classes * count))
        weights[task] = torch.tensor(values, dtype=torch.float32)
    return weights


def compute_churn_pos_weight(examples: list[dict[str, str]]) -> torch.Tensor:
    positives = sum(1 for example in examples if example["churn_risk"] == "high")
    negatives = max(len(examples) - positives, 1)
    positives = max(positives, 1)
    return torch.tensor([negatives / positives], dtype=torch.float32)


def evaluate(
    model: HybridTinyModel,
    data_loader: DataLoader,
    device: torch.device,
    loss_functions: dict[str, torch.nn.Module],
) -> tuple[float, dict[str, float]]:
    model.eval()
    total_loss = 0.0
    batch_count = 0

    gathered = {
        "department_true": [],
        "department_pred": [],
        "sentiment_true": [],
        "sentiment_pred": [],
        "lead_true": [],
        "lead_pred": [],
        "intent_true": [],
        "intent_pred": [],
        "churn_true": [],
        "churn_pred": [],
    }

    with torch.no_grad():
        for batch in data_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            outputs = model(batch["dense"], batch["token_ids"], batch["attention_mask"])

            loss = (
                loss_functions["department"](outputs["department"], batch["department"])
                + loss_functions["sentiment"](outputs["sentiment"], batch["sentiment"])
                + loss_functions["lead_intent"](outputs["lead_intent"], batch["lead_intent"])
                + loss_functions["churn_risk"](outputs["churn_risk"], batch["churn_risk"])
                + loss_functions["intent"](outputs["intent"], batch["intent"])
            )
            total_loss += float(loss.item())
            batch_count += 1

            gathered["department_true"].extend(batch["department"].cpu().tolist())
            gathered["department_pred"].extend(outputs["department"].argmax(dim=1).cpu().tolist())
            gathered["sentiment_true"].extend(batch["sentiment"].cpu().tolist())
            gathered["sentiment_pred"].extend(outputs["sentiment"].argmax(dim=1).cpu().tolist())
            gathered["lead_true"].extend(batch["lead_intent"].cpu().tolist())
            gathered["lead_pred"].extend(outputs["lead_intent"].argmax(dim=1).cpu().tolist())
            gathered["intent_true"].extend(batch["intent"].cpu().tolist())
            gathered["intent_pred"].extend(outputs["intent"].argmax(dim=1).cpu().tolist())
            churn_probs = torch.sigmoid(outputs["churn_risk"])
            gathered["churn_true"].extend(batch["churn_risk"].cpu().tolist())
            gathered["churn_pred"].extend((churn_probs >= 0.5).float().cpu().tolist())

    metrics = {
        "department_accuracy": accuracy_score(gathered["department_true"], gathered["department_pred"]),
        "sentiment_f1": f1_score(
            gathered["sentiment_true"],
            gathered["sentiment_pred"],
            average="macro",
            zero_division=0,
        ),
        "lead_intent_accuracy": accuracy_score(gathered["lead_true"], gathered["lead_pred"]),
        "intent_accuracy": accuracy_score(gathered["intent_true"], gathered["intent_pred"]),
        "churn_recall": recall_score(
            gathered["churn_true"],
            gathered["churn_pred"],
            zero_division=0,
        ),
        "churn_accuracy": accuracy_score(gathered["churn_true"], gathered["churn_pred"]),
    }
    average_loss = total_loss / max(batch_count, 1)
    return average_loss, metrics


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    args.data_dir.mkdir(parents=True, exist_ok=True)

    use_hf = not args.synthetic_only and not args.disable_hf
    examples, warnings = load_training_examples(
        data_dir=args.data_dir,
        synthetic_count=args.synthetic_samples,
        seed=args.seed,
        use_hf=use_hf,
        max_samples_per_source=args.max_samples_per_source,
        correction_boost=args.correction_boost,
    )

    if not examples:
        raise RuntimeError("No training examples were loaded. Add synthetic samples or provide corrections.")

    train_examples, valid_examples = split_examples(examples, args.validation_size, args.seed)
    label_values, label_to_index = build_label_maps(examples)

    encoder = fit_feature_encoder(
        texts=[example["text"] for example in train_examples],
        bow_vocab_size=args.bow_vocab_size,
        embedding_vocab_size=args.embedding_vocab_size,
        keyword_limit=args.keyword_limit,
        max_tokens=args.max_tokens,
    )

    train_dataset = EncodedTicketDataset(train_examples, encoder, label_to_index)
    valid_dataset = EncodedTicketDataset(valid_examples, encoder, label_to_index)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HybridTinyModel(
        dense_size=encoder.dense_size,
        embedding_vocab_size=len(encoder.embedding_vocab),
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        label_sizes={
            "department": len(label_values["department"]),
            "sentiment": len(label_values["sentiment"]),
            "lead_intent": len(label_values["lead_intent"]),
            "intent": len(label_values["intent"]),
        },
    ).to(device)

    class_weights = compute_class_weights(train_examples, label_to_index)
    loss_functions = {
        "department": torch.nn.CrossEntropyLoss(weight=class_weights["department"].to(device)),
        "sentiment": torch.nn.CrossEntropyLoss(weight=class_weights["sentiment"].to(device)),
        "lead_intent": torch.nn.CrossEntropyLoss(weight=class_weights["lead_intent"].to(device)),
        "churn_risk": torch.nn.BCEWithLogitsLoss(pos_weight=compute_churn_pos_weight(train_examples).to(device)),
        "intent": torch.nn.CrossEntropyLoss(weight=class_weights["intent"].to(device)),
    }

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_state = copy.deepcopy(model.state_dict())
    best_score = float("-inf")
    best_metrics: dict[str, float] = {}
    history: list[dict[str, object]] = []
    patience_left = args.patience

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        progress = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", leave=False)
        for batch in progress:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad()

            outputs = model(batch["dense"], batch["token_ids"], batch["attention_mask"])
            loss = (
                loss_functions["department"](outputs["department"], batch["department"])
                + loss_functions["sentiment"](outputs["sentiment"], batch["sentiment"])
                + loss_functions["lead_intent"](outputs["lead_intent"], batch["lead_intent"])
                + loss_functions["churn_risk"](outputs["churn_risk"], batch["churn_risk"])
                + loss_functions["intent"](outputs["intent"], batch["intent"])
            )

            loss.backward()
            optimizer.step()

            running_loss += float(loss.item())
            progress.set_postfix({"loss": f"{loss.item():.4f}"})

        train_loss = running_loss / max(len(train_loader), 1)
        valid_loss, valid_metrics = evaluate(model, valid_loader, device, loss_functions)
        score = (
            valid_metrics["intent_accuracy"]
            + valid_metrics["department_accuracy"]
            + valid_metrics["sentiment_f1"]
            + valid_metrics["churn_recall"]
        )

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "valid_loss": valid_loss,
                "valid_metrics": valid_metrics,
            }
        )

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": round(train_loss, 4),
                    "valid_loss": round(valid_loss, 4),
                    **{key: round(value, 4) for key, value in valid_metrics.items()},
                }
            )
        )

        if score > best_score:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = valid_metrics
            patience_left = args.patience
        else:
            patience_left -= 1
            if patience_left <= 0:
                break

    model.load_state_dict(best_state)

    summary = {
        "total_examples": len(examples),
        "train_examples": len(train_examples),
        "valid_examples": len(valid_examples),
        "device": str(device),
        "epochs_ran": len(history),
        "warnings": warnings,
        "best_metrics": best_metrics,
        "config": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "embedding_dim": args.embedding_dim,
            "bow_vocab_size": args.bow_vocab_size,
            "embedding_vocab_size": args.embedding_vocab_size,
            "keyword_limit": args.keyword_limit,
            "max_tokens": args.max_tokens,
            "synthetic_samples": args.synthetic_samples,
            "use_hf": use_hf,
        },
        "history": history,
    }

    export_model_json(
        model=model.cpu(),
        feature_encoder=encoder,
        label_values=label_values,
        metrics=best_metrics,
        output_path=args.artifact_dir / "model.json",
        metadata={
            "model_type": "hybrid_tiny_multitask",
            "dense_size": encoder.dense_size,
            "embedding_dim": args.embedding_dim,
            "hidden_size": args.hidden_size,
        },
    )
    export_vocab_json(
        feature_encoder=encoder,
        label_values=label_values,
        output_path=args.artifact_dir / "vocab.json",
    )
    export_metrics_json(
        metrics={
            "best_metrics": best_metrics,
            "history": history,
        },
        output_path=args.artifact_dir / "metrics.json",
    )
    export_summary_json(summary=summary, output_path=args.artifact_dir / "training_summary.json")

    print(f"Saved artifacts to {args.artifact_dir}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


if __name__ == "__main__":
    main()
