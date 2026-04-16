# Hybrid Tiny Model Training Pipeline

This project trains a small multi-task model for support ticket routing and enrichment.

Targets:

- `department`
- `sentiment`
- `lead_intent`
- `churn_risk`
- `intent`

The model combines:

- bag-of-words counts
- keyword flags
- a trainable token embedding averaged per example
- shared MLP layers with per-task heads

The exported artifact is JSON so the same pipeline can be reimplemented for pure Go inference.

## Project Layout

```text
training/
  data/
  artifacts/
  src/
    __init__.py
    datasets.py
    preprocess.py
    features.py
    model.py
    train.py
    export.py
    synth.py
  requirements.txt
  README.md
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Training

Run the full pipeline:

```bash
cd training
python src/train.py
```

Useful options:

```bash
python src/train.py \
  --epochs 8 \
  --batch-size 64 \
  --bow-vocab-size 1200 \
  --embedding-vocab-size 2000 \
  --embedding-dim 24 \
  --synthetic-samples 5000
```

Train without Hugging Face downloads:

```bash
python src/train.py --synthetic-only
```

See the full CLI help:

```bash
python src/train.py --help
```

### Train Flags

- `--data-dir`
  Directory containing local `*.jsonl` training files and `corrections.jsonl`. Default: `training/data`
- `--artifact-dir`
  Directory where `model.json`, `vocab.json`, `metrics.json`, and `training_summary.json` are written. Default: `training/artifacts`
- `--epochs`
  Maximum number of training epochs. Default: `8`
- `--batch-size`
  Batch size for both training and validation loaders. Default: `64`
- `--learning-rate`
  AdamW learning rate. Default: `0.002`
- `--weight-decay`
  AdamW weight decay. Default: `0.0001`
- `--hidden-size`
  Width of the first shared hidden layer in the MLP. The second shared layer uses half this size. Default: `64`
- `--embedding-dim`
  Size of the trainable averaged token embedding appended to dense features. Default: `24`
- `--bow-vocab-size`
  Maximum number of bag-of-words tokens retained for dense count features. Default: `1200`
- `--embedding-vocab-size`
  Maximum size of the token vocabulary used by the embedding table, including `<pad>` and `<unk>`. Default: `2000`
- `--keyword-limit`
  Maximum number of keyword indicator features. Default: `32`
- `--max-tokens`
  Maximum number of normalized tokens per example used by the embedding branch. Extra tokens are truncated. Default: `24`
- `--synthetic-samples`
  Number of synthetic support-ticket examples generated and mixed into training. Default: `4000`
- `--max-samples-per-source`
  Optional cap per Hugging Face dataset split. Useful for quick experiments and smaller local runs. Default: no cap
- `--synthetic-only`
  Skip Hugging Face datasets and train only on synthetic data plus any local JSONL files
- `--disable-hf`
  Disable Hugging Face loading while still allowing local data and synthetic data
- `--patience`
  Early-stopping patience in epochs. Training stops when the validation score has not improved for this many epochs. Default: `3`
- `--validation-size`
  Fraction of the full dataset reserved for validation. Default: `0.2`
- `--correction-boost`
  Multiplier applied to examples in `training/data/corrections.jsonl`. Default: `3`
- `--seed`
  Random seed for dataset generation, splitting, and PyTorch initialization. Default: `42`

### Flag Usage Examples

Quick smoke run:

```bash
python src/train.py \
  --synthetic-only \
  --synthetic-samples 1000 \
  --epochs 3 \
  --batch-size 32
```

Train with smaller Hugging Face subsets:

```bash
python src/train.py \
  --max-samples-per-source 500 \
  --synthetic-samples 2000 \
  --epochs 5
```

Train with a larger vocab and embedding:

```bash
python src/train.py \
  --bow-vocab-size 2000 \
  --embedding-vocab-size 3000 \
  --embedding-dim 32 \
  --keyword-limit 48
```

Write artifacts to a custom location:

```bash
python src/train.py \
  --data-dir /absolute/path/to/data \
  --artifact-dir /absolute/path/to/artifacts
```

## Data Sources

The pipeline tries to load these Hugging Face datasets:

- `banking77`
- `tweet_eval/sentiment`
- `clinc_oos/small`

Each source is normalized into this schema:

```json
{
  "text": "...",
  "department": "...",
  "sentiment": "...",
  "lead_intent": "...",
  "churn_risk": "...",
  "intent": "..."
}
```

When a dataset does not expose every label, heuristics are used to infer the missing fields.

Any `*.jsonl` file placed in `training/data/` is also loaded as local training data. The only special filename is `corrections.jsonl`, which is treated as boosted feedback data.

## Synthetic Data

Synthetic generation is enabled by default and is important for:

- support-domain phrasing
- department coverage
- churn and lead labels
- Hinglish and typo robustness

The generator creates templated messages and injects:

- spelling noise
- shorthand
- Hinglish variants
- polite and angry tone variations

## User Corrections

If you have real feedback data, add it as JSON Lines to:

```text
training/data/corrections.jsonl
```

Each line should follow the unified schema. Corrections are automatically mixed into training and can be oversampled with `--correction-boost`.

Example:

```json
{"text":"refund nahi mila yet","department":"billing","sentiment":"negative","lead_intent":"low","churn_risk":"high","intent":"refund"}
```

This gives you a lightweight online-learning loop:

1. collect corrected labels from production
2. append them to `corrections.jsonl`
3. retrain and export a new JSON artifact

## Output Artifacts

Training writes to `training/artifacts/`:

- `model.json`
- `vocab.json`
- `metrics.json`
- `training_summary.json`

`model.json` includes:

- preprocessing metadata
- vocabularies
- keywords
- embedding table
- quantized linear layer weights
- head metadata
- label values

`training_summary.json` includes:

- `total_examples`
- `train_examples`
- `valid_examples`
- `epochs_ran`
- `best_metrics`
- `config`
- `warnings`

## Dataset Size

After training, open `training/artifacts/training_summary.json`.

- `total_examples` is the full dataset size used before the train/validation split
- `train_examples` is the number of examples actually used for gradient updates
- `valid_examples` is the held-out validation set size

If you want a quick check from the terminal:

```bash
python - <<'PY'
import json
from pathlib import Path

summary = json.loads(Path("artifacts/training_summary.json").read_text())
print("total_examples:", summary["total_examples"])
print("train_examples:", summary["train_examples"])
print("valid_examples:", summary["valid_examples"])
PY
```

## Multilingual Support

The current pipeline does not do full multilingual modeling, but it does include:

- Hinglish normalization
- Hinglish synthetic examples
- Hinglish keywords such as `refund chahiye`, `paisa`, `kharab`

To expand coverage further, add more real Hindi or Hinglish corrections in `training/data/corrections.jsonl`.

## Notes For Go Inference

Mirror these steps in Go:

1. normalize text
2. tokenize
3. build BOW counts
4. compute keyword flags
5. average token embeddings
6. run the exported linear layers
7. apply task-specific argmax or sigmoid

Quantized linear weights are stored as per-output-row int8 values with a scale for each row.
