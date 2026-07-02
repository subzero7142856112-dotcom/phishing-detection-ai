# ModernBERT Multi-Expert Phishing Detection System

A modular, local-only phishing detection system built on three ModernBERT expert models and a Fusion Layer.

---

## Architecture Overview

```
Email Input
    │
    ▼
┌─────────────────────────────────────────────────────────────┐
│                     Text Builder                            │
│  [SUBJECT] {subject}  [SENDER] {sender}  [BODY] {body} ...  │
└─────────────────────────┬───────────────────────────────────┘
                          │
          ┌───────────────┼───────────────┐
          ▼               ▼               ▼
   ┌─────────────┐ ┌────────────┐ ┌──────────────┐
   │  Expert 1   │ │  Expert 2  │ │   Expert 3   │
   │  Binary     │ │  Cyber     │ │   Intent &   │
   │  Phishing   │ │  Context   │ │   Legit Ctx  │
   │  Risk       │ │  (Multi-   │ │  (Multi-     │
   │  (Binary)   │ │   label)   │ │   class)     │
   └──────┬──────┘ └─────┬──────┘ └──────┬───────┘
          │              │               │
          └──────────────┼───────────────┘
                         ▼
              ┌──────────────────┐
              │   Fusion Layer   │
              │  Mode A: Rules   │
              │  Mode B: ML      │
              └────────┬─────────┘
                       ▼
              { final_verdict,
                final_risk_score,
                confidence,
                evidence }
```

---

## Expert Models

| Expert | Task | Labels |
|--------|------|--------|
| Binary Phishing Risk | Binary classification | `phishing`, `legitimate` |
| Cybersecurity Context | Multi-label | 12 security signals |
| Intent & Legitimate Context | Multi-class | 22 classes (10 attack + 11 legit + 1 neutral) |

---

## Project Structure

```
modernbert_multi_expert_phishing/
├── configs/                    # YAML configuration files
│   ├── paths.yaml
│   ├── base_model.yaml
│   ├── expert_binary.yaml
│   ├── expert_cyber_context.yaml
│   ├── expert_intent_context.yaml
│   ├── fusion.yaml
│   └── dataset_schema_examples/
├── data/                       # raw / processed / splits / fusion / reports
├── artifacts/                  # checkpoints / expert_models / fusion / packages
├── samples/                    # test_email.txt, batch_emails.csv
├── src/
│   ├── common/                 # logging, seed, device, config, paths
│   ├── data/                   # loader, schema resolver, cleaner, builder, splitter
│   ├── models/                 # ModernBERT factory + 3 expert model classes
│   ├── training/               # train_binary, train_cyber_context, train_intent_context
│   ├── inference/              # expert_runner, ensemble_runner, explain, predict
│   ├── fusion/                 # build, train, calibrate, predict
│   └── packaging/              # export, verify, collect
├── scripts/                    # CLI entry points + .bat launchers
└── tests/                      # pytest unit tests
```

---

## Setup

### Requirements

- Python 3.9+
- PyTorch 2.x with CUDA (optional but recommended)
- 8 GB VRAM minimum for training (RTX 3070 / 4060 or better)

### Install

```bash
pip install -r requirements.txt
```

### Base Model

Place ModernBERT-base at the configured local path:
```
R:\modernbert_project\models\modernbert-base
```

Or configure a different path in `configs/base_model.yaml`.  
Fallback: `answerdotai/ModernBERT-base` (requires internet on first run only).

---

## Distributed Training Workflow

Three friends train the experts on separate machines.

### Friend A — Binary Phishing Risk Expert

```bash
# 1. Prepare dataset
python scripts/prepare_dataset.py --config configs/expert_binary.yaml

# 2. Train
python -m src.training.train_binary --config configs/expert_binary.yaml

# 2b. Resume if interrupted
python -m src.training.train_binary --config configs/expert_binary.yaml --resume auto

# 3. Export package
python -m src.packaging.export_expert \
    --expert binary \
    --model_dir artifacts/expert_models/binary_phishing_risk \
    --output artifacts/exported_packages/binary_phishing_risk.zip

# 4. Verify (optional but recommended)
python -m src.packaging.verify_expert_package \
    --package artifacts/exported_packages/binary_phishing_risk.zip
```

Or use the batch script:
```bat
scripts\train_binary.bat
scripts\export_binary.bat
```

### Friend B — Cybersecurity Context Expert

```bash
python scripts/prepare_dataset.py --config configs/expert_cyber_context.yaml
python -m src.training.train_cyber_context --config configs/expert_cyber_context.yaml
python -m src.packaging.export_expert \
    --expert cyber_context \
    --model_dir artifacts/expert_models/cyber_context \
    --output artifacts/exported_packages/cyber_context.zip
```

Or: `scripts\train_cyber_context.bat` + `scripts\export_cyber_context.bat`

### Friend C — Intent and Legitimate Context Expert

```bash
python scripts/prepare_dataset.py --config configs/expert_intent_context.yaml
python -m src.training.train_intent_context --config configs/expert_intent_context.yaml
python -m src.packaging.export_expert \
    --expert intent_context \
    --model_dir artifacts/expert_models/intent_context \
    --output artifacts/exported_packages/intent_context.zip
```

Or: `scripts\train_intent_context.bat` + `scripts\export_intent_context.bat`

---

## Collecting Packages (Project Owner)

```bash
python -m src.packaging.collect_remote_experts \
    --packages \
        artifacts/exported_packages/binary_phishing_risk.zip \
        artifacts/exported_packages/cyber_context.zip \
        artifacts/exported_packages/intent_context.zip \
    --output artifacts/expert_models_collected
```

This verifies, extracts, and organises all packages into:
```
artifacts/expert_models_collected/
├── binary_phishing_risk/
├── cyber_context/
└── intent_context/
```

---

## Inference

### Single Email (Rule-Based Fusion)

```bash
python scripts/predict_email.py \
    --email_file samples/test_email.txt \
    --experts_dir artifacts/expert_models_collected
```

### Single Email (Trained Fusion)

```bash
python scripts/predict_email.py \
    --email_file samples/test_email.txt \
    --experts_dir artifacts/expert_models_collected \
    --fusion_dir artifacts/fusion \
    --use_fusion \
    --output_file results/prediction.json
```

### Batch Inference (Python)

```python
from src.inference.batch_predict import run_batch_predict

df = run_batch_predict(
    input_file="data/test_emails.csv",
    experts_dir="artifacts/expert_models_collected",
    output_file="data/predictions.csv",
)
```

---

## Fusion Training

### Step 1: Build Fusion Dataset

Run all experts on your labelled validation set:

```bash
python -m src.fusion.build_fusion_dataset \
    --input data/validation/final_validation.csv \
    --experts_dir artifacts/expert_models_collected \
    --output data/fusion/fusion_train.csv
```

Or use the convenience script:

```bash
python scripts/run_all_experts.py \
    --input data/validation/final_validation.csv \
    --experts_dir artifacts/expert_models_collected \
    --output data/fusion/fusion_train.csv
```

### Step 2: Train Meta-Classifier

```bash
python scripts/train_fusion.py \
    --input data/fusion/fusion_train.csv \
    --output artifacts/fusion \
    --model auto
```

Supported models: `auto` (tries XGBoost → LR), `lr`, `xgb`, `rf`

### Step 3: Calibrate Thresholds (Optional)

```bash
python -m src.fusion.calibrate_threshold \
    --input data/fusion/fusion_val.csv \
    --fusion_dir artifacts/fusion \
    --target_metric f1_phishing \
    --min_recall_phishing 0.85
```

---

## Output Format

```json
{
  "final_verdict": "phishing",
  "final_risk_score": 0.87,
  "confidence": 0.91,
  "expert_outputs": {
    "binary": {
      "phishing_score": 0.92,
      "legitimate_score": 0.08,
      "binary_label": "phishing",
      "confidence": 0.92
    },
    "cyber_context": {
      "active_labels": ["urgency", "credential_theft", "call_to_action"],
      "probabilities": {"urgency": 0.81, "credential_theft": 0.93},
      "cyber_context_score": 0.74,
      "active_label_count": 3
    },
    "intent_context": {
      "intent_context_label": "credential_theft",
      "intent_confidence": 0.88,
      "attack_risk_weight": 0.95,
      "legit_context_weight": 0.05
    }
  },
  "evidence": [
    "The Binary Phishing Risk Expert assigned a high phishing score (0.92).",
    "The message contains credential-theft indicators (login/password requests).",
    "The message applies urgency pressure to provoke hasty action.",
    "The message intent is classified as credential theft.",
    "The overall assessment is PHISHING. (final_risk_score=0.870)"
  ]
}
```

### Verdict Thresholds

| Score Range | Verdict |
|-------------|---------|
| 0.00 – 0.39 | legitimate |
| 0.40 – 0.69 | suspicious |
| 0.70 – 1.00 | phishing |

Thresholds are configurable in `configs/fusion.yaml` and updated by the calibration script.

---

## Dataset Flexibility

Column names are resolved automatically from a large candidate map.  
You never need to hard-code column names.

Example — all of these are accepted as `body`:
```
body, email_body, text, email_text, message, content, raw_text,
clean_text, full_text, email, description, Body, TEXT, "Email Text"
```

To override a specific column manually:

```yaml
# in your expert config YAML:
schema:
  column_overrides:
    body: "my_custom_column_name"
    label: "phishing_flag"
```

---

## Configuration

Each expert is configured via its YAML:

```yaml
# configs/expert_binary.yaml (excerpt)
expert_type: binary
data:
  raw_path: data/raw/binary_dataset.csv
  processed_dir: data/processed/binary
  splits_dir: data/splits/binary
training:
  max_length: 512
  train_batch_size: 2
  learning_rate: 2e-5
  num_epochs: 3
  fp16: true
  gradient_accumulation_steps: 8
```

---

## Running Tests

```bash
pytest tests/ -v
```

Individual test modules:
```bash
pytest tests/test_schema_resolver.py -v
pytest tests/test_text_builder.py -v
pytest tests/test_label_mapping.py -v
pytest tests/test_inference_shapes.py -v
pytest tests/test_package_validation.py -v
```

---

## Design Decisions

- **No merged weights**: Each expert is trained separately.  The fusion layer combines outputs only.
- **No external APIs**: All inference is local.  No OpenAI, Groq, Ollama, or cloud dependencies.
- **Schema resolver**: Never hard-codes column names.  Uses a scored candidate map with override support.
- **Rejected rows**: Every rejected row is saved with a reason — nothing is silently dropped.
- **Partial ensemble**: System works with 1, 2, or all 3 experts.  Missing experts degrade gracefully.
- **Optional fusion fields**: `url_score`, `sender_score`, `rule_score`, `blacklist_hit` default to 0.
- **FP16/BF16 safety**: Checked per GPU architecture (FP16=Volta+, BF16=Ampere+).
- **Windows-friendly**: All paths use `pathlib.Path`, `.bat` scripts provided.

---

## Phase 2 (Future)

The following components are reserved for Phase 2:
- URL Intelligence Engine
- Sender Reputation Engine
- Blacklist / Reputation Lookup
- Rule-Based Security Engine

The fusion layer already accepts `url_score`, `sender_score`, `rule_score`, and `blacklist_hit`  
as optional fields defaulting to 0.  Plugging in Phase 2 engines requires only adding their  
outputs to the `optional_fields` dict passed to `EnsembleRunner.predict()`.
