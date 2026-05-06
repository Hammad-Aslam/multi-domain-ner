# Multi-Domain Clinical NER System

Named Entity Recognition for clinical text — built with BioBERT, FastAPI, and Next.js.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Next.js](https://img.shields.io/badge/Next.js-14-black)
![BioBERT](https://img.shields.io/badge/BioBERT-base--cased--v1.2-orange)

## What it does

Extracts 5 types of medical entities from clinical text:

| Entity | Example |
|---|---|
| Disease | `breast cancer`, `type 2 diabetes` |
| Drug | `metformin`, `aspirin`, `lisinopril` |
| Symptom | `chest pain`, `shortness of breath` |
| Treatment | `chemotherapy`, `coronary bypass surgery` |
| Body_Part | `left ventricle`, `liver`, `lungs` |

## Features

- **Abbreviation expansion** — `DM2` → `type 2 diabetes mellitus`, `HTN` → `hypertension`, 55 clinical patterns
- **Negation detection** — `no evidence of Parkinson disease` flags entity as negated with strikethrough
- **Confidence scores** — every entity has a probability score (0–100%) with visual bar
- **Entity filtering** — toggle entity types on/off in the UI
- **MLflow tracking** — full experiment history for data prep and model training

## Architecture

```
Clinical text
     ↓
Abbreviation expander (55 clinical patterns)
     ↓
BioBERT token classifier (fine-tuned on MultiNERD + synthetic data)
     ↓
Span merger + negation detector
     ↓
FastAPI REST API (/extract, /health)
     ↓
Next.js frontend (inline entity highlighting + confidence bars)
```

## Model Performance

| Metric | Score |
|---|---|
| Overall F1 | 75.18% |
| Precision | 75.87% |
| Recall | 74.50% |
| Drug F1 | ~100% |
| Disease F1 | ~73% |

- Trained on: MultiNERD (131k sentences) + synthetic clinical annotations
- Base model: `dmis-lab/biobert-base-cased-v1.2`
- Training GPU: Google Colab T4
- Epochs: 5 — best model saved by validation F1

## Tech Stack

| Layer | Technology |
|---|---|
| Model | BioBERT (HuggingFace Transformers) |
| Backend | FastAPI + uvicorn |
| Frontend | Next.js 14 + TypeScript |
| Experiment tracking | MLflow |
| Data pipeline | pandas, ftfy, regex |
| Training | PyTorch + HuggingFace Trainer |

## Project Structure

```
multi_domain_ner/
├── backend/
│   └── app/
│       └── main.py                        ← FastAPI + BioBERT inference
├── frontend/
│   └── ner-ui/
│       └── app/
│           ├── page.tsx                   ← Next.js UI with entity highlighting
│           └── page.module.css
├── notebooks/
│   └── phase1_data_preparation.ipynb      ← Data cleaning + MLflow tracking
├── data/
│   ├── raw/                               ← Raw datasets (not in git)
│   ├── processed/                         ← Cleaned data (not in git)
│   └── stats/                             ← Charts and quality reports
├── models/                                ← Model weights (not in git — too large)
│   └── clinical_ner_multi/
│       ├── model.safetensors
│       ├── config.json
│       ├── tokenizer.json
│       └── label_map.json
├── mlruns/                                ← MLflow runs (not in git)
├── scripts/
├── reports/
└── requirements.txt
```

## Setup

### 1 — Create conda environment

```bash
conda create -n ner_env python=3.10 -y
conda activate ner_env
pip install -r requirements.txt
```

### 2 — Download model weights

Train the model using Google Colab (see `notebooks/` folder) or download pre-trained weights and place them at:

```
models/clinical_ner_multi/
```

### 3 — Start MLflow server

```bash
cd G:\multi_domain_ner
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlruns/mlflow.db --default-artifact-root ./mlruns/artifacts
```

MLflow UI → http://127.0.0.1:5000

### 4 — Start FastAPI backend

```bash
cd backend/app
uvicorn main:app --reload --host 127.0.0.1 --port 8001
```

API docs → http://127.0.0.1:8001/docs

### 5 — Start Next.js frontend

```bash
cd frontend/ner-ui
npm install
npm run dev
```

UI → http://localhost:3000

## API Reference

### GET /health

```json
{
  "status": "ok",
  "model": "BioBERT multi-entity v3",
  "version": "3.0.0",
  "entities": ["Disease", "Drug", "Symptom", "Treatment", "Body_Part"],
  "features": ["abbreviation_expansion", "negation_detection", "confidence_scores"]
}
```

### POST /extract

Request:
```json
{
  "text": "Pt c/o SOB. Hx DM2, HTN. No fever. Started metformin 500mg BID.",
  "expand_abbrevs": true,
  "detect_negation": true
}
```

Response:
```json
{
  "text": "Pt c/o SOB. Hx DM2, HTN. No fever. Started metformin 500mg BID.",
  "expanded_text": "patient complains of shortness of breath. history type 2 diabetes mellitus, hypertension. No fever. Started metformin 500mg twice daily.",
  "entities": [
    {"text": "shortness of breath", "label": "Symptom",  "confidence": 91.2, "negated": false},
    {"text": "type 2 diabetes mellitus", "label": "Disease", "confidence": 99.1, "negated": false},
    {"text": "hypertension", "label": "Disease",  "confidence": 96.9, "negated": false},
    {"text": "fever",        "label": "Disease",  "confidence": 88.3, "negated": true},
    {"text": "metformin",    "label": "Drug",    "confidence": 100.0, "negated": false}
  ],
  "entity_count": 5,
  "negated_count": 1
}
```

## Data Pipeline (Phase 1)

The data cleaning notebook (`notebooks/phase1_data_preparation.ipynb`) covers:

- Unicode normalization and encoding fixes (ftfy)
- Clinical abbreviation expansion (55 patterns)
- EHR section header removal (MIMIC-III artifacts)
- Duplicate detection and removal
- Domain-aware sentence segmentation
- Before/after quality metrics logged to MLflow

## Model Training (Phase 2 — Google Colab)

Training uses `dmis-lab/biobert-base-cased-v1.2` fine-tuned on:

- MultiNERD English subset (131,280 sentences) — Disease entities
- Synthetic clinical annotations (600+ sentences) — Drug, Symptom, Treatment, Body_Part

Training config:
- Epochs: 5
- Batch size: 32
- Learning rate: 3e-5
- FP16: enabled (T4 GPU)
- Best model saved by validation F1

## Author

Hammad Aslam — Data Engineer + ML Engineer