<h1 align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="HARUSPEX — Explainable security analysis">
</h1>

<p align="center">
  <strong>Explainable malware analysis, digital forensics and phishing detection</strong>
</p>

<p align="center">
  HARUSPEX analyzes Windows executables and suspicious URLs. It connects SHAP and LIME explanations to forensic evidence from files and classifies URLs without opening the destination.
</p>

<p align="center">
  <a href="HARUSPEX_Documentation.pdf"><strong>Project report (PDF)</strong></a> ·
  <a href="HARUSPEX_Presentation.pptx"><strong>PowerPoint with speaker notes</strong></a> ·
  <a href="HARUSPEX_Presentation.pdf"><strong>View slides (PDF)</strong></a>
</p>

<p align="center">

  <!-- Core -->
  ![GitHub License](https://img.shields.io/github/license/H0NEYP0T-466/haruspex?style=for-the-badge&color=brightgreen)
  ![GitHub Stars](https://img.shields.io/github/stars/H0NEYP0T-466/haruspex?style=for-the-badge&color=yellow)
  ![GitHub Forks](https://img.shields.io/github/forks/H0NEYP0T-466/haruspex?style=for-the-badge&color=blue)
  ![GitHub Issues](https://img.shields.io/github/issues/H0NEYP0T-466/haruspex?style=for-the-badge&color=red)
  ![GitHub Pull Requests](https://img.shields.io/github/issues-pr/H0NEYP0T-466/haruspex?style=for-the-badge&color=orange)
  ![Contributions Welcome](https://img.shields.io/badge/Contributions-Welcome-brightgreen?style=for-the-badge)

  <!-- Activity -->
  ![Last Commit](https://img.shields.io/github/last-commit/H0NEYP0T-466/haruspex?style=for-the-badge&color=purple)
  ![Commit Activity](https://img.shields.io/github/commit-activity/m/H0NEYP0T-466/haruspex?style=for-the-badge&color=teal)
  ![Repo Size](https://img.shields.io/github/repo-size/H0NEYP0T-466/haruspex?style=for-the-badge&color=blueviolet)
  ![Code Size](https://img.shields.io/github/languages/code-size/H0NEYP0T-466/haruspex?style=for-the-badge&color=indigo)

  <!-- Languages -->
  ![Top Language](https://img.shields.io/github/languages/top/H0NEYP0T-466/haruspex?style=for-the-badge&color=critical)
  ![Languages Count](https://img.shields.io/github/languages/count/H0NEYP0T-466/haruspex?style=for-the-badge&color=success)

  <!-- Community -->
  ![Discussions](https://img.shields.io/github/discussions/H0NEYP0T-466/haruspex?style=for-the-badge&color=blue)
  ![Documentation](https://img.shields.io/badge/Docs-Available-green?style=for-the-badge&logo=readthedocs&logoColor=white)
  ![Open Source Love](https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge)

</p>

---

## Table of Contents

- [Architecture](#architecture)
- [Features](#features)
- [Phishing website detection](#phishing-website-detection)
- [Demo / Links](#demo--links)
- [Installation](#installation)
- [Usage](#usage)
- [Evaluation Protocols](#evaluation-protocols)
- [API Endpoints](#api-endpoints)
- [Results - All 8 Models](#results---all-8-models)
  - [Summary Table](#summary-table)
  - [BODMAS-Trained Models](#bodmas-trained-models)
  - [EMBER 2018-Trained Models](#ember-2018-trained-models)
  - [Zero-Day Family-Held-Out Results](#zero-day-family-held-out-results)
- [Plots & Visualizations](#plots--visualizations)
- [Folder Structure](#folder-structure)
- [Tech Stack](#tech-stack)
- [Dependencies & Packages](#dependencies--packages)
- [Testing](#testing)
- [Contributing](#contributing)
- [License](#license)
- [Security](#security)
- [Code of Conduct](#code-of-conduct)

---

## Architecture

<p align="center">
  <img src="visuals/arc.jpeg" width="85%" alt="HARUSPEX Full System Architecture — Input → Vectorize → Models → XAI + Forensics → Correlator → Unified Investigation Report → Dashboard" />
</p>

<p align="center"><em>HARUSPEX System Architecture — Full Investigation Pipeline</em></p>

---

## Features

- **Phishing detection** classifies URLs as benign, defacement, malware or phishing. The interface shows how masking each URL component changes the phishing score.
- **Multi-Model Ensemble**: XGBoost, LightGBM, Group-MLP, and TabNet classifiers
- **Explainable AI**: TreeSHAP global/local explanations + LIME local interpretable explanations
- **Forensic Correlation**: Core innovation - correlates AI feature attributions with PE static analysis (LIEF), YARA rules, and IOC extraction into unified severity-scored reports
- **4 Evaluation Protocols**: Random, Family-Held-Out (zero-day), Temporal, and Cross-Dataset generalization
- **Zero-Day Detection**: Holds out entire malware families to simulate truly unseen threats
- **REST API**: FastAPI backend with prediction, explanation, and dataset browsing endpoints
- **React Dashboard**: Modern TypeScript frontend with interactive visualizations
- **PE File Upload**: Accepts raw PE binaries for on-demand analysis
- **YARA Rule Engine**: 5 rule categories - anti-debug, crypto indicators, dropper indicators, packed binary, suspicious imports
- **EMBER-Compatible**: Uses 2381 EMBER feature vectors for standard PE representation

---

## Phishing website detection

**Model setup** — The dataset and trained weights are excluded from Git. For a fresh clone, [run the standalone Kaggle notebook and install the exported ZIP](#reproducing-the-kaggle-run) before scanning. The URL endpoint returns HTTP 503 when the weights are unavailable.

Open **Phishing detection** in the sidebar or visit `/phishing`. The dedicated URL classifier runs independently of the BODMAS and EMBER file models. It reads the URL text without resolving the hostname, following redirects or downloading a page. Remove sensitive tokens before submitting. The API returns the hostname, predicted class, four class scores, component masking effects and rule-based observations.

![HARUSPEX URL analysis showing the result for example.org/login](presentation/demo.png)

```bash
curl -X POST http://localhost:8014/api/phishing \
  -H 'Content-Type: application/json' \
  -d '{"url":"https://example.org/account"}'
```

### Data and evaluation

The [Kaggle Malicious URLs dataset](https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset) contains 651,191 labeled URLs from 2021. The original counts are 428,103 benign, 96,457 defacement, 94,111 phishing and 32,520 malware. Only one label describes phishing. The other malicious classes describe different threats.

The notebook strips HTTP(S) schemes and normalizes hostnames because URL formatting differs substantially by class. It drops malformed rows, duplicates and conflicting labels. It groups URLs by approximate base domain before splitting into training, validation and test sets. The grouping uses the last two labels, or three for short second-level labels under two-letter suffixes. This heuristic can misgroup domains with unusual public suffixes.

The [data audit](outputs/reports/phishing/v2/audit.json) found no missing or blank fields. Cleaning removed 4,602 rejected URLs, 11,244 duplicates after normalization and 8,078 rows with conflicting labels. The remaining 627,267 samples include 438,086 training, 93,711 validation and 95,470 test URLs. See the [class distributions, lengths, entropy and punctuation](outputs/plots/phishing/v2/eda.png) and [feature correlations](outputs/plots/phishing/v2/correlation.png).

### Weighted sampling and cross-validation

The [V2 training notebook](phishing/v2/haruspex-v2.ipynb) compared three sampling strategies using the same CNN and three stratified group folds within the training partition. Each fold computed weights from its own training labels. Validation and test samples kept their natural frequencies.

| CNN training strategy | Mean macro F1 | Phishing precision | Phishing recall | Benign URLs flagged |
|---|---:|---:|---:|---:|
| Unweighted | 81.59% | 68.90% | 57.33% | 3.91% |
| Inverse square root | 80.82% | 58.81% | 67.98% | 8.71% |
| Inverse frequency | 77.70% | 47.18% | 77.34% | 17.36% |

Full balancing caused the most false alarms. Partial balancing preserved more precision. The unweighted control had the highest mean macro F1. The final gains combine sampling, ensembling and score adjustment. See [fold results](outputs/reports/phishing/v2/cv.json) and [experiment design and URLBERT research](phishing/v2/README.md).

### Model selection

| Candidate | Validation accuracy | Macro F1 | Phishing recall |
|---|---:|---:|---:|
| XGBoost | 88.46% | 83.91% | 56.44% |
| CatBoost | 88.22% | 83.36% | 55.62% |
| Weighted CNN | 87.99% | 83.79% | 68.49% |
| Byte transformer | 86.18% | 81.95% | 69.96% |
| CNN–transformer | 85.55% | 80.83% | 74.48% |
| Adjusted ensemble | 89.38% | 85.20% | 66.12% |

V2 averages the three neural models' class scores, multiplies the phishing score by 0.65 and renormalizes. This validation-selected factor reduces false alarms from oversampling. Each model reads up to 192 UTF-8 bytes, retaining the first 128 and last 64 for long inputs. The UI shows the change in phishing score when each URL component is masked. Masking can produce unrealistic inputs, so these changes indicate model sensitivity.

The [random split diagnostic](outputs/reports/phishing/v2/random.json) reached 93.55% accuracy with a weighted CNN. It shared 15,093 domain groups between partitions. The grouped evaluation below better reflects predictions on unseen domains.

### Results on the same 95,470 test URLs

| Metric | V1 CNN | V2 ensemble |
|---|---:|---:|
| Accuracy | 89.11% | 90.00% |
| Macro F1 | 83.80% | 85.17% |
| Macro ROC AUC | 0.9595 | 0.9670 |
| Phishing precision | 73.34% | 75.39% |
| Phishing recall | 63.91% | 71.28% |
| Phishing F1 | 68.30% | 73.28% |
| Benign URLs flagged as any threat | 3.39% | 3.20% |

V2 correctly identified 1,032 more phishing URLs than V1. About 29% of phishing URLs still received another label. Defacement recall decreased from 80.34% to 77.40%. These comparisons reuse V1's benchmark. A new time period is needed to assess newer threats.

![V2 confusion matrix](outputs/plots/phishing/v2/confusion.png)
![V2 precision-recall curves](outputs/plots/phishing/v2/pr.png)

See [full metrics](outputs/reports/phishing/v2/metrics.json), [ROC curves](outputs/plots/phishing/v2/roc.png) and [learning curves](outputs/plots/phishing/v2/learning.png).

### Reproducing the Kaggle run

1. Open the [standalone V2 notebook](phishing/v2/haruspex-v2.ipynb) on Kaggle, attach `sid321axn/malicious-urls-dataset`, enable a GPU and run all cells. Alternatively, set your account in [kernel metadata](phishing/v2/kernel-metadata.json) and run `kaggle kernels push -p phishing/v2` from the repository root.
2. Download `haruspex-v2.zip` from the completed notebook output. It includes three neural checkpoints, metrics, sampling histories and plots.
3. Run `python backend/scripts/install_url_model.py outputs/haruspex-v2.zip` after saving the ZIP under `outputs/`, then restart FastAPI. The installer writes to the `phishing/v2/` subdirectories of models, reports and plots under the configured output directory. The active manifest is `outputs/models/phishing/metrics.json` by default. Model binaries and dataset archives are excluded from Git.
4. To restore the [V1 baseline](phishing/haruspex.ipynb), install `outputs/haruspex-url.zip` with the same script and restart FastAPI.

### Interpretation

Scores are uncalibrated. A benign prediction cannot establish safety. This historical dataset may contain source-specific patterns and cannot measure performance on current campaigns. URL text alone cannot reveal page content, compromised legitimate pages or redirect destinations. The observations are independent checks and do not attribute the model's decision to particular features.

---

## Demo / Links

| Resource | Link |
|----------|------|
| Project documentation | [22-page report](HARUSPEX_Documentation.pdf) including phishing detection on pages 19–22 |
| Presentation | [Editable PowerPoint with speaker notes](HARUSPEX_Presentation.pptx) · [PDF slides](HARUSPEX_Presentation.pdf) |
| URL experiments | [Notebook](phishing/v2/haruspex-v2.ipynb) · [Methodology](phishing/v2/README.md) · [Test metrics](outputs/reports/phishing/v2/metrics.json) |
| Repository | [github.com/H0NEYP0T-466/haruspex](https://github.com/H0NEYP0T-466/haruspex) |
| Issues | [Report a Bug](https://github.com/H0NEYP0T-466/haruspex/issues) |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Security Policy | [SECURITY.md](SECURITY.md) |

---

## Installation

### Prerequisites

- **Python** 3.10+
- **Node.js** 18+ (for frontend)
- **BODMAS Dataset** (134K samples, 2381 EMBER-compatible features)
- Optional: **EMBER 2018** dataset for cross-dataset evaluation

### Backend Setup

```bash
cd backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Copy and configure environment variables
cp .env.example .env

# Train models (requires BODMAS dataset in backend/dataset/BODMAS/)
python scripts/train.py

# (Optional) Vectorize EMBER 2018 for cross-dataset evaluation
python scripts/prepare_ember.py
python scripts/evaluate.py

# (Optional) Run zero-day family-held-out evaluation
cd haruspex/zero_day
python familyout.py

# Start API server
python -m haruspex.api.main
```

### Deep Learning Setup (Optional)

```bash
cd deepLearning
pip install -r requirements.txt

# Phase 1: Train on BODMAS
python phase1/trainMLP.py
python phase1/traintabnet.py

# Phase 2: Train on EMBER 2018
python phase2/trainMLP.py
python phase2/traintabnet.py
```

### Frontend Setup

```bash
# From project root
npm install
npm run dev
```

The frontend runs on `http://localhost:5173` and proxies API requests to `http://localhost:8014`.

---

## Usage

### CLI - Training

```bash
cd backend
source .venv/bin/activate
python scripts/train.py          # Train XGBoost + LightGBM on BODMAS
python scripts/evaluate.py       # Evaluate on all 4 protocols
```

### CLI - Zero-Day Evaluation

```bash
cd backend/haruspex/zero_day
python familyout.py              # Family-held-out zero-day evaluation
```

### API - Prediction

```bash
# Upload PE file for full investigation pipeline
curl -X POST http://localhost:8014/api/predict \
  -F "file=@sample.exe"

# Predict from feature vector
curl -X POST http://localhost:8014/api/predict/vector \
  -H "Content-Type: application/json" \
  -d '{"features": [0.1, 0.2, ...]}'

# Run all loaded models on same sample
curl -X POST http://localhost:8014/api/predict/all \
  -F "file=@sample.exe"

# Explain a BODMAS sample by index
curl -X POST http://localhost:8014/api/explain \
  -H "Content-Type: application/json" \
  -d '{"sample_index": 42}'

# Health check
curl http://localhost:8014/api/health
```

### Frontend

```bash
npm run dev    # Development server at http://localhost:5173
npm run build  # Production build
```

<p align="center">
  <img src="visuals/web_ui.png" width="85%" alt="HARUSPEX React Dashboard — Upload PE file, select model, view malware probability, SHAP/LIME explanations, and unified investigation report" />
</p>

<p align="center"><em>HARUSPEX React Dashboard — Upload & Analysis Interface</em></p>

---

## Evaluation Protocols

| Protocol | Description | Split Strategy |
|----------|-------------|----------------|
| **Random** | Standard 80/20 stratified split | Sanity-check baseline |
| **Family-Held-Out** | Hold out entire malware families (gepys, benjamin, musecador, autoit) | Zero-day (family-based) |
| **Temporal** | Train before cutoff (2020-06-01), test after | Zero-day (time-based) |
| **Cross-Dataset** | Train BODMAS → test EMBER (200K samples) | Cross-domain generalization |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/phishing` | Classify a URL without visiting the destination |
| `POST` | `/api/predict` | Full investigation pipeline (PE file or feature vector) |
| `POST` | `/api/predict/vector` | Predict from JSON feature vector |
| `POST` | `/api/predict/all` | Run all loaded models on the same uploaded PE/vector sample |
| `POST` | `/api/explain` | Explain a BODMAS sample by index |
| `GET` | `/api/models` | List available models |
| `GET` | `/api/health` | API health check |
| `GET` | `/api/dataset/info` | Dataset statistics |
| `GET` | `/api/dataset/samples` | Browse samples with filtering |

---

## Results - All 8 Models

HARUSPEX trains and evaluates **8 models** across **two training datasets** and **four evaluation protocols**.

### Summary Table

#### BODMAS-Trained Models (4)

| Model | Random Acc | Family-Held-Out Acc | Temporal Acc | Cross-Dataset (EMBER) Acc |
|-------|------------|---------------------|--------------|---------------------------|
| **XGBoost** | 99.70% | 99.98% | 99.95% | 84.17% |
| **LightGBM** | 99.72% | 99.98% | 99.96% | 84.00% |
| **Group-MLP** | 99.55% | 100.00% | 99.95% | 81.35% |
| **TabNet** | 99.46% | 99.91% | 99.81% | 80.72% |

#### EMBER 2018-Trained Models (4)

| Model | EMBER Test Acc | Cross-Dataset (BODMAS) Acc | EMBER AUC | BODMAS AUC |
|-------|----------------|---------------------------|-----------|------------|
| **XGBoost** | 96.10% | 96.11% | 99.27% | 99.60% |
| **LightGBM** | 95.95% | 96.17% | 99.19% | 99.62% |
| **Group-MLP** | 93.71% | 97.53% | 97.53% | 99.40% |
| **TabNet** | 94.84% | 66.08% | 98.49% | 81.60% |

<p align="center">
  <img src="visuals/allmodels.png" width="90%" alt="All 8 Models Performance Comparison — BODMAS and EMBER trained models across all evaluation protocols" />
</p>

<p align="center"><em>All 8 Models — Cross-Protocol Performance Comparison</em></p>

---

### BODMAS-Trained Models

#### 1. XGBoost (BODMAS)

| Protocol | Accuracy | Precision | Recall | F1 | AUC-ROC |
|----------|----------|-----------|--------|-----|---------|
| Random | 99.70% | 99.79% | 99.51% | 99.65% | 99.98% |
| Family-Held-Out | 99.98% | 100.00% | 99.98% | 99.99% | N/A |
| Temporal | 99.95% | 99.98% | 99.91% | 99.95% | 100.00% |
| Cross-Dataset (EMBER) | 84.17% | 94.13% | 72.88% | 82.15% | 92.56% |

#### 2. LightGBM (BODMAS)

| Protocol | Accuracy | Precision | Recall | F1 | AUC-ROC |
|----------|----------|-----------|--------|-----|---------|
| Random | 99.72% | 99.83% | 99.50% | 99.67% | 99.99% |
| Family-Held-Out | 99.98% | 100.00% | 99.98% | 99.99% | N/A |
| Temporal | 99.96% | 99.98% | 99.94% | 99.96% | 100.00% |
| Cross-Dataset (EMBER) | 84.00% | 94.64% | 72.08% | 81.83% | 92.57% |

#### 3. Group-MLP (BODMAS)

<p align="center">
  <img src="visuals/mlp-arc.jpeg" width="85%" alt="Group-MLP Architecture — Group Projection → Group Attention → Group Gating → Residual MLP → Multi-task Heads (Binary + Family + Category)" />
</p>

<p align="center"><em>Group-MLP Architecture — Group-wise Residual Multi-Layer Perceptron</em></p>

| Protocol | Accuracy | Precision | Recall | F1 | AUC |
|----------|----------|-----------|--------|-----|-----|
| Random | 99.55% | 99.51% | 99.43% | 99.47% | 99.93% |
| Family-Held-Out | 100.00% | 100.00% | 100.00% | 100.00% | N/A |
| Temporal | 99.95% | 99.97% | 99.92% | 99.94% | 99.99% |
| Cross-Dataset (EMBER) | 81.35% | 94.58% | 66.52% | 78.11% | 87.15% |

#### 4. TabNet (BODMAS)

<p align="center">
  <img src="visuals/tabnet-arc.jpeg" width="85%" alt="TabNet Architecture — Feature Transformer → Attentive Transformer × N_steps → Aggregated Output → Malware Probability (with built-in feature importance via sparse attention masks)" />
</p>

<p align="center"><em>TabNet Architecture — Attentive Interpretable Tabular Learning</em></p>

| Protocol | Accuracy | Precision | Recall | F1 | AUC |
|----------|----------|-----------|--------|-----|-----|
| Random | 99.46% | 99.48% | 99.26% | 99.37% | 99.85% |
| Family-Held-Out | 99.91% | 100.00% | 99.91% | 99.95% | N/A |
| Temporal | 99.81% | 99.82% | 99.76% | 99.79% | 99.96% |
| Cross-Dataset (EMBER) | 80.72% | 91.15% | 68.05% | 77.92% | 86.20% |

---

### EMBER 2018-Trained Models

#### 5. XGBoost (EMBER 2018)

| Protocol | Accuracy | F1 | AUC-ROC |
|----------|----------|-----|---------|
| EMBER Test (200K) | 96.10% | 96.12% | 99.27% |
| EMBER Internal (120K) | 97.21% | 97.21% | 99.64% |
| Cross-Dataset (BODMAS) | 96.11% | 95.37% | 99.60% |

#### 6. LightGBM (EMBER 2018)

| Protocol | Accuracy | F1 | AUC-ROC |
|----------|----------|-----|---------|
| EMBER Test (200K) | 95.95% | 95.98% | 99.19% |
| EMBER Internal (120K) | 96.90% | 96.89% | 99.57% |
| Cross-Dataset (BODMAS) | 96.17% | 95.42% | 99.62% |

#### 7. Group-MLP (EMBER 2018)

| Protocol | Accuracy | Precision | Recall | F1 | AUC |
|----------|----------|-----------|--------|-----|-----|
| EMBER Test (200K) | 93.71% | 95.60% | 91.64% | 93.58% | 97.53% |
| Cross-Dataset (BODMAS) | 97.53% | 96.92% | 97.30% | 97.11% | 99.40% |

#### 8. TabNet (EMBER 2018)

| Protocol | Accuracy | Precision | Recall | F1 | AUC |
|----------|----------|-----------|--------|-----|-----|
| EMBER Test (200K) | 94.84% | 94.78% | 94.90% | 94.84% | 98.49% |
| Cross-Dataset (BODMAS) | 66.08% | 56.64% | 87.03% | 68.62% | 81.60% |

---

### Zero-Day Family-Held-Out Results

The most critical evaluation: models trained on known families and tested on **4 held-out families** never seen during training - simulating true zero-day malware detection.

#### Dataset Details

| Metric | Value |
|--------|-------|
| Total samples | 134,435 |
| Features | 2,381 (EMBER-compatible) |
| Benign | 77,142 |
| Malware | 57,293 |
| Families | 583 |
| Held-out families | `gepys`, `benjamin`, `musecador`, `autoit` |
| Train set | 130,217 (53,075 malware + 77,142 benign) |
| Test set | 81,360 (77,142 benign + 4,218 malware) |

#### XGBoost vs LightGBM - Family-Held-Out

| Model | Accuracy | Precision | Recall | F1 Score | AUC-ROC | Malware Missed |
|-------|----------|-----------|--------|----------|---------|----------------|
| XGBoost | 99.87% | 100.00% | 97.51% | 98.74% | 100.00% | 106 / 4,218 |
| **LightGBM** | **100.00%** | **100.00%** | **99.91%** | **99.95%** | **100.00%** | **4 / 4,218** |

#### Confusion Matrices - Family-Held-Out

<p align="center">
  <img src="backend/haruspex/zero_day/data/xgboost_confusion.png" width="32%" />
  <img src="backend/haruspex/zero_day/data/lightgbm_confusion.png" width="32%" />
</p>
<p align="center">
  <em>XGBoost</em> &nbsp;&nbsp;&nbsp; <em>LightGBM</em>
</p>

#### ROC Curves - Family-Held-Out

<p align="center">
  <img src="backend/haruspex/zero_day/data/xgboost_roc.png" width="32%" />
  <img src="backend/haruspex/zero_day/data/lightgbm_roc.png" width="32%" />
</p>
<p align="center">
  <em>XGBoost</em> &nbsp;&nbsp;&nbsp; <em>LightGBM</em>
</p>

---

## Plots & Visualizations

### XGBoost (BODMAS) - Confusion Matrices

<p align="center">
  <img src="outputs/plots/xgboost_random_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/xgboost_family_held_out_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/xgboost_temporal_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/xgboost_cross_dataset_confusion_matrix.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

### XGBoost (BODMAS) - ROC Curves & Feature Importance

<p align="center">
  <img src="outputs/plots/xgboost_random_roc_curve.png" width="24%" />
  <img src="outputs/plots/xgboost_family_held_out_roc_curve.png" width="24%" />
  <img src="outputs/plots/xgboost_temporal_roc_curve.png" width="24%" />
  <img src="outputs/plots/xgboost_cross_dataset_roc_curve.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

<p align="center">
  <img src="outputs/plots/xgboost_feature_importance.png" width="32%" />
</p>

---

### LightGBM (BODMAS) - Confusion Matrices

<p align="center">
  <img src="outputs/plots/lightgbm_random_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/lightgbm_family_held_out_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/lightgbm_temporal_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/lightgbm_cross_dataset_confusion_matrix.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

### LightGBM (BODMAS) - ROC Curves & Feature Importance

<p align="center">
  <img src="outputs/plots/lightgbm_random_roc_curve.png" width="24%" />
  <img src="outputs/plots/lightgbm_family_held_out_roc_curve.png" width="24%" />
  <img src="outputs/plots/lightgbm_temporal_roc_curve.png" width="24%" />
  <img src="outputs/plots/lightgbm_cross_dataset_roc_curve.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

<p align="center">
  <img src="outputs/plots/lightgbm_feature_importance.png" width="32%" />
</p>

---

### Group-MLP (BODMAS) - Confusion Matrices

<p align="center">
  <img src="deepLearning/phase1/plots/mlp_random_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/mlp_family_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/mlp_temporal_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/mlp_cross_cm.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

### Group-MLP (BODMAS) - ROC Curves

<p align="center">
  <img src="deepLearning/phase1/plots/mlp_random_roc.png" width="24%" />
  <img src="deepLearning/phase1/plots/mlp_temporal_roc.png" width="24%" />
  <img src="deepLearning/phase1/plots/mlp_cross_roc.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

### Group-MLP (BODMAS) - Attention & Gate Analysis

<p align="center">
  <img src="deepLearning/phase1/plots/mlp_attention_heatmap.png" width="32%" />
  <img src="deepLearning/phase1/plots/mlp_gate_distribution.png" width="32%" />
  <img src="deepLearning/phase1/plots/mlp_family_gate_profiles.png" width="32%" />
</p>
<p align="center">
  <em>Attention Heatmap</em> &nbsp;&nbsp;&nbsp; <em>Gate Distribution</em> &nbsp;&nbsp;&nbsp; <em>Gate Profiles (Family)</em>
</p>

---

### TabNet (BODMAS) - Confusion Matrices

<p align="center">
  <img src="deepLearning/phase1/plots/tabnet_random_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_family_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_temporal_cm.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_cross_cm.png" width="24%" />
</p>
<p align="center">
  <em>Random</em> &nbsp;&nbsp;&nbsp; <em>Family-Held-Out</em> &nbsp;&nbsp;&nbsp; <em>Temporal</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset</em>
</p>

### TabNet (BODMAS) - ROC Curves & Feature Importance

<p align="center">
  <img src="deepLearning/phase1/plots/tabnet_random_roc.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_temporal_roc.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_cross_roc.png" width="24%" />
  <img src="deepLearning/phase1/plots/tabnet_feature_importance.png" width="24%" />
</p>
<p align="center">
  <em>Random ROC</em> &nbsp;&nbsp;&nbsp; <em>Temporal ROC</em> &nbsp;&nbsp;&nbsp; <em>Cross-Dataset ROC</em> &nbsp;&nbsp;&nbsp; <em>Feature Importance</em>
</p>

---

### XGBoost (EMBER 2018) - Confusion Matrices & ROC

<p align="center">
  <img src="outputs/plots/ember_xgboost_ember_test_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/ember_xgboost_ember_test_roc_curve.png" width="24%" />
  <img src="outputs/plots/ember_xgboost_bodmas_generalization_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/ember_xgboost_bodmas_generalization_roc_curve.png" width="24%" />
</p>
<p align="center">
  <em>EMBER Test CM</em> &nbsp;&nbsp;&nbsp; <em>EMBER Test ROC</em> &nbsp;&nbsp;&nbsp; <em>BODMAS Gen. CM</em> &nbsp;&nbsp;&nbsp; <em>BODMAS Gen. ROC</em>
</p>

<p align="center">
  <img src="outputs/plots/ember_xgboost_feature_importance.png" width="32%" />
</p>

---

### LightGBM (EMBER 2018) - Confusion Matrices & ROC

<p align="center">
  <img src="outputs/plots/ember_lightgbm_ember_test_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/ember_lightgbm_ember_test_roc_curve.png" width="24%" />
  <img src="outputs/plots/ember_lightgbm_bodmas_generalization_confusion_matrix.png" width="24%" />
  <img src="outputs/plots/ember_lightgbm_bodmas_generalization_roc_curve.png" width="24%" />
</p>
<p align="center">
  <em>EMBER Test CM</em> &nbsp;&nbsp;&nbsp; <em>EMBER Test ROC</em> &nbsp;&nbsp;&nbsp; <em>BODMAS Gen. CM</em> &nbsp;&nbsp;&nbsp; <em>BODMAS Gen. ROC</em>
</p>

<p align="center">
  <img src="outputs/plots/ember_lightgbm_feature_importance.png" width="32%" />
</p>

---

### Group-MLP (EMBER 2018) - Confusion Matrices & ROC

<p align="center">
  <img src="deepLearning/phase2/plots/ember_mlp_test_cm.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_mlp_test_roc.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_mlp_cross_bodmas_cm.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_mlp_cross_bodmas_roc.png" width="24%" />
</p>
<p align="center">
  <em>EMBER Test CM</em> &nbsp;&nbsp;&nbsp; <em>EMBER Test ROC</em> &nbsp;&nbsp;&nbsp; <em>Cross-BODMAS CM</em> &nbsp;&nbsp;&nbsp; <em>Cross-BODMAS ROC</em>
</p>

### Group-MLP (EMBER 2018) - Attention & Gate Analysis

<p align="center">
  <img src="deepLearning/phase2/plots/ember_mlp_attention_heatmap.png" width="32%" />
  <img src="deepLearning/phase2/plots/ember_mlp_gate_distribution.png" width="32%" />
</p>
<p align="center">
  <em>Attention Heatmap</em> &nbsp;&nbsp;&nbsp; <em>Gate Distribution</em>
</p>

---

### TabNet (EMBER 2018) - Confusion Matrices & ROC

<p align="center">
  <img src="deepLearning/phase2/plots/ember_tabnet_test_cm.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_tabnet_test_roc.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_tabnet_cross_bodmas_cm.png" width="24%" />
  <img src="deepLearning/phase2/plots/ember_tabnet_cross_bodmas_roc.png" width="24%" />
</p>
<p align="center">
  <em>EMBER Test CM</em> &nbsp;&nbsp;&nbsp; <em>EMBER Test ROC</em> &nbsp;&nbsp;&nbsp; <em>Cross-BODMAS CM</em> &nbsp;&nbsp;&nbsp; <em>Cross-BODMAS ROC</em>
</p>

<p align="center">
  <img src="deepLearning/phase2/plots/ember_tabnet_feature_importance.png" width="32%" />
</p>

---

### Zero-Day Family-Held-Out - Confusion Matrices & ROC

<p align="center">
  <img src="backend/haruspex/zero_day/data/xgboost_confusion.png" width="24%" />
  <img src="backend/haruspex/zero_day/data/xgboost_roc.png" width="24%" />
  <img src="backend/haruspex/zero_day/data/lightgbm_confusion.png" width="24%" />
  <img src="backend/haruspex/zero_day/data/lightgbm_roc.png" width="24%" />
</p>
<p align="center">
  <em>XGBoost CM</em> &nbsp;&nbsp;&nbsp; <em>XGBoost ROC</em> &nbsp;&nbsp;&nbsp; <em>LightGBM CM</em> &nbsp;&nbsp;&nbsp; <em>LightGBM ROC</em>
</p>

---

### XAI - SHAP & LIME Explanations

<p align="center">
  <img src="outputs/plots/shap_summary.png" width="32%" />
  <img src="outputs/plots/phase2_shap_summary.png" width="32%" />
</p>
<p align="center">
  <em>Phase 1 SHAP Summary</em> &nbsp;&nbsp;&nbsp; <em>Phase 2 SHAP Summary</em>
</p>

<p align="center">
  <img src="outputs/plots/lime_sample_0.png" width="32%" />
  <img src="outputs/plots/lime_sample_1.png" width="32%" />
  <img src="outputs/plots/lime_sample_2.png" width="32%" />
</p>
<p align="center">
  <em>LIME Sample 0</em> &nbsp;&nbsp;&nbsp; <em>LIME Sample 1</em> &nbsp;&nbsp;&nbsp; <em>LIME Sample 2</em>
</p>

<p align="center">
  <img src="outputs/plots/lime_sample_3.png" width="32%" />
  <img src="outputs/plots/lime_sample_4.png" width="32%" />
</p>
<p align="center">
  <em>LIME Sample 3</em> &nbsp;&nbsp;&nbsp; <em>LIME Sample 4</em>
</p>

<p align="center">
  <img src="visuals/shap+lime.png" width="85%" alt="Unified Investigation Report — Correlated AI+Forensic Evidence with SHAP/LIME feature attributions, malware score, and severity-scored evidence items" />
</p>

<p align="center"><em>Unified Investigation Report — Correlated AI + Forensic Evidence</em></p>

---

## Folder Structure

```
HARUSPEX/
├── src/                              # React+TypeScript frontend
│   ├── pages/                        # Dashboard, Explorer, Upload pages
│   ├── services/api.ts               # API client
│   └── assets/hero.png               # Hero image
├── public/                           # Static assets (favicon, icons)
├── backend/
│   ├── haruspex/                     # Python package
│   │   ├── config.py                 # Paths, hyperparameters, feature names
│   │   ├── api/                      # FastAPI endpoints (predict, explain, models)
│   │   ├── data/                     # BODMAS loader + split strategies
│   │   ├── models/                   # XGBoost + LightGBM wrappers
│   │   ├── xai/                      # SHAP + LIME explainers
│   │   ├── forensics/                # Static PE analysis + YARA rules + IOCs
│   │   ├── correlation/              # ★ Evidence correlation engine (core contribution)
│   │   ├── evaluation/               # Metrics + 4 evaluation protocols
│   │   ├── zero_day/                 # Family-held-out zero-day evaluation
│   │   │   ├── familyout.py          # Zero-day evaluation script
│   │   │   ├── logs.txt              # Evaluation logs
│   │   │   └── data/                 # Models, plots, metrics for zero-day
│   │   └── utils/                    # Logging + storage
│   ├── scripts/                      # Training, evaluation, dataset prep
│   ├── tests/                        # Unit + integration tests
│   ├── phase2/                       # EMBER 2018 training scripts
│   ├── dataset/                      # BODMAS + EMBER raw data
│   ├── requirements.txt
│   └── pyproject.toml
├── deepLearning/                     # Deep learning models
│   ├── phase1/                       # BODMAS-trained MLP + TabNet
│   │   ├── plots/                    # 18 evaluation plots
│   │   └── reports/                  # Result JSONs + logs
│   ├── phase2/                       # EMBER-trained MLP + TabNet
│   │   ├── plots/                    # 11 evaluation plots
│   │   └── reports/                  # Result JSONs + logs
│   ├── models/                       # Shared model architectures
│   └── utils/                        # Config, data loaders, plotting
├── outputs/                          # Generated by train.py
│   ├── models/                       # Saved model files
│   ├── plots/                        # 35 evaluation + XAI plots
│   └── reports/                      # Investigation reports (JSON + TXT)
├── .github/                          # GitHub templates & workflows
├── README.md
├── package.json
├── vite.config.ts
└── tsconfig.json
```

---

## Tech Stack

### Languages

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=for-the-badge&logo=typescript&logoColor=white)

### Frameworks & Libraries

![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=for-the-badge&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-FF6F00?style=for-the-badge&logo=xgboost&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-FF9800?style=for-the-badge&logo=lightgbm&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-F05033?style=for-the-badge&logo=shap&logoColor=white)
![LIME](https://img.shields.io/badge/LIME-FF5722?style=for-the-badge)
![Recharts](https://img.shields.io/badge/Recharts-333333?style=for-the-badge&logo=react&logoColor=white)

### Forensics & Security

![LIEF](https://img.shields.io/badge/LIEF-4CAF50?style=for-the-badge)
![YARA](https://img.shields.io/badge/YARA-F44336?style=for-the-badge&logo=yara&logoColor=white)

### Databases & Data

![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-FFDD00?style=for-the-badge&logo=matplotlib&logoColor=black)

### DevOps / CI / Tools

![Vite](https://img.shields.io/badge/Vite-646CFF?style=for-the-badge&logo=vite&logoColor=white)
![Ruff](https://img.shields.io/badge/Ruff-F7D44C?style=for-the-badge&logo=ruff&logoColor=black)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![Oxlint](https://img.shields.io/badge/Oxlint-4D4D4D?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)

---

## Dependencies & Packages

### Backend - Runtime Dependencies

<details>
<summary><strong>Web API</strong></summary>

[![fastapi](https://img.shields.io/pypi/v/fastapi?style=for-the-badge&label=fastapi)](https://pypi.org/project/fastapi/) - High-performance async web framework

[![uvicorn](https://img.shields.io/pypi/v/uvicorn?style=for-the-badge&label=uvicorn)](https://pypi.org/project/uvicorn/) - ASGI server

[![pydantic](https://img.shields.io/pypi/v/pydantic?style=for-the-badge&label=pydantic)](https://pypi.org/project/pydantic/) - Data validation

[![python-multipart](https://img.shields.io/pypi/v/python-multipart?style=for-the-badge&label=python-multipart)](https://pypi.org/project/python-multipart/) - File upload support

[![python-dotenv](https://img.shields.io/pypi/v/python-dotenv?style=for-the-badge&label=python-dotenv)](https://pypi.org/project/python-dotenv/) - Environment variable management

</details>

<details>
<summary><strong>Machine Learning</strong></summary>

[![xgboost](https://img.shields.io/pypi/v/xgboost?style=for-the-badge&label=xgboost)](https://pypi.org/project/xgboost/) - Gradient boosting framework

[![lightgbm](https://img.shields.io/pypi/v/lightgbm?style=for-the-badge&label=lightgbm)](https://pypi.org/project/lightgbm/) - Gradient boosting framework

[![scikit-learn](https://img.shields.io/pypi/v/scikit-learn?style=for-the-badge&label=scikit-learn)](https://pypi.org/project/scikit-learn/) - ML utilities

</details>

<details>
<summary><strong>Explainable AI (XAI)</strong></summary>

[![shap](https://img.shields.io/pypi/v/shap?style=for-the-badge&label=shap)](https://pypi.org/project/shap/) - SHAP (SHapley Additive exPlanations)

[![lime](https://img.shields.io/pypi/v/lime?style=for-the-badge&label=lime)](https://pypi.org/project/lime/) - Local Interpretable Model-agnostic Explanations

</details>

<details>
<summary><strong>Data & Visualization</strong></summary>

[![pandas](https://img.shields.io/pypi/v/pandas?style=for-the-badge&label=pandas)](https://pypi.org/project/pandas/) - Data manipulation

[![numpy](https://img.shields.io/pypi/v/numpy?style=for-the-badge&label=numpy)](https://pypi.org/project/numpy/) - Numerical computing

[![matplotlib](https://img.shields.io/pypi/v/matplotlib?style=for-the-badge&label=matplotlib)](https://pypi.org/project/matplotlib/) - Plotting

</details>

<details>
<summary><strong>Forensics</strong></summary>

[![lief](https://img.shields.io/pypi/v/lief?style=for-the-badge&label=lief)](https://pypi.org/project/lief/) - PE/ELF/MachO parser

[![yara-python](https://img.shields.io/pypi/v/yara-python?style=for-the-badge&label=yara-python)](https://pypi.org/project/yara-python/) - YARA rule engine

[![ember](https://img.shields.io/pypi/v/ember?style=for-the-badge&label=ember)](https://pypi.org/project/ember/) - EMBER v2 feature vectorizer

</details>

### Backend - Dev Dependencies

<details>
<summary><strong>Testing & Tooling</strong></summary>

[![pytest](https://img.shields.io/pypi/v/pytest?style=for-the-badge&label=pytest)](https://pypi.org/project/pytest/) - Test framework

[![httpx](https://img.shields.io/pypi/v/httpx?style=for-the-badge&label=httpx)](https://pypi.org/project/httpx/) - HTTP client (FastAPI TestClient)

[![ruff](https://img.shields.io/pypi/v/ruff?style=for-the-badge&label=ruff)](https://pypi.org/project/ruff/) - Python linter + formatter

</details>

### Deep Learning - Runtime Dependencies

<details>
<summary><strong>Deep Learning</strong></summary>

[![torch](https://img.shields.io/pypi/v/torch?style=for-the-badge&label=torch)](https://pypi.org/project/torch/) - PyTorch deep learning framework

[![pytorch-tabnet](https://img.shields.io/pypi/v/pytorch-tabnet?style=for-the-badge&label=pytorch-tabnet)](https://pypi.org/project/pytorch-tabnet/) - TabNet implementation for PyTorch

</details>

### Frontend - Runtime Dependencies

<details>
<summary><strong>Frontend Packages</strong></summary>

[![react](https://img.shields.io/npm/v/react?style=for-the-badge&label=react)](https://www.npmjs.com/package/react) - UI library

[![react-dom](https://img.shields.io/npm/v/react-dom?style=for-the-badge&label=react-dom)](https://www.npmjs.com/package/react-dom) - React DOM renderer

[![react-router-dom](https://img.shields.io/npm/v/react-router-dom?style=for-the-badge&label=react-router-dom)](https://www.npmjs.com/package/react-router-dom) - Client-side routing

[![recharts](https://img.shields.io/npm/v/recharts?style=for-the-badge&label=recharts)](https://www.npmjs.com/package/recharts) - Charting library

</details>

### Frontend - Dev Dependencies

<details>
<summary><strong>Build & Dev Tools</strong></summary>

[![vite](https://img.shields.io/npm/v/vite?style=for-the-badge&label=vite)](https://www.npmjs.com/package/vite) - Build tool & dev server

[![typescript](https://img.shields.io/npm/v/typescript?style=for-the-badge&label=typescript)](https://www.npmjs.com/package/typescript) - TypeScript compiler

[![oxlint](https://img.shields.io/npm/v/oxlint?style=for-the-badge&label=oxlint)](https://www.npmjs.com/package/oxlint) - Fast linter

[![@vitejs/plugin-react](https://img.shields.io/npm/v/@vitejs/plugin-react?style=for-the-badge&label=@vitejs/plugin-react)](https://www.npmjs.com/package/@vitejs/plugin-react) - Vite React plugin

</details>

---

## Testing

```bash
cd backend
source .venv/bin/activate

# Run all tests
pytest tests/ -v

# URL parsing, API, model loading and inference
python -m pytest tests/unit/test_phishing.py -q

# Run specific test modules
pytest tests/unit/test_models.py -v
pytest tests/unit/test_forensics.py -v
pytest tests/unit/test_correlator.py -v
pytest tests/integration/test_full_pipeline.py -v
```

### Linting

```bash
# Python (backend)
cd backend
ruff check .
ruff format .

# TypeScript (frontend)
npm run lint
```

---

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the MIT License - see [LICENSE](LICENSE) for details.

---

## Security

To report security vulnerabilities, please see [SECURITY.md](SECURITY.md).

---

## Code of Conduct

This project follows the Contributor Covenant Code of Conduct - see [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

---

<p align="center">Made with ❤ by <a href="https://github.com/H0NEYP0T-466">H0NEYP0T-466</a></p>
