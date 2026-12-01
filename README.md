# RanSMAP Ransomware Binary Classification & Adaptive Analyzer

A production-ready Ransomware Binary Classification system built around a **Temporal-Aware Harmonic Transformer** and **Frozen Transformer Embedding Similarity Memory**, wrapped in a **Discord-inspired Flask Web Application** and **CLI tool**.

> **Attribution & Dataset Origin**
> Based on [`@gmh5225`'s RanSMAP-Ransomware-Binary-Classification](https://github.com/gmh5225/RanSMAP-Ransomware-Binary-Classification) repository and the **RanSMAP** hardware-telemetry dataset by Manabu Hirano and Takeshi Kobayashi (*CC BY-ND 4.0*), which captures low-level storage and memory access patterns (`mem_read`, `mem_write`, `mem_exec`, `mem_readwrite`, `ata_read`, `ata_write`).

---

## Key Features

### 1. Temporal-Aware Transformer + Frozen Embedding Similarity Memory
* **Single Unified Deep Learning Pipeline**: Powered exclusively by `temporal_transformer_model.pkl` (`TemporalAwareTransformerClassifier` via `TemporalTransformerWrapper`), replacing earlier classical Bagging baselines.
* **Balanced Reference Embedding Bank (`reference_embeddings.npz`)**: Stores `4,200 x 64` normalized float32 training embeddings alongside class labels. During inference, predictions blend the base Transformer probability (`alpha=0.65`) with cosine *k*-nearest-neighbor similarity (`k=15`) over the frozen 64-D representation space.
* **Adaptive User-Guided Memory (No Retraining Required)**: Turning on the **Upload New Ransomware / Labeled Sample** option lets users upload telemetry tagged as either **Ransomware** or **Benign**. Up to `500` representative normalized embeddings per upload are stored per account in SQLite (`labeled_samples`) and queried alongside `reference_embeddings.npz` at inference time—adapting immediately to unseen ransomware families without gradient updates, model retraining, or catastrophic forgetting.

### 2. Discord-Inspired Single-Sidebar Web Interface
* **Streamlined Navigation**: Single-sidebar layout with five workspace views: `# Classifier`, `# User`, `# Log`, `# Settings`, and `# About`, paired with a clean bottom-left user dock.
* **5 Discord Themes & Warm Contrast Accents**: Switch between **Dark**, **Ash**, **Onyx**, **Light**, and **Dusk** themes plus customizable accent colors, persisted per signed-in user in SQLite (or local settings).
* **Flexible Telemetry Upload**: Upload all **6 individual CSV files** (`mem_read`, `mem_write`, `mem_exec`, `mem_readwrite`, `ata_read`, `ata_write`) or a single **`.zip` archive** containing all six CSVs (`zip_file`, `file_0..5`, or `files`).
* **Bundled Demo Mode & CSV Export**: Run instant checks on the bundled `samples/benign` and `samples/ransomware` datasets and export row-level predictions via `/download/predictions`.

### 3. User Accounts, Settings & Audit Logs
* **Authentication (`/api/auth/*`)**: Register, sign in, sign out, and update profile metadata (`/api/auth/me`, `/api/auth/register`, `/api/auth/login`, `/api/auth/logout`, `/api/auth/profile`).
* **Persistent Settings (`/api/settings`)**: Stores default verdict threshold (`50`), preview row limit (`100`), display toggles (`show_hex_gpa`, `show_storage_telemetry`, `compact_tables`, `auto_scroll_results`), `accent_color`, and `theme` in SQLite (`instance/ransmap.db`).
* **Software-Check History (`/api/logs`)**: Signed-in users have their classification runs saved in SQLite (`check_logs`), while guest sessions track recent runs via a compressed `ransmap_guest_logs` HTTP cookie.

---

## Model Performance & Adaptive Benchmarks

### Production Model Evaluation
Evaluated on **356,476** test rows (`temporal_transformer_model.pkl` base Temporal-Aware Harmonic Transformer):

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **Benign** | 0.9546 | 0.9503 | 0.9525 | 131,388 |
| **Ransomware** | 0.9711 | 0.9736 | 0.9724 | 225,088 |
| **Overall** | **0.9650 Accuracy** | **0.9650 Weighted F1** | **0.9724 Binary F1** | **356,476** |

On a **50,000-row** stratified test evaluation comparing base inference vs. blended cosine *k*-NN (`alpha=0.65`, `k=15` with `reference_embeddings.npz`):

| Inference Mode | Accuracy | Weighted F1 |
| :--- | :---: | :---: |
| Base Transformer alone | 0.9651 | 0.9651 |
| **Transformer + Reference Embedding *k*-NN (`alpha=0.65`, `k=15`)** | **0.9801** | **0.9801** |

Bundled sample verification (`alpha=0.65`, `k=15`):
* `samples/benign`: **0.04%** flagged as ransomware (`1.032s`)
* `samples/ransomware`: **99.66%** flagged as ransomware (`1.102s`)

### Unseen Ransomware Family Adaptation (Zero-Shot Holdout Benchmarks)
We evaluated adaptation strategies on held-out ransomware families (120k known train/test split, 2,000 uploaded family samples + 10,000 unseen test samples):

#### Held-out `LockBit`
| Strategy | Known Weighted F1 | New (`LockBit`) Recall | Combined Weighted F1 |
| :--- | :---: | :---: | :---: |
| Base Model (no adaptation) | 0.9601 | 0.6691 | 0.8903 |
| Decision-Rule Threshold Shift (`0.20`, no retraining) | 0.9440 | 0.6855 | 0.8817 |
| Incremental Fine-Tuning w/ 15k Replay | 0.9416 | 0.9419 | 0.9418 |
| **Balanced Frozen Embedding Similarity (`alpha=0.65`, `k=15`, no retraining)** | **0.9655** | **0.9571** | **0.9634** |

#### Held-out `Conti`
| Strategy | Known Weighted F1 | New (`Conti`) Recall | Combined Weighted F1 |
| :--- | :---: | :---: | :---: |
| Base Model (no adaptation) | 0.9377 | 0.7436 | 0.8914 |
| **Balanced Frozen Embedding Similarity (`alpha=0.65`, `k=15`, no retraining)** | **0.9673** | **0.9905** | **0.9731** |

Naive decision-rule shifts degrade precision on known traffic; **Balanced Frozen Embedding Similarity** delivers superior recall on new families without degrading known-traffic F1 or retraining weights.

---

## Repository Layout

```text
checkPS/
├── app.py                             # Flask server, REST API routes, and CLI entry point
├── app_store.py                       # SQLite persistence layer (instance/ransmap.db)
├── classifier_pipeline.py             # Temporal Transformer wrapper, embedding memory, and CSV/ZIP pipeline
├── temporal_transformer_model.pkl     # Serialized Temporal-Aware Harmonic Transformer (~175 KB)
├── reference_embeddings.npz           # Balanced 4,200 x 64 float32 training embedding bank (~975 KB)
├── requirements.txt                   # Python dependencies
├── test_app.py                        # Automated unit test suite (23 tests)
├── templates/
│   └── index.html                     # Discord-inspired single-sidebar Web UI
├── samples/
│   ├── benign/                        # Sample benign 6-CSV telemetry capture
│   └── ransomware/                    # Sample ransomware 6-CSV telemetry capture
├── LICENSE
└── README.md
```

---

## Installation

Install dependencies inside a Python virtual environment:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Core packages (`requirements.txt`):
* `flask>=3.0.0`
* `torch>=2.0.0`
* `numpy>=1.24.0`
* `pandas>=2.0.0`
* `scikit-learn>=1.3.0`
* `joblib>=1.3.0`

---

## Usage

### 1. Web Application Mode
Start the Flask server (defaults to `127.0.0.1:5000`):

```bash
venv/bin/python3 app.py
```

Custom host/port:

```bash
venv/bin/python3 app.py --host 0.0.0.0 --port 8080
```

Then open the app in your browser to:
1. Upload either all **6 CSV files** or a **`.zip` archive** in `# Classifier` (or click a bundled demo sample).
2. Inspect per-event predictions, probability confidence, verdict breakdown, hex GPA, and storage telemetry.
3. Optionally toggle **Upload New Ransomware / Labeled Sample**, select **Ransomware** or **Benign**, and store representative embeddings into your personal memory bank via `/api/samples` (or `/api/learn`).
4. Review prior scans in `# Log`, customize themes (`dark`, `ash`, `onyx`, `light`, `dusk`) and display options in `# Settings`, or manage your account in `# User`.

### 2. Command-Line Interface (CLI) Mode
Run inference directly against 6 CSV files, a directory, or a built-in sample:

```bash
# Run on a bundled sample
venv/bin/python3 app.py --sample ransomware
venv/bin/python3 app.py --sample benign

# Run on a directory containing the 6 CSV files
venv/bin/python3 app.py --dir samples/ransomware

# Run on 6 explicit CSV paths
venv/bin/python3 app.py mem_read.csv mem_write.csv mem_exec.csv mem_readwrite.csv ata_read.csv ata_write.csv
```

Optional flag: `--model temporal_transformer` (the active default).

### 3. API Endpoints Overview
* `GET /` — Web UI
* `GET /api/models` — Active model status and adaptive reference metadata
* `POST /api/predict` — Classify 6 CSVs or a `.zip` archive (optionally using user-owned labeled memory)
* `GET /api/demo` — Classify bundled `benign` or `ransomware` sample (`?type=benign|ransomware`)
* `GET /download/predictions` — Download latest prediction results CSV
* `GET /api/samples`, `POST /api/samples` (alias `POST /api/learn`), `DELETE /api/samples`, `DELETE /api/samples/<id>` — Manage adaptive labeled embedding samples
* `GET /api/logs`, `DELETE /api/logs` — View or clear software-check history logs
* `GET /api/settings`, `POST /api/settings` — Read or update persisted UI/threshold settings
* `GET /api/auth/me`, `POST /api/auth/register`, `POST /api/auth/login`, `POST /api/auth/logout`, `POST/PUT /api/auth/profile` — Account authentication and profile updates

---

## Running Tests

Run the full unit test suite (23 tests covering model loading, CSV/`zip` pipeline processing, Flask routes, auth, settings, logs, and adaptive embedding memory):

```bash
venv/bin/python3 -m unittest test_app.py -v
```
