# AI-Based Network Intrusion Detection

A research and portfolio project for classifying individual network-flow records
using a classical machine-learning baseline and two deep-learning models.

> **Important:** The bundled experiment uses generated synthetic data. This
> repository is an educational prototype, not a live network monitor or a
> production intrusion-prevention system.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Random%20Forest-F7931E)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-FF6F00)
![Streamlit](https://img.shields.io/badge/Streamlit-dashboard-FF4B4B)

## Project overview

The system classifies one network flow at a time from a vector of 76 numeric
features. The included synthetic experiment uses five labels:

- `Benign` — normal traffic
- `DDoS` — distributed denial of service
- `DoS` — denial of service
- `Probe` — network probing or scanning
- `WebAttack` — web application attack activity

Three model families are compared:

1. **Random Forest** — classical baseline and the best-performing model in the
   reported synthetic experiment.
2. **1D-CNN** — a convolutional neural network applied to the feature vector.
3. **Transformer** — a self-attention model over the feature vector.

A soft-vote experiment averages the CNN and Transformer class probabilities.
The Streamlit dashboard currently uses the saved Random Forest model.

## Architecture

![Data preparation pipeline](assets/pipeline.svg)

![Per-flow model comparison](assets/ensemble.svg)

The pipeline is:

1. Load one or more CSV files from `data/raw/`.
2. Clean missing, infinite, and duplicate records.
3. Remove identifier columns and select numeric features.
4. Map source labels into the configured traffic categories.
5. Split the dataset into train, validation, and test partitions.
6. Fit the MinMax scaler on the training partition only.
7. Train Random Forest, 1D-CNN, and Transformer models.
8. Evaluate predictions and optionally launch the Streamlit dashboard.

## Reported experimental results

The following values are transcribed from the supplied project report. They
come from the **synthetic local experiment**, not from a fresh evaluation on
real CIC-IDS2017 traffic. See [`docs/EXPERIMENT_RESULTS.md`](docs/EXPERIMENT_RESULTS.md)
for context and limitations.

| Model | Accuracy | Macro Recall | Macro F1 | Weighted F1 | Attack FPR |
|---|---:|---:|---:|---:|---:|
| **Random Forest** | **0.9994** | **0.9989** | **0.9994** | **0.9994** | **0.0000** |
| 1D-CNN | 0.7050 | 0.2000 | 0.1654 | 0.5830 | 0.0000 |
| Transformer | 0.8093 | 0.6507 | 0.6074 | 0.8134 | 0.1139 |
| CNN + Transformer ensemble | 0.7613 | 0.3700 | 0.3625 | 0.6666 | 0.0000 |

The Random Forest was strongest on this generated dataset. Synthetic data can
contain artificial patterns that are easier to classify than real network
traffic, so these scores must not be presented as real-world detection rates.
The reported ensemble also failed to detect the DDoS and WebAttack classes in
that experiment.

## Quick start

### 1. Create and activate a virtual environment

Windows PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the dashboard with the included checkpoints

```bash
streamlit run app/intrusion_dashboard.py
```

The bundled test sample and model artifacts allow the demo to run without
regenerating the training data. Choose a test sample, upload a CSV containing
the expected feature columns, or try the clearly-labelled synthetic
illustration mode.

### 4. Rebuild the experiment from synthetic data

To regenerate the local data and retrain all models:

```bash
python -m src.synthetic_data
python -m src.preprocess
python -m src.train
python -m src.evaluate
streamlit run app/intrusion_dashboard.py
```

Training can take longer on CPU, especially for the neural models. Use
`python -m src.train --epochs 3` for a quick pipeline smoke test.

### 5. Run tests

```bash
pytest -q
```

## Using real CIC-IDS2017 data

The project is designed to accept CIC-IDS2017-style CSV flow data. The dataset
itself is not included. Obtain it from its official provider and review its
terms before use. Place the relevant CSV files in `data/raw/`, then run:

```bash
python -m src.preprocess
python -m src.train
python -m src.evaluate
```

The pipeline saves the discovered feature schema to
`models/feature_columns.json`. If the real dataset has a different feature
count or set of columns, verify the model input shape and update the project
configuration before training. Do not reuse the bundled synthetic checkpoints
as if they had been trained on real CIC-IDS2017 data.

## Streamlit dashboard

The dashboard supports:

- Selecting one of the bundled held-out test examples.
- Uploading a CSV with the exact expected feature names; the first row is
  scored after schema validation and scaling.
- Generating an arbitrary scaled feature vector for a visual demonstration.

The synthetic illustration is not a realistic network flow. The dashboard
classifies records; it does not capture packets, inspect payloads, monitor a
network interface, or block malicious traffic.

## Repository structure

```text
.
├── app/
│   └── intrusion_dashboard.py
├── assets/
│   ├── ensemble.svg
│   └── pipeline.svg
├── data/
│   ├── README.md
│   ├── raw/                 # generated/downloaded CSVs are not committed
│   └── processed/           # only a small demo test split is bundled
├── docs/
│   └── EXPERIMENT_RESULTS.md
├── models/
│   ├── cnn_model.keras
│   ├── feature_columns.json
│   ├── label_map.json
│   ├── rf_baseline.pkl
│   ├── scaler.pkl
│   └── transformer_model.keras
├── src/
│   ├── evaluate.py
│   ├── models.py
│   ├── preprocess.py
│   ├── synthetic_data.py
│   └── train.py
├── tests/
├── ATTRIBUTION.md
├── config.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Limitations and responsible use

- The bundled dataset is artificial and is intended to exercise the code path.
- The supplied metrics do not establish performance on operational networks.
- The system performs per-flow classification, not temporal sequence analysis.
- The dashboard uses Random Forest only; the deep models are part of the
  training/evaluation experiment.
- The application does not ingest live packets or prevent attacks.
- Serialized `.pkl` / joblib artifacts can execute code when loaded. Load model
  files only from sources you trust.
- This software is for education and research. Do not rely on it as the sole
  security control for a real network.

## Attribution and license

The MIT License from the supplied project archive is retained in
[`LICENSE`](LICENSE). It includes the original notice for Kokou Adje. See
[`ATTRIBUTION.md`](ATTRIBUTION.md) before redistributing or describing the
project. Do not claim authorship of third-party code or assets; describe only
your own modifications.
