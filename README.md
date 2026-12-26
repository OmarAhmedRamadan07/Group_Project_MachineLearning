# Product-Conditioned Fault-Signature Learning for Cross-Regime Cold-Rolling Diagnosis

**Course:** CET351 – Machine Learning (Group Project)  
**Institution:** El Sewedy University of Technology (SUTech)  
**Course Coordinator:** Dr. Mohanad Ayman | **Teaching Assistant:** Eng. Ashraf A. Mohamed  

### Team Members
| Name | Student ID | Role |
| :--- | :---: | :--- |
| **Omar Ahmed Ramadan** | `240102684` | **Team Leader** — Data Audit, Leak-Free Splits, Proposed 3-Stage ML Pipeline & Saved Model |
| **Ahmed Mohamed Fathy** | `240102791` | Related Work (6 Papers), Evaluation Harness, Comparison Models, CORAL DA & Ablation Study |
| **Moaaz Abd Aljawwad** | `240100323` | FastAPI JSON Backend (`8_app/backend/`), Pure HTML/CSS/JS HMI Frontend (`8_app/frontend/`), Validation & Live Demo |

---

## 1. Project Overview

In a 5-stand **Tandem Cold Mill (TCM)**, rolling force, drive torque, and motor power shift sharply whenever the mill switches to a new steel product (different entry/exit thickness, width, or yield strength) or increases line speed by **+30%**. Standard classifiers and unsupervised anomaly detectors mistake these legitimate operating shifts for equipment faults.

We design and deploy a **Product-Conditioned Fault-Signature Learning** pipeline saved as a single `scikit-learn` `Pipeline` (`7_models/model.joblib`):
1. **Product- & Physics-Conditioned Healthy-Reference Normalization:** Fits Bland & Ford dimensionless rolling invariants and `RidgeCV` healthy baselines strictly on verified normal training coils (with out-of-product `GroupKFold` residual calibration).
2. **Inter-Stand Topology Contrast:** Computes local-vs-neighbor residual contrasts, mill-wide stand dominance, and bracketing inter-stand tension drops to separate local stand faults from propagated strip disturbances.
3. **Selective Signature Transfer + Calibrated Multilabel Classification:** Ranks features strictly on held-out source products (`heldout_source_val`) using $J_\lambda(j) = D_j / (1 + \lambda I_j)$, preserving dimensionless regime context (`ctx_*`) alongside transferable residuals before 16-label `HistGradientBoostingClassifier` classification.

### Key Executed Results (Zero Target Labels on Shifted Regimes)
| Evaluation Regime | Macro PR-AUC | Macro-F1 | Stand-Loc Acc | Healthy Unseen FAR |
| :--- | :---: | :---: | :---: | :---: |
| **`ds4` Unseen Products** (`4,002` coils, 4 unseen grades) | **0.9399** | **0.8747** | **100.0%** | **0.62%** |
| **`ds6` High-Capacity +30% Speed + New Products** (`3,409` coils) | **0.9801** | **0.9824** | **100.0%** | **0.23%** |
| *Best Raw Tree Baseline (`Raw HistGB`) on `ds6`* | *0.3360* | *0.2775* | *67.86%* | *6.29%* |
| *Ordinary Domain Adaptation (`CORAL + HistGB`) on `ds6`* | *0.4748* | *0.3509* | *79.76%* | *1.52%* |

---

## 2. Dataset

- **Name:** *TCM: Benchmark Datasets for Predictive Maintenance in Steel Manufacturing* (Jakubowski, Bobek & Nalepa)
- **Download Link (Zenodo):** [https://doi.org/10.5281/zenodo.11469702](https://doi.org/10.5281/zenodo.11469702)
- **Companion Paper (*Frontiers in AI*, 2026):** [https://doi.org/10.3389/frai.2026.1770922](https://doi.org/10.3389/frai.2026.1770922)
- **License:** CC BY 4.0
- **Size & Structure:** 6 CSV files (`1_data/tcm5_dataset_1.csv` – `tcm5_dataset_6.csv`), **120,027 coils**, **51 numeric process features**, **16 binary multilabel fault targets** (~4.97% faulty coils; 90 coils carry 2 simultaneous faults), zero missing values.
- **Scope Note:** The dataset is generated from a physics-based Bland & Ford cold-rolling simulator; results apply to simulated coil-level fault detection and stand localization, not early-failure (RUL) prognostics.

---

## 3. Repository Structure

```text
Group_Project_MachineLearning/
├── README.md                                  # Project guide & exact run commands
├── requirements.txt                           # Unified Python dependencies (ML + Web App)
├── report.pdf                                 # Final technical report (<= 8 pages)
├── slides.pptx                                # Presentation deck (10 slides)
├── 1_data/                                    # TCM datasets 1..6 (CSV)
├── 2_data_audit/
│   └── tcm_data_audit.ipynb                   # Data integrity, cleaning, drift & physics audit
├── 3_splits_and_evaluation/
│   ├── splits_and_evaluation.ipynb            # Leak-free chronological & unseen-product splits
│   ├── split_manifest.json                    # Deterministic row indices for ds4, ds5, ds6
│   └── split_specification.md                 # Split protocol documentation
├── 4_training_pipeline/
│   ├── product_conditioned_training.ipynb     # 3-stage model training, tuning & model export
│   ├── cross_regime_results.csv               # Executed cross-regime evaluation metrics
│   └── experimental_setup.json                # Hardware, timing & software versions
├── 5_baselines_and_ablations/
│   ├── baselines_da_ablations.ipynb           # 5-way comparison, CORAL DA, ablations & budget curve
│   ├── main_5way_comparison.csv
│   ├── ablation_study_results.csv
│   └── equal_label_budget_results.csv
├── 6_related_work/
│   └── focused_literature_comparison.md       # 6 peer-reviewed papers with DOIs & comparison table
├── 7_models/
│   ├── model.joblib                           # Serialized 3-stage sklearn Pipeline (3.62 MB)
│   ├── pipeline_components.py                 # Custom sklearn transformers & classifier
│   ├── metadata.json                          # 51 features, 16 labels, thresholds & train ranges
│   └── samples.json                           # 6 verified unseen/shifted demo coils
└── 8_app/
    ├── backend/
    │   ├── main.py                            # FastAPI app (startup model load + JSON API + static UI)
    │   └── schemas.py                         # Strict Pydantic v2 schema + physical constraints (HTTP 422)
    ├── frontend/
    │   ├── index.html                         # ISA-101 light industrial 5-stand HMI dashboard
    │   ├── style.css                          # High-contrast light industrial stylesheet
    │   └── app.js                             # Pure JS fetch() JSON client, SVG schematic & 422 UI
    ├── requirements.txt                       # App-specific pinned dependencies
    └── README.md                              # Detailed API schema, demo script & UI color rationale
```

---

## 4. Quick Start — Run the Web Application (One Command)

> **Recommended Python Version:** Python **3.11** (model saved with `Python 3.11.5`, `scikit-learn 1.7.2`, `numpy 2.2.6`, `pandas 2.3.2`, `joblib 1.5.2`).

### Step 1: Install dependencies
From the repository root (`Group_Project_MachineLearning/`):
```bash
pip install -r requirements.txt
```

### Step 2: Launch the Backend + Frontend together
Run a single command from the repository root:
```bash
uvicorn main:app --app-dir 8_app/backend --port 8000
```

### Step 3: Open in your browser
- **Interactive HMI Dashboard:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
- **FastAPI Interactive Docs (Swagger):** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **Health Check Endpoint:** [http://127.0.0.1:8000/health](http://127.0.0.1:8000/health)

---

## 5. Reproducing the ML Pipeline (Notebooks)

Execute the notebooks in numerical order from the repository root:
1. `2_data_audit/tcm_data_audit.ipynb` — Verifies 0 nulls/infs/duplicates, multilabel co-occurrence, and change-points in `ds5`/`ds6`.
2. `3_splits_and_evaluation/splits_and_evaluation.ipynb` — Generates leak-free `split_manifest.json`.
3. `4_training_pipeline/product_conditioned_training.ipynb` — Trains the 3-stage pipeline, calibrates thresholds on `heldout_source_val`, and exports `7_models/model.joblib` (`7.31 s` on CPU).
4. `5_baselines_and_ablations/baselines_da_ablations.ipynb` — Reproduces the 5-family benchmark, `CORAL` DA, equal-label-budget study, and single-component ablations.
