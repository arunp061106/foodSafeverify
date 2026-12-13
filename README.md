# FoodSafe Verify

**Core Question:** *Which errors in food lab data can flip a sample from `UNSAFE` to `SAFE`?*

> **Synthetic Data & Regulatory Notice:** The 5,000-row dataset and 24-report extraction benchmark in this repository are **synthetic**. Verified thresholds cite the *Food Safety and Standards (Contaminants, Toxins and Residues) Regulations, 2011* (FSSAI); all other thresholds are explicitly marked `illustrative`. Never present synthetic results as real FSSAI surveillance findings.

---

## 1. Problem

Food safety laboratory spreadsheets and digitized certificates frequently suffer from transcription and export defects: missing readings, negative sign errors, duplicate re-entries, unit mismatches (`mg/kg` vs `µg/kg` vs `mg/100g`), and decimal point shifts (`42.0 → 4.2 µg/kg`).

Simple deterministic validation catches missing values, negative numbers, duplicates, and explicit unit mismatches, but **silent `0.1x` decimal shifts and unconverted unit shifts** remain positive, carry valid unit strings, and sit below the regulatory limit—quietly flipping genuinely `UNSAFE` samples into `SAFE` release certificates.

---

## 2. Method & Architecture

### Verification Flow
`Upload Report → Extract Fields (Strict JSON Schema) → Human Review → Deterministic Rules → ML Risk Score + SHAP → Verdict Impact → Persistent Audit Log`

- **Strict Safety Boundary:** The LLM Vision / text extractor **only extracts raw fields** (`sample_id`, `food_type`, `parameter`, `value`, `unit`, `limit`). Any verdict keys are stripped by schema validation. Safety verdicts (`SAFE`, `UNSAFE`, `INVALID`, `INDETERMINATE`) come exclusively from deterministic limit checks after unit normalization.
- **Stack:**
  - **Backend:** FastAPI, SQLAlchemy (PostgreSQL primary via `DATABASE_URL`, SQLite fallback for zero-config local execution & CI).
  - **ML & Explainability:** `scikit-learn` (`RandomForestClassifier`) split strictly by `sample_id` (`GroupShuffleSplit`, 0 overlap) + `shap.TreeExplainer` per-record and global explanations.
  - **Extraction:** Server-side Gemini / OpenAI Vision API (JSON schema) for certificate images + deterministic parser for `.pdf`, `.txt`, `.csv`, `.json` (5 MB max upload, extension-validated).
  - **Frontend:** React + TypeScript styled as a formal laboratory test certificate (white paper, dark ink, serif headings, tabular sans tables, red reserved exclusively for `UNSAFE` and green exclusively for `SAFE`).

---

## 3. Results (Observed on 5,000 Synthetic Rows)

### Verdict Impact by Error Type (Full 5,000-Row Synthetic Benchmark)
| Error Type | Injected | UNSAFE → SAFE Flips | SAFE → UNSAFE Flips | To Indeterminate | Caught by Rules | Caught Only by ML | Missed |
|---|---:|---:|---:|---:|---:|---:|---:|
| `missing_value` | 175 | 0 | 0 | 175 | 175 | 0 | 0 |
| `negative_value` | 175 | 13 | 0 | 0 | 175 | 0 | 0 |
| `duplicate` | 200 | 7 | 0 | 0 | 200 | 0 | 0 |
| `wrong_unit` | 250 | 14 | 0 | 0 | 177 | 73 | 0 |
| `decimal_shift` | 301 | 25 | 52 | 0 | 1 | 292 | 8 |
| **Total** | **1,101** | **59** | **52** | **175** | **728** | **365** | **8** |

- **Key Finding:** Deterministic rules caught `0 / 25` silent `UNSAFE → SAFE` flips caused by `decimal_shift`, whereas the ML anomaly model caught `23 / 25` of them using within-sample peer contaminant correlations and food-parameter log-ratio distributions.

### Held-Out Evaluation (`GroupShuffleSplit` by `sample_id`, 300 unseen samples / 1,241 rows, 0 sample overlap)
| Configuration | Precision | Recall | F1 | TP / FP / FN | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Rules-Only Baseline (all test rows) | 0.8048 | 0.6101 | 0.6940 | 169 / 41 / 108 | — |
| ML Model Alone (all test rows) | 0.9395 | 0.7292 | 0.8211 | 202 / 13 / 75 | 0.8534 |
| ML on Rule-Missed Rows Only (108 subtle errors) | 0.8966 | 0.9630 | 0.9286 | 104 / 12 / 4 | 0.9819 |
| Rules + ML Combined (all test rows) | 0.8374 | 0.9856 | 0.9055 | 273 / 53 / 4 | 0.8534 |

### Extraction Benchmark (24 Made-Up Certificates, 72 Parameter Records)
- Evaluated across 24 synthetic text/PDF-style certificates with missing readings, negative signs, wrong units, and `0.1x` shifts:
  - `sample_id`: 100.0%, `food_type`: 100.0%, `parameter`: 100.0%, `value`: 100.0%, `unit`: 100.0%, `limit`: 100.0%.
  - Note: Vision API accuracy on real scanned images depends on the external LLM provider (`GEMINI_API_KEY` or `OPENAI_API_KEY`) and image legibility.

---

## 4. Known Limits & Honesty Notes

1. **Synthetic Data:** Distributions, batch correlations, and error rates are synthetically generated; real laboratory LIMS exports may exhibit different error priors.
2. **Illustrative Thresholds:** While 7 food/contaminant thresholds cite FSSAI 2011 Reg. 2.1/2.2 (`Total Aflatoxins` in Spices, `Cadmium` in Turmeric, `Aflatoxin M1` in Milk, `Patulin` in Apple Juice, `Ochratoxin A` in Wheat, `Total Mercury` in Marine Fish), the remaining paired parameter limits are marked `illustrative` so multi-parameter sample context can be modeled without fabricating citations.
3. **Single-Parameter Samples:** When a sample has only one parameter tested, `sample_peer_diff` has no peer baseline, reducing ML sensitivity on subtle `0.1x` decimal shifts.
4. **Vision API Dependency:** Image uploads (`.png`/`.jpg`/`.webp`) require `GEMINI_API_KEY` or `OPENAI_API_KEY` configured on the server; `.txt`, `.pdf`, `.csv`, and `.json` reports extract locally without external API calls.

---

## 5. How to Run

### Option A: Local Run (Single Deployed FastAPI + Built React App)
```bash
pip install -r requirements.txt
cd frontend && npm install && npm run build && cd ..
python app.py
# Open http://127.0.0.1:8000
```

### Option B: Docker + PostgreSQL
```bash
docker compose up --build
# Open http://127.0.0.1:8000
```

### Run Tests
```bash
pytest -v
cd frontend && npm run typecheck && npm run build
```

---

## 6. Repository Structure
- `src/`: `config.py`, `data_gen.py`, `rules.py`, `model.py`, `impact.py`, `extractor.py`, `database.py`, `api.py`
- `frontend/`: React + TypeScript + Vite Lab Certificate UI
- `tests/`: `test_data_and_rules.py`, `test_model_and_impact.py`, `test_api_and_workflow.py`, `test_extraction_benchmark.py`
- `data/`: `fssai_limits.json`, `synthetic_food_lab_5000.csv`, `sample_upload_valid.csv`, `synthetic_reports_benchmark.json`
- `app.py`: ASGI server entrypoint
- `Dockerfile`, `docker-compose.yml`, `.github/workflows/ci.yml`

---

## 7. Team Roles & AI Tools Used
- **Team Roles (Template for Submission):**
  - Data Engineering & Regulatory Mapping: synthetic dataset, FSSAI 2011 citations, error injector
  - Rules & ML Modeling: deterministic verdict engine, `GroupShuffleSplit` model, SHAP explanations
  - Full-Stack & DevOps: FastAPI backend, PostgreSQL audit log, React certificate UI, Docker & CI
- **AI Tools Used:** Built with Google Antigravity (Gemini 4 Hydrogen) for scaffolding, test generation, and verification; all regulatory limit citations were web-verified and every metric and test result was executed locally.
