# FinGuard Eval — Governable Financial ML/DL & Responsible AI Evaluation Pipeline

**FinGuard Eval** is an end-to-end, reproducible Python ML engineering and research system built for **regulated financial domain tasks**. It combines structured credit-risk modeling (classical ML + PyTorch Deep Learning + post-hoc probability calibration) with an automated **Responsible AI & Model Risk Management (SR 11-7 inspired)** evaluation suite—including subgroup slicing, demographic fairness, out-of-time drift (PSI), and a **composable explanation faithfulness verifier** that catches hallucinated figures or prohibited demographic rationales in LLM/agent explanations.

---

## End-to-End Video Walkthrough (98s Narrated HD Demo)

[![FinGuard Eval End-to-End Walkthrough](docs/walkthrough_preview.png)](docs/finguard_eval_walkthrough.mp4)

> **[Watch / Download `docs/finguard_eval_walkthrough.mp4`](docs/finguard_eval_walkthrough.mp4)** (`1280×720` HD, narrated 98s demo built from live experiment metrics, reliability curves, PSI drift charts, and real FastAPI scoring & faithfulness guardrail outputs).

---

## Mapping to Regulated Financial AI & Domyn's Problem Space

| Engineering Priority | Implemented in FinGuard Eval |
| :--- | :--- |
| **ML & Deep Learning Modeling** | Unified interface comparing `LogisticRegression`, `HistGradientBoostingClassifier`, and a custom **PyTorch `TabularMLPModel`** (BatchNorm, SiLU, Dropout, early stopping, Gradient×Input attribution). |
| **Financial & Structured Data** | Deterministic multi-quarter credit-risk dataset with Pydantic schema validation, domain financial ratios, macro interest-rate drift, and **leakage-safe temporal train/val/test splits**. Protected attributes (`age_band`, `region`) are strictly excluded from model features and reserved for auditing. |
| **Experimentation & Analysis** | Config-driven YAML experiments (`configs/baseline_experiment.yaml`, `configs/calibration_ablation.yaml`), deterministic seeds, JSONL run registry, CSV/Markdown leaderboards, and subgroup slice error analysis. |
| **Responsible AI & Governance** | Credit-risk validation metrics (**ROC-AUC, PR-AUC, KS Statistic, Brier Score, ECE**), Platt/Isotonic/Temperature probability calibration, **Fairness** (Demographic Parity, Equal Opportunity, Disparate Impact), **Out-of-Time Drift (PSI)**, and automated pass/fail policy gates. |
| **Composable AI Faithfulness** | Generates risk explanations (100% offline deterministic mode by default, or optional OpenAI-compatible LLM adapter via `.env`) and runs a deterministic verifier ensuring every probability, risk tier, and quantitative driver matches structured model output with zero prohibited demographic rationales. |
| **Scalable ML Pipeline** | Modular Python package (`src/finguard`), **FastAPI** inference & auditing service, **Typer/Rich CLI**, **Streamlit** Responsible AI dashboard, `pytest` suite, `Dockerfile`, `docker-compose.yml`, and GitHub Actions CI. |

---

## Architecture

```text
finguard-eval/
├── configs/
│   ├── baseline_experiment.yaml        # LogisticRegression vs HistGB vs PyTorch TabularMLP
│   └── calibration_ablation.yaml       # Ablation: uncalibrated vs Platt & temperature calibration
├── src/finguard/
│   ├── config.py                       # Pydantic runtime settings (.env) + YAML experiment schemas
│   ├── data/
│   │   ├── schemas.py                  # Pydantic financial record contracts & data quality gate
│   │   ├── generator.py                # Deterministic 12-quarter financial credit-risk generator
│   │   └── preprocessing.py            # Leakage-safe temporal split + fit-on-train ColumnTransformer
│   ├── models/
│   │   ├── base.py                     # Common BaseFinancialModel interface
│   │   ├── classical.py                # LogisticRegression & HistGradientBoostingClassifier
│   │   ├── neural.py                   # PyTorch TabularMLPModel with early stopping & saliency
│   │   └── calibration.py              # Platt (sigmoid), Isotonic, and Temperature calibration
│   ├── evaluation/
│   │   ├── metrics.py                  # ROC-AUC, PR-AUC, KS Statistic, Brier, LogLoss, ECE
│   │   ├── slicing.py                  # Cohort/subgroup slice diagnostics
│   │   ├── governance.py               # Fairness, Population Stability Index (PSI), policy gates
│   │   └── faithfulness.py             # Composable explanation generator & hallucination auditor
│   ├── pipelines/
│   │   ├── runner.py                   # Reproducible ExperimentRunner & artifact serializer
│   │   └── registry.py                 # Lightweight append-only JSONL run registry
│   ├── api/                            # FastAPI service (/health, /score, /experiments, /audit/explanation)
│   ├── ui/dashboard.py                 # Streamlit interactive Responsible AI dashboard
│   └── cli.py                          # CLI (`finguard run`, `finguard runs`, `finguard serve`)
├── scripts/run_demo.py                 # One-command reproducible end-to-end demo
├── tests/                              # Unit + integration tests (data, models, governance, API)
├── Dockerfile & docker-compose.yml
└── .github/workflows/ci.yml            # Ruff lint + Pytest coverage + pipeline smoke test
```

---

## Quickstart (100% Local, Zero API Keys Required)

### 1. Clone & Setup Environment
```bash
git clone https://github.com/Pranavee-GP/FinGaurd-Eval-Financial-ML-and-Responsible-AI-Pipeline.git
cd FinGaurd-Eval-Financial-ML-and-Responsible-AI-Pipeline

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env
```

### 2. Run the Reproducible Baseline Experiment & Responsible AI Audit
```bash
finguard run --config configs/baseline_experiment.yaml
```
Or run the calibration ablation study:
```bash
finguard run --config configs/calibration_ablation.yaml
```
Inspect recorded runs:
```bash
finguard runs
```
Or run the standalone demo script (includes hallucinated explanation detection):
```bash
python scripts/run_demo.py
```

### 3. Launch the FastAPI Service
```bash
finguard serve --host 127.0.0.1 --port 8000
```
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

Example live governed scoring request:
```bash
curl -X POST http://127.0.0.1:8000/api/v1/score \
  -H "Content-Type: application/json" \
  -d '{
    "annual_income": 78000,
    "loan_amount": 30000,
    "debt_to_income": 0.46,
    "credit_score": 620,
    "credit_utilization": 0.65,
    "delinquencies_24m": 1,
    "inquiries_6m": 2,
    "account_age_months": 60,
    "savings_balance": 6500,
    "macro_rate_index": 4.9,
    "loan_purpose": "working_capital",
    "employment_status": "full_time"
  }'
```

### 4. Launch the Streamlit Responsible AI Dashboard
```bash
streamlit run src/finguard/ui/dashboard.py
```

### 5. Run Automated Tests & Linting
```bash
pytest --cov=finguard --cov-report=term-missing
ruff check src tests scripts
```

### 6. Run with Docker Compose
```bash
docker compose up --build
```
- API: `http://localhost:8000/docs`
- Streamlit UI: `http://localhost:8501`

---

## Optional LLM Adapter Configuration
By default, `FINGUARD_LLM_PROVIDER=offline` runs deterministic grounded explanations with zero external network calls or keys. To test a live LLM against the **Explanation Faithfulness Verifier**, set in `.env`:
```env
FINGUARD_LLM_PROVIDER=openai_compatible
FINGUARD_LLM_API_KEY=your_key_here
FINGUARD_LLM_BASE_URL=https://api.openai.com/v1
FINGUARD_LLM_MODEL=gpt-4o-mini
```
Every generated explanation is automatically checked by `audit_explanation_faithfulness()` before returning to callers.

---

## Verified Baseline Benchmark Results (`configs/baseline_experiment.yaml`, seed=42)

| Model | Calibration | Test ROC-AUC | KS Stat | Test ECE | Governance Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `logistic_regression` | Platt (`sigmoid`) | **0.8183** | **0.5100** | 0.0393 | `REVIEW_REQUIRED` (6/7 — flags macro drift PSI) |
| `hist_gradient_boosting` | Platt (`sigmoid`) | 0.7910 | 0.4525 | **0.0331** | `REVIEW_REQUIRED` (6/7 — flags macro drift PSI) |
| `pytorch_tabular_mlp` | `temperature` | 0.8142 | 0.4917 | 0.1831 | `FAIL` (3/7 — ECE gate failed) |

> **Research Finding:** Under class-imbalance `pos_weight` BCE training, `pytorch_tabular_mlp` achieves strong discrimination (`ROC-AUC = 0.8142`, near the linear baseline), but 1-parameter temperature scaling (`logit / T`) cannot correct the prior log-odds intercept shift induced by `pos_weight`, causing elevated calibration error (`ECE = 0.1831`). Switching the MLP to 2-parameter Platt (`sigmoid`) calibration resolves the intercept shift—demonstrating why regulated financial AI requires calibration gates alongside ROC-AUC.

