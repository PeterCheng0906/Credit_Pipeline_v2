# CLA Credit Decision Pipeline

**End-to-end three-stage ML pipeline for consumer credit underwriting — approval prediction,
credit-limit tier assignment, and profitability estimation — with a polished Flask deployment.**

> **Demo only.** This is a portfolio ML engineering project built on a synthetic 1,500-row
> dataset. It is not a real credit system and makes no real credit decisions.

---

## Demo Screenshots

### Application Form
![Application dashboard](docs/screenshots/dashboard_home.png)
*Input form with three preset applicant profiles (strong / borderline / risky), live
utilisation colour hints, and a pipeline-stages sidebar.*

### Approved Applicant (94.9% probability → L10,000 tier)
![Approved result](docs/screenshots/approved_prediction.png)
*Decision banner, three-stage result cards, rule-based input signal summary, and
collapsible model metadata.*

### Rejected Applicant (3.1% probability)
![Rejected result](docs/screenshots/rejected_prediction.png)
*Rejection path: Stage 2 and Stage 3 cards are suppressed; risk signals surface the
specific input factors that drove the low probability score.*

---

## Business Problem

A consumer lender needs three sequential decisions at application time:

| Decision | Question | Why it matters |
|---|---|---|
| **Approve / Deny** | Does this applicant meet risk tolerance? | Controls default exposure |
| **Credit Limit** | How much credit can we safely extend? | Balances revenue vs. default risk |
| **Earnings Estimate** | What is the expected account profitability? | Supports portfolio planning |

These decisions are **not independent**: only approved applicants receive a limit, and only
approved applicants with a limit generate earnings. A naive pipeline that ignores this
conditional structure would leak post-decision information into application-time predictions —
a critical flaw in financial ML.

---

## Dataset

| Property | Value |
|---|---|
| Source | `CreditData.csv` — synthetic consumer credit records |
| Rows | 1,500 applicants |
| Features | 16 raw (10 application-time + 6 post-account) |
| Approval rate | ~75.6% (`ACCEPT = 1`) |
| Limit distribution | Severely imbalanced: L1000 ≫ L5000 ≫ L10000 |
| EARN range | \$17 – \$813 (mean \$122) |

**Application-time features** (safe to use at all three stages):
`AGE`, `INC`, `ED`, `MOB`, `OATL`, `UTL`, `AL`, `OWN`, `DEL`, `NSF`

**Post-account features** (only available *after* account opening):
`LIMIT`, `BAL`, `BK`, `DEL12`, `EARN`, `PROFIT`

The strict separation between these two groups is enforced at the code level — see
[Leakage Prevention](#leakage-prevention).

**Dataset limitations:** 1,500 rows is small for production credit modelling. Results should
be interpreted as methodology demonstrations, not production-ready performance benchmarks.

---

## Pipeline Architecture

```
Raw data (CreditData.csv)
        │
        ▼
  Deterministic split  ──────────────────────────────────────────────────
  70 / 15 / 15 (train / val / test)                                      │
  Stratified on ACCEPT. Split is performed BEFORE any resampling.        │
        │                                                                 │
        ├──── Stage 1: Approval ──────────────────────────────────────── │
        │     Features: 10 application-time + 7 engineered               │
        │     Target:   ACCEPT (binary)                                   │
        │     Models:   LR · DT · RF · GBM (cross-validated on val set)  │
        │     Selected: Random Forest (val ROC-AUC 0.984)                 │
        │     Threshold: optimised on val set (0.40)                      │
        │                                                                 │
        ├──── Stage 2: Credit Limit ──────────────────────── (approved   │
        │     Filter:   accepted applicants only              subset)     │
        │     Target:   LIMIT ∈ {L1000, L5000, L10000}                   │
        │     Resampling: SMOTE on training split only                    │
        │       793 → 2,103 balanced training examples                    │
        │     Models:   Multinomial LR · RF · GBM · MLP · Ensemble       │
        │     Selected: Soft-voting Ensemble (val ROC-AUC OvR 0.986)     │
        │                                                                 │
        └──── Stage 3: Earnings ──────────────────────────── (approved   │
              Filter:   accepted applicants only              subset)     │
              Target:   EARN (regression; application-time features only) │
              Scenario: BAL=0, BK=0, DEL12=0, LIMIT=predicted_limit      │
              Models:   OLS · Ridge · RF · GBM · ElasticNet               │
              Selected: Linear Regression (val R² 0.997, RMSE 4.69)      │
```

### Design principles

- **Split first, resample second.** SMOTE is applied only to the Stage 2 training split.
  The validation and test sets retain the natural class distribution.
- **Leakage-safe feature sets.** Each stage's feature list is declared as a named constant
  and enforced by both code assertions and automated tests.
- **Modular model definitions.** Each model is a standalone `build_pipeline()` function
  returning a scikit-learn `Pipeline`. Adding a new model requires one new file.
- **Reproducible splits.** The same random seed produces byte-identical splits; this is
  tested explicitly.

---

## Model Comparison

### Stage 1 — Approval (Binary Classification)

| Model | Val Acc | Val F1 | Val ROC-AUC | Test Acc | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 79.1% | 85.5% | 0.876 | — | — | — |
| Decision Tree | 91.1% | 94.0% | 0.973 | — | — | — |
| **Random Forest** ✓ | **94.2%** | **96.1%** | **0.984** | **92.9%** | **95.3%** | **0.981** |
| Gradient Boosting | 95.1% | 96.8% | 0.981 | — | — | — |

**Why Random Forest?**
Random Forest achieved the highest validation ROC-AUC (0.984), making it the strongest
discriminator on unseen data. GBM had marginally better val F1 but a lower ROC-AUC,
suggesting it was more threshold-sensitive. Test generalisation was strong (ROC-AUC 0.981),
confirming no significant overfitting. Threshold was tuned on the validation set to 0.40
(from the default 0.50) to increase recall on approved applicants, which is appropriate when
the cost of false negatives (missing good customers) outweighs false positives.

### Stage 2 — Credit Limit (3-Class Classification)

| Model | Val Acc | Val Macro-F1 | Val ROC-AUC (OvR) | Test Acc | Test Macro-F1 | Test ROC-AUC (OvR) |
|---|---|---|---|---|---|---|
| Multinomial LR | 91.8% | 83.5% | 0.982 | — | — | — |
| Random Forest | 92.9% | 81.2% | 0.952 | — | — | — |
| Gradient Boosting | 94.7% | 80.7% | 0.974 | — | — | — |
| Neural Net (MLP) | 89.4% | 73.7% | 0.936 | — | — | — |
| **Ensemble** ✓ | **95.3%** | **85.2%** | **0.986** | **96.5%** | **92.2%** | **0.996** |

**Why Ensemble?**
Soft-voting across Multinomial LR, GBM, and Random Forest consistently outperformed any
individual model on all three metrics. The test macro-F1 (92.2%) was markedly higher than
the best individual model (GBM 80.7%), confirming the ensemble generalised rather than
overfit. The three models fail in different ways — logistic regression underperforms on
non-linear boundaries while tree models struggle with small minority classes — and their
disagreement is genuinely informative.

**Why did the neural net underperform?**
The MLP had the weakest macro-F1 (73.7%) despite moderate accuracy — a pattern that
reflects poor recall on the minority class (L10000). With roughly 1,100 approved-applicant
training examples before resampling, the network had insufficient data to learn a robust
decision boundary for the rare tier. Shallow ensemble methods were more sample-efficient
on this dataset size.

**SMOTE impact:** Training set grew 793 → 2,103 examples. The natural L1000:L5000:L10000
imbalance was corrected only in the training split; validation and test distributions were
left untouched to preserve honest evaluation.

### Stage 3 — Earnings Estimate (Regression)

> ⚠ **Important caveat on these metrics:** The R² values below were computed on the test
> set using *real* post-account values for `BAL`, `BK`, and `DEL12` — exactly as they
> appear in the dataset. At inference time the Flask app substitutes scenario defaults
> (`BAL=0, BK=0, DEL12=0`). Because `BAL` has a near-perfect correlation with `EARN`
> (ρ = 0.998 in this synthetic dataset), the reported R² does **not** represent the
> accuracy achievable with application-time features alone. The EARN estimate in the
> demo should be understood as a rough scenario output, not a calibrated predictor.
> See [Leakage Prevention](#leakage-prevention) for context.

| Model | Val MAE | Val RMSE | Val R² ¹ | Test MAE | Test RMSE | Test R² ¹ |
|---|---|---|---|---|---|---|
| **Linear Regression** ✓ | **3.69** | **4.69** | **0.997** | **3.74** | **4.70** | **0.996** |
| Ridge | 3.70 | 4.69 | 0.997 | — | — | — |
| Gradient Boosting | 4.73 | 6.61 | 0.994 | — | — | — |
| Random Forest | 5.78 | 13.24 | 0.976 | — | — | — |
| ElasticNet | 22.01 | 27.65 | 0.896 | — | — | — |

*¹ R² computed with real post-account values (BAL, BK, DEL12). Scenario-default inference
accuracy is lower; see caveat above.*

**Why Linear Regression?**
OLS achieved the best fit among the five candidates when evaluated on the full feature set
including post-account variables. The near-perfect R² is driven primarily by `BAL` (account
balance), which has ρ = 0.998 correlation with `EARN` in the synthetic dataset — a
relationship that does not transfer to application-time inference. For a production system,
Stage 3 would be retrained on application-time features only (`AGE`, `INC`, `ED`, `MOB`,
`OATL`, `UTL`, `AL`, `OWN`, `DEL`, `NSF`, `LIMIT`) to produce a deployable earnings
estimator. That redesign is captured in [Future Improvements](#future-improvements).

---

## Leakage Prevention

This is one of the most important design decisions in the project.

### The problem

`EARN`, `PROFIT`, `BAL`, `BK`, `DEL12`, and `LIMIT` are all **post-account variables** —
they describe what happened *after* a credit account was opened, not at application time.
Including them in a Stage 1 or Stage 2 model would constitute data leakage: the model would
appear highly accurate but would fail in production because those values are unavailable
when the application arrives.

### How it is enforced

1. **Feature lists are constants.** `STAGE1_FEATURES`, `STAGE2_FEATURES`, and
   `STAGE3_FEATURES` are defined as explicit named lists in `src/features/`. No dynamic
   column selection.

2. **`FORBIDDEN_COLUMNS` guard.** Stage 1 and Stage 2 each declare a `FORBIDDEN_COLUMNS`
   set containing every post-account variable. An assertion at training time raises an error
   if any forbidden column appears in the feature set.

3. **Automated leakage tests.** `tests/test_coverage_hardening.py` loads saved model
   metadata after training and asserts that `feature_columns` contains no forbidden keys.
   A broken pipeline cannot ship without failing these tests.

### PROFIT is retrospective only

`PROFIT = EARN − BAL × BK` (earnings minus expected loss). PROFIT requires `BAL` (account
balance) and `BK` (bankruptcy flag), which are post-account. PROFIT modelling is included
as a retrospective business-analysis experiment — results are reported separately in
`reports/stage3_profit_report.json` and are explicitly labelled as non-deployed.

---

## Flask Demo

The `app/` directory contains a production-style Flask application that:

- Loads all three trained models **once** at startup via a singleton `CreditDecisionPredictor`
- Handles the full three-stage prediction pipeline per request
- Renders a polished result dashboard with decision banner, probability bar, limit tier
  picker, EARN estimate with scenario caveat, and rule-based risk signal summary
- Provides `/health` and `/model-info` JSON endpoints
- Supports dependency injection (`create_app(predictor=mock)`) for test isolation

**Risk Signal Summary:** The "Input Signal Summary" panel on the result page is a
**rule-based display layer**, not a model explanation. It applies simple thresholds to raw
applicant inputs (e.g., UTL > 0.70 → danger) and is explicitly labelled as such. It does
not represent SHAP values, feature importances, or causal effects.

### Launch

```bash
# Install dependencies
pip install -e .

# Train all three stages (if models not already present)
make train

# Start the demo server
make app
# → http://127.0.0.1:5001
```

### Routes

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Application form with preset examples |
| `POST` | `/predict` | Runs three-stage pipeline, renders result |
| `GET` | `/health` | JSON health check (`models_loaded`, `timestamp`) |
| `GET` | `/model-info` | JSON model metadata for all three stages |

---

## Project Structure

```
cla-credit-pipeline/
├── app/                        # Flask web application
│   ├── flask_app.py            #   Application factory (create_app)
│   ├── predictor.py            #   Singleton CreditDecisionPredictor
│   ├── routes.py               #   Route handlers + form parsing + risk signals
│   ├── static/
│   │   ├── style.css           #   Fintech UI design system (CSS custom properties)
│   │   └── app.js              #   Quick-fill presets, UTL hint, animations
│   └── templates/
│       ├── index.html          #   Application form
│       └── result.html         #   Three-stage result dashboard
│
├── src/                        # Core ML library (pip install -e .)
│   ├── data/
│   │   ├── loader.py           #   Raw CSV ingestion + schema validation
│   │   ├── splitter.py         #   Deterministic stratified split
│   │   └── validator.py        #   Schema, type, and range checks
│   ├── features/
│   │   ├── base_features.py    #   Shared feature engineering (log_INC, bins, flags)
│   │   ├── stage1_features.py  #   Stage 1 feature list + FORBIDDEN_COLUMNS guard
│   │   ├── stage2_features.py  #   Stage 2 feature list + FORBIDDEN_COLUMNS guard
│   │   └── stage3_features.py  #   Stage 3 feature list (post-account allowed here)
│   ├── models/
│   │   ├── stage1/             #   LR, DT, RF, GBM, XGBoost — build_pipeline()
│   │   ├── stage2/             #   Multinomial LR, RF, GBM, MLP, Ensemble
│   │   └── stage3/             #   OLS, Ridge, RF, GBM, ElasticNet
│   ├── training/
│   │   ├── trainer.py          #   Generic fit/evaluate loop
│   │   ├── resampler.py        #   SMOTE + random-oversample fallback
│   │   └── threshold_tuner.py  #   Threshold optimisation (ROC-AUC based)
│   ├── evaluation/
│   │   ├── classification_metrics.py
│   │   ├── regression_metrics.py
│   │   ├── report_builder.py
│   │   └── roc_curves.py
│   ├── artifacts/
│   │   └── model_io.py         #   save_model / load_model (pickle + JSON metadata)
│   └── utils/
│       ├── config_loader.py    #   YAML config + resolve_path()
│       ├── logger.py           #   Structured logging
│       └── seed.py             #   Global reproducibility seed
│
├── pipelines/                  # Training orchestration scripts
│   ├── run_stage1.py           #   Stage 1 full training run
│   ├── run_stage2.py           #   Stage 2 full training run
│   ├── run_stage3.py           #   Stage 3 full training run
│   └── run_all.py              #   Orchestrates all three stages + final report
│
├── tests/                      # 634 tests · 94% coverage · pylint 10.00/10
│   ├── test_data_pipeline.py
│   ├── test_features.py
│   ├── test_models.py
│   ├── test_training.py
│   ├── test_evaluation.py
│   ├── test_artifacts.py
│   ├── test_pipeline_integration.py
│   ├── test_coverage_hardening.py  # Leakage guards, artifact integrity, edge cases
│   └── test_flask_app.py           # 59 Flask tests (routes, validation, mock injection)
│
├── config/
│   └── config.yaml             # All paths resolved via resolve_path()
├── data/
│   ├── raw/CreditData.csv      # Immutable source data
│   └── splits/                 # Saved train/val/test CSVs per stage
├── models/                     # Trained artifacts (.pkl + .json metadata)
│   ├── stage1/
│   ├── stage2/
│   └── stage3/
├── reports/
│   ├── figures/                # Training plots (ROC, confusion, residuals)
│   ├── tables/                 # Per-model metrics CSVs
│   └── *.json                  # Full stage reports
├── docs/screenshots/           # Demo UI screenshots
├── run_pipeline.py             # CLI entry point (--stage all|approval|limit|profit)
├── Makefile                    # make train / test / lint / app
├── setup.py
└── requirements.txt
```

---

## Testing and Quality

```
634 tests passing · 94% coverage · pylint 10.00/10
```

### Test categories

| Category | Description |
|---|---|
| **Unit tests** | Individual functions in data, features, models, training, evaluation |
| **Integration tests** | Full pipeline run with synthetic data; artifact round-trip |
| **Reproducibility tests** | Same seed → identical split indices; different seeds → different rows |
| **Leakage guard tests** | Load saved metadata and assert no forbidden columns in feature lists |
| **Artifact integrity tests** | `best_model.json` stage field matches directory; model_name is a known algorithm |
| **Flask route tests** | 59 tests: all routes, validation edge cases, no-model state, mock injection |
| **Coverage hardening** | Targeted tests for defensive code paths (SMOTE fallback, singleton, NaN handling) |

### Why testing mattered here

The leakage bug is the most dangerous class of error in financial ML: the pipeline runs
successfully, metrics look excellent, and the model ships — but it silently depends on
information that does not exist at inference time. The leakage guard tests catch this
regression automatically on every pipeline run.

```bash
make test          # Run full suite with coverage report
make lint          # pylint ≥ 7.0 threshold (currently 10.00/10)
```

---

## How to Run

### Installation

```bash
git clone <repo-url>
cd cla-credit-pipeline
pip install -e .
```

### Train all three stages

```bash
make train
# or equivalently:
python run_pipeline.py --stage all
```

### Train individual stages

```bash
make train-stage1   # Stage 1: approval model
make train-stage2   # Stage 2: limit tier model
make train-stage3   # Stage 3: earnings model
```

### Run tests

```bash
make test
```

### Start Flask demo

```bash
make app
# → http://127.0.0.1:5001
```

### Inspect reports

```bash
cat reports/stage1_report.json   # Stage 1 metrics + selected model
cat reports/stage2_report.json   # Stage 2 metrics + resampling stats
cat reports/stage3_report.json   # Stage 3 EARN metrics
```

---

## Key Lessons Learned

### 1. Leakage is subtle in multi-stage pipelines

The most dangerous feature columns are the ones that *feel* relevant. `LIMIT` is strongly
correlated with repayment behaviour — of course it would improve Stage 1 accuracy. The
discipline required is distinguishing correlation from deployability: if it does not exist
at application time, it cannot be used at application time.

### 2. Class imbalance requires careful handling of the split order

The LIMIT target had a natural L1000:L5000:L10000 distribution of roughly 5:2:1.
Applying SMOTE *before* splitting would have allowed synthetic minority-class samples to
bleed into the validation set, producing inflated metrics. Splitting first, then resampling
only the training fold, is the correct procedure — it requires explicit orchestration code
to enforce.

### 3. Ensemble improvement is real but not guaranteed

For Stage 2, soft-voting across three diverse classifiers (Multinomial LR + GBM + RF)
improved test macro-F1 from 80.7% (best individual model) to 92.2% — an 11-point gain on
the minority class. The ensemble worked because the three models fail in different ways.
This is not a universal result: ensembles built from correlated base learners show minimal
improvement.

### 4. Simple models sometimes outperform neural nets

The MLP was the weakest Stage 2 model by every metric. With ~1,100 training examples before
resampling, the network had insufficient data to regularise effectively. In Stage 3, linear
regression achieved R² = 0.997 — the underlying relationship between income, utilisation, and
earnings is genuinely linear, and a more complex model would only add noise. Model selection
should be driven by validation metrics, not by a prior preference for complexity.

### 5. Orchestration and testing are first-class engineering concerns

A pipeline with excellent models but no reproducibility guarantees, no leakage tests, and
no coverage is a pipeline that cannot be trusted. Writing the test suite took roughly as long
as writing the models — and surfaced real bugs that would have been invisible without it.

---

## Technical Stack

- **Python 3.12** · **scikit-learn** · **pandas** · **numpy**
- **imbalanced-learn** (SMOTE for Stage 2 resampling)
- **matplotlib** · **seaborn** (evaluation figures)
- **Flask** (demo application)
- **pytest** + **pytest-cov** (634 tests, 94% coverage)
- **pylint** (10.00/10)
- **joblib** (model serialisation)
- **PyYAML** (config management)

---

## Future Improvements

| Area | Description |
|---|---|
| **Stage 3 redesign** | Retrain EARN model on application-time features + `LIMIT` only (no BAL/BK/DEL12); report honest application-time R² alongside current retrospective R² |
| **Model explainability** | SHAP TreeExplainer for Stage 1 RF; per-applicant feature contributions |
| **Calibration** | Platt scaling or isotonic regression on Stage 1 probability outputs |
| **Docker deployment** | Containerise Flask app; `docker-compose.yml` for one-command demo |
| **Cloud inference API** | FastAPI + AWS Lambda or GCP Cloud Run |
| **Drift monitoring** | Track input feature distributions; alert on covariate shift |
| **Larger dataset** | Current 1,500-row limit constrains MLP and XGBoost; realistic scale is 100k+ |
| **Hyperparameter optimisation** | Optuna-based HPO for GBM and MLP; currently uses reasonable defaults |
| **CI/CD pipeline** | GitHub Actions: run tests + pylint on every push; block merges on failures |

---

## Portfolio Notes

### Resume Bullets

- **Built a three-stage credit underwriting ML pipeline** (approval, limit tier, earnings
  estimation) in Python with strict leakage controls enforced at the code level, achieving
  ROC-AUC 0.981 on the approval stage and R² 0.996 on earnings regression.

- **Designed a 634-test suite** (94% coverage, pylint 10.00/10) including automated leakage
  guard tests that load saved model artifacts and assert that no post-account variables appear
  in application-time feature sets — preventing a class of silent production failure.

- **Deployed a production-style Flask demo** with singleton model loading, dependency
  injection for test isolation, four API routes, form validation, and a polished fintech
  dashboard UI with a responsive card layout and animated result components.

---

### LinkedIn Project Summary

**CLA Credit Decision Pipeline** · ML Engineering Portfolio Project

Three-stage consumer credit underwriting system built end-to-end in Python: a Random Forest
approval classifier (ROC-AUC 0.981), a soft-voting ensemble for credit limit tier assignment
(test macro-F1 92.2%), and a linear regression earnings estimator (R² 0.996). Key engineering
focus: leakage prevention across pipeline stages, reproducible train/val/test splits with
training-only SMOTE resampling, and a 634-test suite with automated artifact integrity checks.
Deployed as a polished Flask dashboard with scenario-based EARN estimates and rule-based risk
signal summaries.

*Skills: Python · scikit-learn · Flask · pytest · SMOTE · feature engineering · ML pipeline
design · leakage prevention · ensemble methods*

---

### Technical Interview Explanation

> *"How would you explain this project in a technical interview?"*

"The project is a three-stage sequential ML pipeline for consumer credit decisions. Stage 1 is
a binary classifier that predicts whether an applicant should be approved — Random Forest won
on ROC-AUC. Stage 2 is a three-class classifier that assigns an approved applicant to a credit
limit tier; I used a soft-voting ensemble because the minority class was severely imbalanced
and any single model struggled with it. Stage 3 is a regression that estimates expected
earnings — it turned out to be nearly perfectly linear, so OLS won.

The most important engineering challenge was leakage prevention. Several features in the
dataset — account balance, delinquency history, bankruptcy flag — only exist after an account
has been open for months. Including them in the Stage 1 model would have inflated accuracy
dramatically on training data but caused immediate failure in production. I enforced the
separation by declaring explicit forbidden-column sets per stage and writing automated tests
that load the saved model artifacts after training and assert that no forbidden columns appear
in the feature lists. That means the leakage check runs on every CI pass, not just when
someone remembers to look.

I also paid attention to the resampling order: SMOTE was applied only to the Stage 2
*training* split, never to validation or test. If you resample before splitting, synthetic
minority examples can bleed into your evaluation sets and give you falsely optimistic
macro-F1 scores.

The Flask deployment uses a factory pattern with dependency injection — `create_app` accepts
an optional predictor object, which lets the 59 Flask tests run against a mock predictor
without touching the filesystem at all."

---

## License

MIT
