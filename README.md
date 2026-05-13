# Credit Risk & Loan Pricing Engine

An end-to-end credit risk analytics system that predicts borrower probability of default (PD), calculates expected loss, recommends risk-adjusted loan pricing, and presents results in an interactive Streamlit dashboard.

Built as a portfolio project demonstrating skills relevant to **junior credit risk analyst**, **pricing analyst**, and **data scientist** roles in financial services.

---

## Business Problem

Banks and lenders face two related challenges when issuing loans:

1. **Credit risk assessment** — will this borrower repay?
2. **Loan pricing** — what interest rate compensates the bank for the risk it is taking on?

Getting either wrong is costly: underpricing risk leads to unexpected losses; overpricing drives good borrowers away. This project builds a data-driven system that addresses both problems using the same industry framework regulators expect under Basel II/III.

---

## Methodology

### Probability of Default (PD)

Two models are trained and compared on held-out test data:

| Model | Role |
|---|---|
| Logistic Regression | Interpretable baseline; coefficients are directly interpretable as log-odds |
| LightGBM | Gradient-boosted trees; captures non-linear interactions between features |

Both models are evaluated on **ROC-AUC** (discrimination), **precision**, **recall**, **F1**, and a **calibration curve** (reliability diagram). The best model's probabilities are calibrated using isotonic regression so the output is a genuine probability, not just a ranking.

### Expected Loss (EL)

```
EL = PD × LGD × EAD
```

| Term | Meaning | Default assumption |
|---|---|---|
| PD | Probability of Default | Model output |
| LGD | Loss Given Default | 45% (Basel II unsecured consumer) |
| EAD | Exposure at Default | Loan amount |

### Risk-Adjusted Pricing

```
rate = base_rate + funding_cost + EL_margin + risk_premium
```

| Component | Meaning |
|---|---|
| base_rate | Risk-free rate (e.g. central bank policy rate) |
| funding_cost | Cost of wholesale funding |
| EL_margin | Expected loss / loan_amount (makes the rate cover average losses) |
| risk_premium | Incremental spread for unexpected loss, tiered by risk band |

### Risk Bands & Decisions

| Band | PD Range | Decision |
|---|---|---|
| Low | < 5% | Approve |
| Medium | 5–15% | Approve |
| High | 15–30% | Review |
| Very High | > 30% | Reject |

---

## Feature Engineering

The following domain-meaningful features are derived from raw borrower data:

| Feature | Formula | Business Interpretation |
|---|---|---|
| `debt_to_income_ratio` | monthly_debt / monthly_income | Standard credit affordability metric |
| `loan_to_income_ratio` | loan_amount / annual_income | Loan sizing relative to income |
| `repayment_burden` | monthly_payment / monthly_income | Cash-flow stress of new loan |
| `prior_delinquency_flag` | num_delinquencies > 0 | Binary indicator of past default behaviour |
| `overdraft_frequency` | num_overdrafts / 12 | Monthly rate of cash-flow shortfalls |
| `income_stability_score` | employment_years / (employment_years + 1) | Tenure-based stability proxy (diminishing returns) |
| `credit_utilisation` | raw input | % of revolving credit limit in use |

---

## Project Structure

```
credit-risk-pricing-engine/
├── README.md
├── requirements.txt
├── data/
│   ├── sample_loans.csv          # 5,000-row synthetic dataset
│   └── generate_sample_data.py   # Script to regenerate sample data
├── notebooks/
│   └── model_exploration.ipynb   # EDA, model comparison, SHAP analysis
├── src/
│   ├── config.py                 # Financial constants & thresholds
│   ├── data_loader.py            # Load, validate, clean CSV
│   ├── feature_engineering.py   # Derived features + sklearn pipeline
│   ├── model_training.py        # Train LR + LightGBM, compare, save best
│   ├── pricing_engine.py        # EL, risk bands, rate recommendation, decision
│   ├── explainability.py        # Feature importance, SHAP, plain-English summaries
│   └── utils.py                 # Logging, model I/O helpers
├── app/
│   └── streamlit_app.py         # Interactive dashboard (4 tabs)
├── tests/
│   ├── test_feature_engineering.py
│   └── test_pricing_engine.py
└── outputs/                     # Generated at runtime
    ├── trained_model.pkl
    ├── model_metrics.json
    └── plots/
```

---

## Quick Start

### 1. Install dependencies

```bash
cd credit-risk-pricing-engine
pip install -r requirements.txt
```

### 2. Generate sample data (already included, re-run to regenerate)

```bash
python data/generate_sample_data.py
```

### 3. Train models

```bash
python -m src.model_training
# Or with your own data:
python -m src.model_training --data path/to/your_loans.csv
```

Expected output:
```
12:00:00 | INFO     | Loaded 5,000 rows × 13 cols from 'data/sample_loans.csv'
12:00:01 | INFO     | --- Cross-validation (5-fold, AUC) ---
12:00:03 | INFO     |   LogisticRegression    CV AUC = 0.7612
12:00:05 | INFO     |   LightGBM              CV AUC = 0.7891
12:00:05 | INFO     | Best model: LightGBM  (AUC=0.7934)
12:00:05 | INFO     | Model saved → outputs/trained_model.pkl
12:00:05 | INFO     | Metrics saved → outputs/model_metrics.json
```

### 4. Run the dashboard

```bash
streamlit run app/streamlit_app.py
```

Open http://localhost:8501 in your browser. Upload a CSV or use the bundled sample data.

### 5. Run tests

```bash
pytest tests/ -v
```

---

## Dashboard Tabs

| Tab | What you see |
|---|---|
| Portfolio View | KPI cards (avg PD, total EL, approval rate), risk band chart, decision breakdown, scored loan table |
| Model Insights | ROC curve, calibration curve, confusion matrix, feature importance |
| SHAP Explorer | Global SHAP summary beeswarm, applicant selector, waterfall plot, plain-English explanation |
| Export | Download full scored portfolio as CSV, column glossary |

The sidebar lets you adjust LGD, base rate, funding cost, and decision thresholds in real time.

---

## Input Data Format

Your CSV must contain these columns (additional columns are ignored):

| Column | Type | Description |
|---|---|---|
| `loan_amount` | float | Loan size in $ |
| `term_months` | int | 12/24/36/48/60 |
| `annual_income` | float | Annual income in $ |
| `employment_years` | int | Years in current employment |
| `home_ownership` | str | RENT / OWN / MORTGAGE |
| `loan_purpose` | str | debt_consolidation / credit_card / home_improvement / personal |
| `num_delinquencies` | int | Number of prior late payments |
| `num_credit_lines` | int | Total credit lines open |
| `num_overdrafts` | int | Overdraft events in last 12 months |
| `monthly_debt_payments` | float | Existing monthly debt obligations in $ |
| `credit_utilisation` | float | Revolving credit utilisation (0–1) |
| `default` | int | Target: 1 = default, 0 = repaid (omit for scoring-only runs) |

---

## Limitations & Future Improvements

- **Synthetic data**: the dataset is generated from a logistic function with known coefficients. Real-world data would have more complex, non-linear patterns.
- **LGD**: a constant 45% LGD is a simplifying assumption. Production models estimate LGD separately (e.g. using collateral values and recovery curves).
- **EAD**: using loan amount as EAD ignores amortisation and drawdown behaviour — relevant for revolving credit facilities.
- **Model monitoring**: no data drift detection or champion/challenger framework is implemented.
- **Fairness**: no protected attribute analysis (age, gender, race). A production system requires bias audits under the Equal Credit Opportunity Act (ECOA) or equivalent.
- **Regulatory compliance**: not intended for production use without proper validation, documentation, and regulatory sign-off.

**Potential extensions**: vintage analysis, survival models (time-to-default), Bayesian calibration, A/B testing framework for pricing experiments, automated retraining pipeline.

---

## Resume Bullet Points

- Built end-to-end credit risk pipeline in Python: feature engineering, dual-model training (Logistic Regression + LightGBM), and isotonic probability calibration — achieving ~0.79 ROC-AUC on held-out test data
- Implemented Basel-aligned expected loss framework (EL = PD × LGD × EAD) with risk-adjusted loan pricing engine outputting recommended interest rates and Approve/Review/Reject decisions
- Integrated SHAP explainability to generate borrower-level risk narratives, surfacing top-3 default drivers in plain language for non-technical stakeholders
- Deployed interactive Streamlit dashboard enabling portfolio upload, real-time scoring with adjustable financial assumptions, SHAP waterfall analysis per applicant, and CSV export
