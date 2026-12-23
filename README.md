# Credit Card Behaviour Score Prediction

Predicts whether a credit card customer will default next month, using six months of payment and billing behaviour. The project covers data cleaning, exploratory and financial analysis, credit-style feature engineering, class imbalance handling, a comparison of nine models, evaluation and SHAP explanations.

Built by **Aditya Chauhan** for the **Finance Club, IIT Roorkee** Open Project, Summer 2025.
[Notebook](notebooks/Credit_Card_Default_Prediction.ipynb) · [Project report](docs/Project_Report.pdf)

## Key results

Final model: **XGBoost** at a cutoff of 0.5. Scores are from the original project run, on a 20% validation split taken after SMOTE-ENN resampling.

| Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|
| 0.9389 | 0.9597 | 0.9234 | 0.9412 | 0.9304 | 0.9839 |

## How it works

```mermaid
flowchart LR
    A[Clean data] --> B[EDA and<br/>financial analysis]
    B --> C[Feature<br/>engineering]
    C --> D[Cap outliers]
    D --> E[SMOTE-ENN]
    E --> F[80/20 split]
    F --> G[Train 9 models]
    G --> H[Predict and<br/>explain with SHAP]
```

1. **Cleaning.** Removes 126 rows without an age (0.5%) and groups undefined marriage and education codes, leaving 25,121 customers.
2. **Analysis.** Studies how default relates to credit limit, age, payment status, bills and payments.
3. **Feature engineering.** Adds delay, utilization and credit score style features, then keeps 21 features using permutation importance and EDA.
4. **Outliers.** Caps values at Q1 − 1.5×IQR and Q3 + 1.5×IQR.
5. **Imbalance.** Only 19% of customers default, so SMOTE-ENN balances the data (10,312 default and 9,153 no default samples). The result is then split 80/20 into training and validation.
6. **Modelling.** Trains nine models and compares them mainly on recall and F2, because missing a defaulter costs more than a false alarm.
7. **Cutoff.** Uses the default probability cutoff of 0.5.
8. **Prediction.** Retrains on all customers and predicts 5,016 new ones ([output file](outputs/submission_23124001.csv)).

### Main engineered features

| Feature | Meaning |
|---|---|
| `DELINQ_COUNT` | Months with a late payment |
| `MAX_DELAY` | Longest delay in months |
| `MAX_CONSEC_DELAY` | Longest run of late months |
| `WEIGHTED_DELAY_SCORE` | Delay score giving recent months more weight |
| `PAYMENT_HISTORY_SCORE`, `DELINQUENCY_SCORE` | 0 to 1 scores, where 1 means no delays |
| `CREDIT_HISTORY_SCORE` | Weighted mix of the two scores above |
| `APPROX_FICO_SCORE` | FICO-style score from 300 to 850 (not a real FICO score) |

## Model comparison

On the resampled validation split, sorted by F2:

| Model | Accuracy | Precision | Recall | F1 | F2 | ROC-AUC |
|---|---|---|---|---|---|---|
| XGBoost (selected) | 0.9389 | 0.9597 | 0.9234 | 0.9412 | 0.9304 | 0.9839 |
| Gradient Boosting | 0.9360 | 0.9581 | 0.9195 | 0.9384 | 0.9270 | 0.9805 |
| Random Forest | 0.9183 | 0.9518 | 0.8909 | 0.9203 | 0.9024 | 0.9769 |
| AdaBoost | 0.8937 | 0.9120 | 0.8846 | 0.8981 | 0.8899 | 0.9536 |
| Decision Tree | 0.9001 | 0.9332 | 0.8739 | 0.9026 | 0.8852 | 0.9581 |
| MLP | 0.9042 | 0.9433 | 0.8715 | 0.9060 | 0.8850 | 0.9615 |
| SVC | 0.8939 | 0.9310 | 0.8637 | 0.8961 | 0.8764 | 0.9570 |
| Logistic Regression | 0.8716 | 0.9098 | 0.8409 | 0.8740 | 0.8539 | 0.9357 |
| LDA | 0.8580 | 0.9098 | 0.8123 | 0.8583 | 0.8301 | 0.9261 |

![ROC curve for XGBoost](assets/xgboost_validation_roc.png)

## What drives default

- **Payment behaviour matters most.** `PAYMENT_HISTORY_SCORE` is by far the strongest feature.
- **Lower credit limits carry more risk.** The default rate is 23.3% for limits up to 175,000 and 13.9% for limits from 175,000 to 340,000.
- **The FICO-style score separates risk well.** Customers scoring 300–500 default at 60%, compared with 10% for those scoring 800–850.
- **Demographics matter less**, but their effect is not zero.

![SHAP summary plot](assets/shap_summary.png)

## Limitations

- Validation used resampled data, which includes synthetic samples, so scores on real customers will be lower.
- `sex`, `marriage` and `age` are model inputs. A real lender would need a fairness and legal review before using them.
- Predicted probabilities are shifted by resampling, so they rank risk but are not true default probabilities.
- The data covers six months from one source.

## Repository structure

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   └── Credit_Card_Default_Prediction.ipynb   # Full analysis with outputs
├── data/
│   └── README.md                              # Required files and columns
├── docs/
│   └── Project_Report.pdf
├── outputs/
│   └── submission_23124001.csv                # Predictions for 5,016 customers
└── assets/                                    # Charts used here
```

## Getting started

The dataset is not included; see [data/README.md](data/README.md) for the files it uses.

```bash
git clone https://github.com/AdityaChauhan31/credit-card-default-prediction.git
cd credit-card-default-prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Credit_Card_Default_Prediction.ipynb
```

The notebook was written in Google Colab and reads the CSV files from Google Drive. Change the `csv_path` values to your own location before running it.
