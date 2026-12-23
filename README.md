# Credit Card Behaviour Score Prediction

Predicts whether a credit card customer will default next month, using six months of payment and billing behaviour. The project covers data cleaning, exploratory and financial analysis, credit-style feature engineering, class imbalance handling, a comparison of nine models, cutoff selection and SHAP explanations.

Built by **Aditya Chauhan** for the **Finance Club, IIT Roorkee** Open Project, Summer 2025.
[Notebook](notebooks/Credit_Card_Default_Prediction.ipynb) · [Project report](docs/Project_Report.pdf)

## Key results

Final model: **XGBoost**, checked on 5,025 validation customers who were not used for training.

| Recall | Precision | F2 | ROC-AUC |
|---|---|---|---|
| **82.0%** | 27.0% | 0.583 | 0.753 |

The model catches about 8 in 10 defaulters. The price is many false alarms: it flags 57.8% of customers, and about 1 in 4 of them actually default. It suits early warning and review, not automatic decisions.

## How it works

```mermaid
flowchart LR
    A[Clean data] --> B[EDA and<br/>financial analysis]
    B --> C[Feature<br/>engineering]
    C --> D[Hold out 20%<br/>for validation]
    D --> E[SMOTE-ENN on<br/>training part]
    E --> F[Train 9 models]
    F --> G[Choose cutoff<br/>by F2]
    G --> H[Predict and<br/>explain with SHAP]
```

1. **Cleaning.** Removes 126 rows without an age (0.5%) and groups undefined marriage and education codes, leaving 25,121 customers.
2. **Analysis.** Studies how default relates to credit limit, age, payment status, bills and payments.
3. **Feature engineering.** Adds delay, utilization and credit score style features, then keeps 21 features using permutation importance and EDA.
4. **Outliers.** Caps values at Q1 − 1.5×IQR and Q3 + 1.5×IQR.
5. **Imbalance.** Only 19% of customers default, so SMOTE-ENN balances the training part. Validation customers keep the real balance.
6. **Modelling.** Trains nine models and compares them mainly on recall and F2, because missing a defaulter costs more than a false alarm.
7. **Cutoff.** Selects the probability cutoff that gives the best F2 in cross-validation (0.06 for XGBoost).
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

Cross-validated on the training customers, with the best cutoff for each model. Flagging every customer would score an F2 of 0.541.

| Model | Best cutoff | F2 at best cutoff | F2 at 0.5 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 0.09 | 0.598 | 0.535 | 0.771 |
| Gradient Boosting | 0.06 | 0.596 | 0.519 | 0.763 |
| **XGBoost (selected)** | 0.06 | 0.595 | 0.517 | 0.763 |
| SVC | 0.14 | 0.586 | 0.545 | 0.753 |
| Logistic Regression | 0.19 | 0.586 | 0.544 | 0.754 |
| Decision Tree | 0.12 | 0.585 | 0.538 | 0.742 |
| LDA | 0.09 | 0.585 | 0.552 | 0.752 |
| MLP | 0.03 | 0.569 | 0.503 | 0.732 |
| AdaBoost | 0.49 | 0.561 | 0.542 | 0.763 |

The top three are practically equal. XGBoost was selected from them because it handles non-linear patterns and works directly with SHAP.

![ROC curve and confusion matrix for XGBoost on validation data](assets/validation_xgboost.png)

![F2-score at different cutoffs](assets/f2_by_cutoff.png)

## What drives default

- **Payment behaviour matters most.** `PAYMENT_HISTORY_SCORE` is by far the strongest feature.
- **Lower credit limits carry more risk.** The default rate is 23.3% for limits up to 175,000 and 13.9% for limits from 175,000 to 340,000.
- **The FICO-style score separates risk well.** Customers scoring 300–500 default at 60%, compared with 10% for those scoring 800–850.
- **Demographics matter less**, but their effect is not zero.

![SHAP summary plot](assets/shap_summary.png)

## Limitations

- Low precision means flagged customers need a second check.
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

Tested with Python 3.11. The dataset is not included; see [data/README.md](data/README.md) for the files you need.

```bash
git clone https://github.com/AdityaChauhan31/credit-card-default-prediction.git
cd credit-card-default-prediction
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/Credit_Card_Default_Prediction.ipynb
```

Place the CSV files in `data/`, then choose **Run All**. It takes about three minutes.
