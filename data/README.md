# Data

The dataset was provided by the Finance Club, IIT Roorkee, and is not included in this repository. To run the notebook, place these files here:

| File | Rows | Description |
|---|---|---|
| `train_dataset_final1.csv` | 25,247 | Customers with the target column `next_month_default` |
| `validate_dataset_final.csv` | 5,016 | Customers without the target column |
| `processed_validation.csv` | 5,016 | The file above after the same cleaning and feature engineering steps as the training data, keeping the 21 model features |

| Column | Meaning |
|---|---|
| `marriage` | 1 = married, 2 = single, 3 = others |
| `sex` | 1 = male, 0 = female |
| `education` | 1 = graduate school, 2 = university, 3 = high school, 4 = others |
| `LIMIT_BAL`, `age` | Credit limit and age |
| `pay_0`, `pay_2` to `pay_6` | Payment status, `pay_0` is the most recent (-2 = no use, -1 = paid in full, 0 = minimum paid, 1 or more = months overdue) |
| `Bill_amt1` to `Bill_amt6` | Monthly bill, 1 is the most recent |
| `pay_amt1` to `pay_amt6` | Monthly payment, 1 is the most recent |
| `AVG_Bill_amt` | Average bill over 6 months |
| `PAY_TO_BILL_ratio` | Total payments divided by total bills over 6 months |
