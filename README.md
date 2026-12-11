# Customer Churn Prediction Using Supervised Learning

End-to-end supervised machine learning project that predicts whether a telecom customer will leave (churn), using the IBM Telco Customer Churn dataset from Kaggle.

## Business Problem
A telecom company is losing customers to competitors. The goal is to identify customers who are likely to churn so that the company can take preventive retention actions.
This is a **binary classification** problem (`Churn` = Yes / No).

## Dataset
- **Source:** [Telco Customer Churn – Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Size:** 7,043 customers × 21 columns
- **Target:** `Churn` (26.5 % Yes, 73.5 % No → imbalanced)

## Project Workflow
| Phase | Description |
|---|---|
| 1 | Dataset collection and understanding |
| 2 | Data preprocessing (missing values, duplicates, data types, outliers, encoding, scaling) |
| 3 | Exploratory data analysis |
| 4 | Data visualization (7 charts + model charts) |
| 5 | Feature engineering and stratified 80/20 split (`random_state=42`) |
| 6 | Model implementation: Logistic Regression, Decision Tree, Random Forest |
| 7 | Model evaluation and comparison |
| 8 | Prediction on new customer data |

## Repository Structure
```
├── 01_Data_Science_Process.ipynb          # Phases 1–5
├── 02_Model_Building.ipynb                # Phases 6–8
├── 03_Final_Mini_Project_Combined.ipynb   # Full project + final report
├── data/                                  # original, cleaned, model-ready data and results
├── figures/                               # all charts (PNG)
├── models/                                # trained models (.joblib)
├── requirements.txt
└── README.md
```

## Key Preprocessing Decisions
- `TotalCharges` was stored as text with 11 hidden blanks; all belong to new customers (tenure = 0), so they were filled with **0**.
- No duplicate records and no outliers were found.
- New features: `NumAddOns` (count of add-on services) and `AutoPay` (automatic payment flag); `customerID` dropped.
- Encoding and scaling are done inside a `ColumnTransformer` / `Pipeline` fitted on **training data only** (no data leakage).

## Results (test set, 1,409 customers)
| Algorithm | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.738 | 0.504 | 0.783 | 0.614 | 0.842 |
| Decision Tree | 0.749 | 0.518 | 0.789 | 0.626 | 0.830 |
| **Random Forest** | **0.757** | **0.529** | 0.786 | **0.632** | **0.842** |

**Best model: Random Forest** (best F1, tied-best ROC-AUC, fewest false alarms). Accuracy was not the deciding metric because always predicting "No churn" already gives 73.5 % accuracy.

## Key Insights
- Month-to-month contracts churn at 42.7 % vs 2.8 % for two-year contracts.
- Nearly half (47.4 %) of customers in their first 12 months churn.
- Fiber optic customers (41.9 %) and electronic-check payers (45.3 %) churn the most.
- Customers with tech support or online security churn far less.

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook
```
1. Open `03_Final_Mini_Project_Combined.ipynb` and choose **Run → Run All Cells**.
   Or run `01_Data_Science_Process.ipynb` first, then `02_Model_Building.ipynb`.
2. Keep the dataset at `data/WA_Fn-UseC_-Telco-Customer-Churn.csv`.

**Google Colab:** upload the notebook and the CSV (into a folder named `data`), then Run all.

## Tools
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook

## Author
**Dhuriya.D** · B.Tech Artificial Intelligence and Data Science
