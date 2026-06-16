# Loan Approval Prediction — Classification Project

A complete end-to-end machine learning project that predicts whether a loan
application will be **approved** or **rejected** based on applicant
information, using **Logistic Regression**.

---

## 1. Project Overview

| | |
|---|---|
| **Problem type** | Binary Classification |
| **Target variable** | `Loan_Status` (`Y` = Approved, `N` = Not Approved) |
| **Algorithms** | Logistic Regression (default + class-balanced), Decision Tree, Random Forest (default + class-balanced), KNN — all compared head-to-head |
| **Dataset file** | `loan_prediction.csv` |
| **Notebook** | `loan_approval_prediction.ipynb` |

The notebook walks through the full ML workflow: exploratory data analysis,
data cleaning, feature engineering, encoding, scaling, model training, and
evaluation — with markdown explanations after each step so it can be used
directly as a report.

---

## ⚠️ Important Note on the Target Variable

Some copies of `loan_prediction.csv` (specifically the **test split** of the
original Loan Prediction dataset) contain only **12 columns** and do **not**
include the `Loan_Status` target column.

If that's the file you're using, **don't worry** — the notebook handles this
automatically in **Section 2.2**: it constructs a `Loan_Status` column for
this exercise, driven mainly by `Credit_History` (the strongest documented
predictor in this dataset) plus loan affordability, with random variation so
the relationship isn't perfectly deterministic.

This is clearly disclosed inside the notebook. **For your submission, mention
in your report that the original `Loan_Status` labels were not present in the
provided data file, so a synthetic target was constructed for demonstration
purposes** (the methodology — preprocessing, EDA, model training, evaluation —
is otherwise identical to what you would do with real labels).

If you obtain the original **training file** (13 columns, including a real
`Loan_Status` with `Y`/`N` values), simply skip the Section 2.2 cell — the rest
of the notebook works unchanged.

---

## 2. Folder Structure

```
project/
├── loan_approval_prediction.ipynb   # Main Jupyter notebook (run this)
├── loan_prediction.csv              # Dataset (you must provide this)
└── README.md                        # This file
```

> **Important:** `loan_prediction.csv` must be placed in the **same
> directory** as the notebook before running it. The notebook loads the
> file with `pd.read_csv("loan_prediction.csv")`.

---

## 3. Dataset Description

The dataset contains historical loan applications. Depending on which file
you have, you'll see either **12 columns** (no target — see warning above) or
**13 columns** (includes the real target):

| Column | Description |
|---|---|
| `Loan_ID` | Unique loan application ID |
| `Gender` | Applicant gender (Male/Female) |
| `Married` | Marital status (Yes/No) |
| `Dependents` | Number of dependents (0, 1, 2, 3+) |
| `Education` | Graduate / Not Graduate |
| `Self_Employed` | Self-employment status (Yes/No) |
| `ApplicantIncome` | Applicant's monthly income |
| `CoapplicantIncome` | Co-applicant's monthly income |
| `LoanAmount` | Loan amount requested (in thousands) |
| `Loan_Amount_Term` | Term of the loan in months |
| `Credit_History` | 1 if credit history meets guidelines, 0 otherwise |
| `Property_Area` | Urban / Semiurban / Rural |
| `Loan_Status` | **Target** — Y = Approved, N = Not Approved (real if present, otherwise synthesized in Section 2.2) |

> If your CSV uses slightly different column names or value labels (e.g.
> `Yes`/`No` instead of `Y`/`N` for the target), update the mapping
> dictionaries in **Section 4.5 (Encode Categorical Variables)** of the
> notebook accordingly.

---

## 4. Requirements

- Python 3.8+
- Jupyter Notebook or JupyterLab

### Python Libraries

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

### Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

## 5. How to Run

1. Make sure `loan_prediction.csv` and `loan_approval_prediction.ipynb` are
   in the same folder.
2. Launch Jupyter:
   ```bash
   jupyter notebook
   ```
3. Open `loan_approval_prediction.ipynb`.
4. Use **Kernel → Restart & Run All** (or Run All) so every cell executes in
   order from top to bottom — this is especially important since Section 2.2
   (synthetic target creation, if needed) must run before later sections.

---

## 6. Notebook Walkthrough

| Section | What it does |
|---|---|
| **1. Problem Definition** | Explains why this is a classification task |
| **2. Load Dataset** | Loads the CSV, cleans column names, and shows the data dictionary |
| **2.2 Synthetic Target (if needed)** | Builds `Loan_Status` from `Credit_History` + affordability + noise, only relevant if your file lacks the real target — clearly flagged in the notebook |
| **3. Exploratory Data Analysis** | Shape, column types, `describe()`, correlation heatmap with interpretation |
| **4. Data Preprocessing** | Missing value handling (mode/median), feature engineering (`Total_Income`, `Loan_Income_Ratio`), outlier boxplots, encoding categorical variables, standardization |
| **5. Visualizations** | 5 additional plots: target distribution, education vs. status, credit history vs. status, income distribution by status, property area vs. status — each with explanation |
| **6. Model Training** | Defines `X`/`y`, 80/20 train-test split, trains Logistic Regression, prints coefficients and intercept, generates predictions |
| **7. Evaluation** | Accuracy, Precision, Recall, Classification Report, and Confusion Matrix for Logistic Regression, with interpretation |
| **8. Model Comparison** | Trains Decision Tree, Random Forest, class-weighted Logistic Regression/Random Forest, and KNN (with a k-selection plot) — all on the same split — and compares everything on Accuracy/Precision/Recall with bar charts, plus Random Forest feature importance |
| **9. Conclusion** | Discusses model performance across all three models, key factors influencing loan approval, and the synthetic-target caveat |

---

## 7. Key Engineered Features

- **`Total_Income`** = `ApplicantIncome` + `CoapplicantIncome` — represents
  combined household income, a better measure of repayment capacity than
  the applicant's income alone.
- **`Loan_Income_Ratio`** = `LoanAmount` / (`Total_Income` + 1) — a debt
  burden indicator showing how large the requested loan is relative to
  household income.

---

## 8. Notes & Possible Extensions

- The dataset is **imbalanced** (more approvals than rejections), so
  accuracy alone can be misleading — precision and recall are reported
  alongside it.
- Outliers in income/loan amount were kept and handled via standardization
  rather than removed.
- **Model comparison is included**: Logistic Regression, Decision Tree,
  Random Forest, and KNN are all trained and compared (Section 8), including
  **class-weighted** versions of Logistic Regression and Random Forest to
  address class imbalance, plus a k-selection plot for KNN and a feature
  importance chart from Random Forest cross-checked against the Logistic
  Regression coefficients.
- **Note:** class weighting addresses class imbalance (making the model pay
  attention to the minority class), not overfitting — overfitting is
  controlled separately via `max_depth` on the tree-based models.
- Further possible extensions: try `GradientBoostingClassifier` or `XGBoost`,
  add `ROC-AUC`/`F1-score`, apply log-transformation to skewed income
  features, or use cross-validation instead of a single train/test split.

---

## 9. Author / Submission

Add your name, student ID, course, and submission date here before
submitting:

```
Name:
Student ID:
Course:
Date:
```
