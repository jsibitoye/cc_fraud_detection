# Credit Card Fraud Detection Research

This project studies how threshold selection, source dependence and investigator capacity affect card fraud detection. It includes historical synthetic experiments, a frozen ULB–Worldline benchmark, an independent Fraud Detection Handbook simulation, and a local review workbench.

- [Fraud Intelligence Research Lab dashboard](dashboard/README.md)
- [Independent evaluation: start here](docs/research/independent-review.md)
- [Manuscripts and revision history](publication_package/README_publication_package.md)
- [Reproduction and scoring](docs/research/reproduction.md)
- [ULB–Worldline benchmark](reports/independent_ulb_2026_12_05/evaluation.md)
- [Fraud Detection Handbook simulation](reports/handbook_2026_12_05/evaluation.md)
- [Actual issuer-control comparison requirements](docs/research/issuer-control-comparison.md)
- [Local reviewer workbench](reviewer_app/README.md)

The researcher, Joshua Seyi Ibitoye, reports starting the project in 2021. This is an author-reported start date; the preserved June 2026 baseline and December 2026 experiments and release retain their actual dates.

The two public benchmark comparisons use research baselines under fixed review capacity. An actual issuer-control comparison requires aligned control decisions and mature outcomes. The local workbench requires separately authorized model artifacts and data.

## Original training example

## 1) Setup (Windows PowerShell)
```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install deps
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2) Put data files
Create a folder named `data` in this project (already present) and copy these files into it:
- `nigeria_credit_card_fraud_dataset.csv`
- `nigeria_credit_card_fraud_dataset_2.csv`  (optional, if you want ~200k rows)

> If you downloaded from Chat, just move them into the `data/` folder.

## 3) Run the training
```powershell
# Use both files (200k rows)
python main.py --data data/nigeria_credit_card_fraud_dataset.csv data/nigeria_credit_card_fraud_dataset_2.csv

# Or use just one file (100k rows)
python main.py --data data/nigeria_credit_card_fraud_dataset.csv
```

## 4) What you get
- A trained model at `models/rf_model.joblib`
- A metrics report at `reports/metrics.txt`
- Console output with ROC-AUC, Precision/Recall/F1, and Confusion Matrix

## Notes
- We use **RandomForest (class_weight='balanced')** to handle class imbalance cleanly without SMOTE (fewer dependencies and less code).
- We extract simple time features (hour, day-of-week, is-weekend) and one-hot encode categorical features.
- Everything is wrapped in a **single scikit-learn Pipeline** for training and inference. See the source-lineage and historical limitations in the current manuscript.
