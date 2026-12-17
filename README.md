# Credit Risk & Loan Default Prediction Pipeline

End-to-end Machine Learning portfolio project predicting loan default risk on the German Credit dataset (`credit-g`), refactored from exploratory Jupyter analysis into a modular, reproducible scikit-learn pipeline.

## Project Structure
- `01_eda_and_modeling.ipynb` — Exploratory data analysis, feature engineering, cross-validation comparison, and hyperparameter tuning.
- `src/train.py` — Standalone training script that engineers domain features (`monthly_burden`, `amount_per_age`), trains the tuned Random Forest pipeline, evaluates metrics, and exports `loan_default_pipeline.joblib`.
- `src/predict.py` — Inference script that loads the saved pipeline and scores new loan applicants.
- `requirements.txt` — Python dependencies.

## Model Results
- **Baseline Logistic Regression (5-fold CV ROC-AUC):** `0.783`
- **Random Forest (5-fold CV ROC-AUC):** `0.792`
- **Tuned Random Forest (Test ROC-AUC):** `0.812` (`max_depth=10`, `min_samples_split=10`, `class_weight="balanced"`)

## Quickstart
```bash
pip install -r requirements.txt
python src/train.py
python src/predict.py
```

## Key Findings & Conclusion
- **Risk Drivers:** Higher monthly repayment burden (`credit_amount / duration`) and negative/low checking account balances strongly correlate with higher default rates.
- **Model Progression:** Tuning a class-balanced Random Forest (`max_depth=10`, `min_samples_split=10`) lifted ROC-AUC from **0.783** (Logistic Regression baseline) to **0.812** on the held-out test set.
- **Business Takeaway:** Using this pipeline as an automated pre-screening filter allows lenders to flag ~63% of high-risk defaults early while maintaining 84% precision on approved creditworthy applicants.
-
