import joblib
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["monthly_burden"] = df["credit_amount"] / df["duration"]
    df["amount_per_age"] = df["credit_amount"] / df["age"]
    return df


def main():
    credit = fetch_openml("credit-g", version=1, as_frame=True)
    df = credit.frame

    X = add_features(df.drop(columns=["class"]))
    y = (df["class"] == "bad").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns
    cat_cols = X.select_dtypes(include=["category", "object"]).columns

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
        )),
    ])

    pipeline.fit(X_train, y_train)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = pipeline.predict(X_test)

    print(f"Test ROC-AUC: {roc_auc_score(y_test, y_proba):.3f}")
    print(classification_report(y_test, y_pred, target_names=["Good (0)", "Default (1)"]))

    joblib.dump(pipeline, "loan_default_pipeline.joblib")
    print("Model saved to loan_default_pipeline.joblib")


if __name__ == "__main__":
    main()
