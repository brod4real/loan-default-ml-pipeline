import joblib
import pandas as pd
from train import add_features


def predict_applicant(sample: dict) -> dict:
    pipeline = joblib.load("loan_default_pipeline.joblib")
    df = add_features(pd.DataFrame([sample]))
    prob_default = float(pipeline.predict_proba(df)[0, 1])
    prediction = "Default (High Risk)" if prob_default >= 0.5 else "Good (Low Risk)"
    return {"prediction": prediction, "default_probability": round(prob_default, 3)}


if __name__ == "__main__":
    sample_applicant = {
        "checking_status": "<0",
        "duration": 24,
        "credit_history": "existing paid",
        "purpose": "new car",
        "credit_amount": 4500,
        "savings_status": "<100",
        "employment": "1<=X<4",
        "installment_commitment": 4,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 2,
        "property_magnitude": "car",
        "age": 32,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1,
        "job": "skilled",
        "num_dependents": 1,
        "own_telephone": "yes",
        "foreign_worker": "yes",
    }
    print(predict_applicant(sample_applicant))
