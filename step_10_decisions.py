import pandas as pd
from common import load_data, split_data, OUTPUT

def run(train):
    missing = train.drop(columns=["isFraud", "TransactionID"]).isna().mean() * 100
    missing.sort_values(ascending=False).to_csv(OUTPUT / "10_training_missing_pct.csv")
    decisions = [
        ["Missing data", f"{(missing > 90).sum()} features exceed 90% missing in training",
         "Compare keeping sparse features with indicators against removing them; fit imputers on training", "Pending validation"],
        ["Class balance", f"Training fraud rate: {train.isFraud.mean():.4%}",
         "Evaluate average precision, ROC-AUC, precision/recall and confusion matrices; test class weights", "Pending validation"],
        ["Amounts", f"Training amount skewness: {train.TransactionAmt.skew():.3f}",
         "Compare original and log amounts; scale suitable numeric inputs for neural network", "Pending validation"],
        ["Categories", "See step 7 counts and validation unknown levels",
         "Reserve missing/unknown categories; learn rare-category rules from training only", "Pending validation"],
        ["Outliers", "See step 6 IQR flags and quantiles",
         "Retain initially; do not treat statistical extremes as errors without evidence", "Initial baseline choice"],
        ["Identifiers", "TransactionID is the join key",
         "Keep for joins/split alignment and exclude from model predictors", "Agreed rule"],
        ["Correlations", "See step 8 coefficients and paired row counts",
         "Check redundancy; validate removal rather than dropping automatically", "Pending validation"],
    ]
    pd.DataFrame(decisions, columns=["topic", "evidence", "proposed_action", "status"]).to_csv(
        OUTPUT / "10_preprocessing_decisions.csv", index=False)
    (OUTPUT / "10_limitations.txt").write_text(
        "Anonymous features limit interpretation and feature-availability checks.\n"
        "Associations do not establish causation or future predictive value.\n"
        "Rare-category fraud rates can be unstable; read counts alongside rates.\n"
        "Numeric storage does not prove a feature is continuous. IQR flags can be misleading for codes/zero-heavy columns.\n"
        "Pairwise correlations use differing subsets because of missingness.\n"
        "No model has been trained here. Proposed transformations need validation.\n"
        "The competition test files are unlabelled and unused in this investigation.\n"
    )
    print("Step 10: evidence and proposed decisions saved; choices are not claimed as validated.")

if __name__ == "__main__":
    train, _, _ = split_data(load_data())
    run(train)
