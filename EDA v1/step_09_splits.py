import pandas as pd
from common import load_data, split_data, OUTPUT

def run(train, valid, holdout):
    summary = []
    for name, rows in [("train", train), ("validation", valid), ("holdout", holdout)]:
        summary.append({"split": name, "rows": len(rows),
                        "time_start": rows.TransactionDT.min(),
                        "time_end": rows.TransactionDT.max()})
        # Save identifiers only; do not distribute another full dataset copy.
        rows[["TransactionID"]].to_csv(OUTPUT / f"09_{name}_ids.csv", index=False)
    assert train.TransactionDT.max() < valid.TransactionDT.min()
    assert valid.TransactionDT.max() < holdout.TransactionDT.min()
    pd.DataFrame(summary).to_csv(OUTPUT / "09_split_summary.csv", index=False)
    (OUTPUT / "09_leakage_checks.txt").write_text(
        "Chronological splits use approximately 70/15/15 percent of rows.\n"
        "Equal timestamps stay together. Split IDs are saved for both models.\n"
        "Detailed EDA uses training only; unknown-category checks use validation features only.\n"
        "Holdout labels are not explored by these scripts.\n"
        "Exclude TransactionID and isFraud from predictors.\n"
        "Fit imputers, scalers, category vocabularies and feature selection on training only.\n"
        "Any resampling is training-only. Tune models and thresholds using validation.\n"
        "Repeated entities may cross time boundaries; TransactionID does not identify a person.\n"
        "Chronological splitting alone cannot prove every anonymous feature is leakage-free.\n"
    )
    print("Step 9: split boundaries checked and shared IDs saved.")

if __name__ == "__main__":
    run(*split_data(load_data()))
