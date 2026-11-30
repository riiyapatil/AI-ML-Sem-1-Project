import numpy as np
import pandas as pd
from common import load_data, split_data, save_plot, OUTPUT, plt

def run(train):
    numeric = train.select_dtypes(include="number").drop(
        columns=["TransactionID", "isFraud", "TransactionDT", "has_identity"], errors="ignore")
    summary = numeric.describe(percentiles=[.01, .5, .95, .99]).T
    summary["skewness"] = numeric.skew()
    summary["infinite_count"] = np.isinf(numeric).sum()
    summary.to_csv(OUTPUT / "06_numeric_summary.csv")
    # IQR flags are investigation prompts, not instructions to remove rows.
    q1, q3 = numeric.quantile(.25), numeric.quantile(.75)
    iqr = q3 - q1
    flags = ((numeric < q1 - 1.5 * iqr) | (numeric > q3 + 1.5 * iqr)).sum()
    pd.DataFrame({"observed": numeric.count(), "iqr_flag_count": flags,
                  "iqr_flag_pct_observed": flags / numeric.count() * 100,
                  "zero_iqr": iqr.eq(0)}).to_csv(OUTPUT / "06_outlier_flags.csv")
    train.groupby("isFraud").TransactionAmt.describe().to_csv(OUTPUT / "06_amount_by_label.csv")
    for label, rows in train.groupby("isFraud"):
        if (rows.TransactionAmt.dropna() < 0).any():
            raise ValueError("Negative amount: investigate before log transformation.")
        plt.hist(np.log1p(rows.TransactionAmt.dropna()), bins=60, density=True,
                 alpha=.5, label=f"isFraud={label}")
    plt.xlabel("log(1 + TransactionAmt)")
    plt.ylabel("Density within each class")
    plt.title("Transaction amounts by fraud label")
    plt.legend()
    save_plot("06_amount_distribution.png")
    print("Step 6: numeric summaries and amount plot saved.")

if __name__ == "__main__":
    train, _, _ = split_data(load_data())
    run(train)
