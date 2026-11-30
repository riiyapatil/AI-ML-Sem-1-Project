import pandas as pd
from common import load_data, split_data, OUTPUT

def run(train, valid):
    # These numeric fields are treated as category codes, not measurements.
    codes = ["card1", "card2", "card3", "card5", "addr1", "addr2"]
    columns = list(train.select_dtypes(include="object").columns)
    columns += [c for c in codes if c in train.columns]
    summary = []
    for column in columns:
        counts = train[column].value_counts()
        rare = counts[counts < 20].index  # Explicit exploratory threshold.
        unseen = valid[column].notna() & ~valid[column].isin(counts.index)
        summary.append({"feature": column, "train_levels": len(counts),
                        "rare_levels_under_20": len(rare),
                        "train_rare_rows_pct": train[column].isin(rare).mean() * 100,
                        "valid_unknown_rows": unseen.sum(),
                        "valid_unknown_pct_all_rows": unseen.mean() * 100})
        table = train.groupby(column, dropna=False).isFraud.agg(["size", "sum", "mean"])
        table.columns = ["transactions", "frauds", "fraud_rate"]
        table.sort_values("transactions", ascending=False).to_csv(OUTPUT / f"07_categories_{column}.csv")
    pd.DataFrame(summary).to_csv(OUTPUT / "07_category_summary.csv", index=False)
    print("Step 7: category counts/rates and validation unknown levels saved.")

if __name__ == "__main__":
    train, valid, _ = split_data(load_data())
    run(train, valid)
