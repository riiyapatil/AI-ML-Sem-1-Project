import numpy as np
import pandas as pd
from common import load_data, split_data, OUTPUT, plt, save_plot

def run(train):
    daily = train.groupby((train.TransactionDT // 86400).rename("relative_day")).isFraud.agg(["size", "mean"])
    daily.columns = ["transactions", "fraud_rate"]
    daily.to_csv(OUTPUT / "08_daily_patterns.csv")
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    daily.transactions.plot(ax=axes[0], title="Training transactions over relative time")
    daily.fraud_rate.plot(ax=axes[1])
    axes[0].set_ylabel("Transactions")
    axes[1].set_ylabel("Fraud rate")
    axes[1].set_xlabel("Relative day (not a calendar date)")
    save_plot("08_time_patterns.png")
    columns = [c for c in ["TransactionAmt", "C1", "C2", "D1", "D2", "id_01", "id_02"] if c in train]
    corr = train[columns].corr(method="spearman", min_periods=100)
    corr.to_csv(OUTPUT / "08_spearman.csv")
    observed = train[columns].notna().astype("int64")
    observed.T.dot(observed).to_csv(OUTPUT / "08_correlation_pair_counts.csv")
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(columns)), columns, rotation=45, ha="right")
    ax.set_yticks(range(len(columns)), columns)
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title("Selected numeric relationships (training only)")
    save_plot("08_correlations.png")
    train.groupby(["ProductCD", "DeviceType"], dropna=False).isFraud.agg(
        ["size", "sum", "mean"]).to_csv(OUTPUT / "08_product_device_fraud.csv")
    print("Step 8: time trends, correlations and grouped rates saved.")

if __name__ == "__main__":
    train, _, _ = split_data(load_data())
    run(train)
