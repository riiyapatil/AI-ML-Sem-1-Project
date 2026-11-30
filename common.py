from pathlib import Path
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ("eda_smoke_results" if os.environ.get("EDA_SMOKE_ROWS") else "eda_results")
OUTPUT.mkdir(exist_ok=True)

def read_compact(path):
    # Inspect inferred types, then keep continuous floats at float32 precision.
    preview = pd.read_csv(path, nrows=2000)
    types = {c: "float32" for c in preview.select_dtypes(include="float").columns}
    types["TransactionID"] = "int64"
    # Time and money retain float64 precision.
    for c in ["TransactionDT", "TransactionAmt"]:
        if c in preview:
            types[c] = "float64"
    limit = os.environ.get("EDA_SMOKE_ROWS")
    return pd.read_csv(path, dtype=types, nrows=int(limit) if limit else None)

def load_data():
    df_transaction = read_compact(ROOT / "data_files/train_transaction.csv")
    df_identity = read_compact(ROOT / "data_files/train_identity.csv")
    cols_transaction = df_transaction.columns
    cols_identify = df_identity.columns
    for frame in [df_transaction, df_identity]:
        if frame.TransactionID.isna().any() or not frame.TransactionID.is_unique:
            raise ValueError("Missing or duplicate TransactionID: investigate before joining.")
    if not df_transaction.isFraud.isin([0, 1]).all():
        raise ValueError("Invalid or missing target labels.")
    df = df_transaction.merge(df_identity, on="TransactionID", how="left",
                              validate="one_to_one", indicator=True)
    df["has_identity"] = df.pop("_merge").eq("both").astype("int8")
    assert len(df) == len(df_transaction)
    return df

def split_data(df):
    if df.TransactionDT.isna().any():
        raise ValueError("Missing TransactionDT: resolve before chronological splitting.")
    df = df.sort_values("TransactionDT")
    first = df.TransactionDT.iloc[int(len(df) * .70)]
    second = df.TransactionDT.iloc[int(len(df) * .85)]
    train = df.loc[df.TransactionDT < first]
    valid = df.loc[(df.TransactionDT >= first) & (df.TransactionDT < second)]
    holdout = df.loc[df.TransactionDT >= second]
    if min(len(train), len(valid), len(holdout)) == 0:
        raise ValueError("Time boundaries produced an empty split.")
    return train, valid, holdout

def save_plot(name):
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=150)
    plt.close()
