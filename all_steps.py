from time import perf_counter
from common import load_data, split_data, OUTPUT
from step_06_numeric import run as step_06
from step_07_categories import run as step_07
from step_08_relationships import run as step_08
from step_09_splits import run as step_09
from step_10_decisions import run as step_10

if __name__ == "__main__":
    start = perf_counter()
    df = load_data()
    train, valid, holdout = split_data(df)
    step_09(train, valid, holdout)  # Split before detailed exploration.
    step_06(train)
    step_07(train, valid)
    step_08(train)
    step_10(train)
    elapsed = perf_counter() - start
    (OUTPUT / "runtime.txt").write_text(f"Total runtime: {elapsed:.2f} seconds\n")
    print(f"Completed in {elapsed:.2f} seconds. Results: {OUTPUT}")
