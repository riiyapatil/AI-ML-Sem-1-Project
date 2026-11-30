# EDA steps 6–10

Based on branch `cg025066`, commit `12c3e19ab213ad1f42b43db0c9e9c7f10279aaa0`.

## Run in VS Code
1. Copy this `eda_steps_6_to_10` folder into the existing project beside `EDA.py` and `data_files`.
2. Open the project root in VS Code. Select your Python/Anaconda interpreter.
3. In the terminal run `python -m pip install pandas numpy matplotlib` if needed.
4. Run `python eda_steps_6_to_10/all_steps.py`.
5. Open the CSVs, PNGs and text explanations in `eda_results` at the project root.

To run one step: `python eda_steps_6_to_10/step_06_numeric.py` (change the filename for other steps).
Each standalone script loads and splits data. The combined runner loads once and calls all five step functions. Keep the whole folder together: the runner imports the separate scripts and common.py.

## Integration with the existing work
`common.py` preserves the source names `df_transaction`, `df_identity`, `cols_transaction`, and `cols_identify`. The original `groups` mapping in EDA.py remains unchanged. New names are `df` for the left-joined dataset and `train`, `valid`, `holdout` for chronological subsets.

If your teammate already has the two dataframes loaded, use the join and key checks from common.py instead of loading them again. Each step's run function accepts dataframes, so it can be called from a shared pipeline. Do not import the existing EDA.py just to reuse variables: it performs file loading at import time.

The checked-out branch has source grouping/type inspection but does not yet contain completed steps 2–5. These scripts add only essential join/label/time checks and a small missingness/imbalance summary for decisions. They do not replace your teammate's full steps 1–5.

## Read the outputs
- **6:** quantiles/skewness describe shape; IQR flags identify values to investigate, not delete. Numeric summaries include code-like features, so use semantic judgement. The amount plot normalises each class separately so the majority does not hide fraud.
- **7:** read category counts alongside fraud rates. Rare means fewer than 20 training records here, an exploratory choice. Unknown means a nonmissing validation category absent from training. The denominator for percentages is all rows in the stated split. Missingness is reported separately in step 10.
- **8:** relative days are not calendar dates. Compare volume with fraud rate. Correlation pair counts show how much evidence supports each coefficient. Grouped product/device rates require enough observations to be meaningful.
- **9:** approximately 70/15/15 chronological splits keep identical timestamps together. Saved transaction IDs let both models use the same records. The runner executes this step first. Only validation features are inspected for unseen levels, and holdout labels are left untouched.
- **10:** the decisions table distinguishes proposed experiments from fixed rules. Update it after validation with actual results and the chosen preprocessing. No preprocessing/model fit is performed by these scripts.

## Efficiency
Full training data is used for numeric summaries; plots use histograms/aggregations rather than drawing each point. Correlations cover seven selected columns rather than every possible pair. The runner loads and joins once. A full join and numeric temporary arrays still require substantial RAM; this is not an out-of-core pipeline. runtime.txt measures this run's wall time, not peak memory. Original CSVs are never overwritten.

### Numeric precision choice
The loader infers float columns from the first 2,000 rows and reads these as float32 to reduce memory. TransactionID remains int64; time and amount remain float64. Float32 can slightly round other numeric values, so validate this precision choice before using the loader for final model preprocessing. Columns not recognised as floats in the preview retain pandas' inference. No values are imputed or clipped.

## Verification performed
All five steps ran successfully on the first 20,000 rows of each source file, solely as a functional smoke test.

For a quick functional check in a VS Code PowerShell terminal:
```powershell
$env:EDA_SMOKE_ROWS="20000"
python eda_steps_6_to_10/all_steps.py
Remove-Item Env:EDA_SMOKE_ROWS
```
Smoke outputs go to eda_smoke_results, separate from full analysis outputs.
