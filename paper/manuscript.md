# Beyond Storage Efficiency: An Empirical Benchmark of CSV and Parquet for Four Tabular Machine-Learning Datasets

*Draft manuscript. Not submitted, not peer-reviewed. All numbers come from the single benchmark run recorded in `results/raw/benchmark_runs.jsonl` and summarised in `results/processed/`. Section 2 (Related work) still has to be written.*

## Abstract

Apache Parquet is widely recommended over CSV for tabular data, mainly because its files are smaller. We measured whether that choice changes loading, preprocessing, training, total pipeline time, memory, or predictive results for four datasets (Adult, Covertype, California Housing, and Bike Sharing) on one Windows machine. CSV and Snappy-compressed PyArrow Parquet were each written from the same cleaned DataFrame and verified as logically identical. Logistic Regression/Linear Regression and Random Forest were trained on fixed 80/20 splits. Each run used an isolated single-threaded process with a warm file cache. One warm-up and ten paired, order-randomised repetitions were recorded per dataset, model, and format, giving 160 measured runs. Parquet reduced file size by 57–90% on these four datasets. Predictions and metrics were identical across all measured CSV/Parquet pairs for these datasets and models. No dataset-model combination showed a significant difference in total pipeline time (loading + preprocessing + training; prediction was measured separately and excluded from the total; Holm-adjusted p ≥ 0.39). Loading time differed significantly, but in both directions: Parquet was 34–49% faster on the two smallest datasets and 5–27% slower on Adult and Covertype, with all loads taking under 0.5 s. Peak Windows process memory was consistently higher with Parquet, by about 8–11 MB on small datasets and about 267 MB (13–18%) on Covertype. In this measured setting, the benefit was storage efficiency. It made no detectable difference to total pipeline time or to the measured predictions and metrics.

## 1. Introduction

Columnar formats such as Apache Parquet are widely recommended over delimited text for analytical data, usually because they take less space. In everyday tabular machine-learning work, however, the file is only the first step of a pipeline that also loads, preprocesses and trains. This study asks whether choosing Parquet over CSV changes anything beyond file size in such workflows, when both formats hold exactly the same logical data and everything else is held constant.

Research questions:

1. RQ1: Storage footprint of Snappy-compressed Parquet compared with CSV.
2. RQ2: Time to load each format into a pandas DataFrame (warm cache, single thread).
3. RQ3: Total pipeline time (load + preprocess + train) for linear and Random Forest models.
4. RQ4: Peak process memory.
5. RQ5: Equivalence of predictive performance within margins fixed in advance.

## 2. Related work

[PENDING: file-format benchmarks, columnar storage, data-loading bottlenecks in ML pipelines, benchmarking methodology.]

## 3. Materials and methods

### 3.1 Datasets

| Dataset | Task | Target | Rows | Columns | Features used |
|---|---|---|---:|---:|---:|
| Adult (UCI 2) | Binary classification | `income` | 48,842 | 15 | 14 (8 categorical) |
| Covertype (UCI 31) | 7-class classification | `Cover_Type` | 581,012 | 55 | 54 |
| California Housing (StatLib) | Regression | `MedHouseVal` | 20,640 | 9 | 8 |
| Bike Sharing, hourly (UCI 275) | Regression | `cnt` | 17,379 | 14 | 12 (5 categorical) |

Each dataset was cleaned with its own rules. In Adult, unknown values appear as a literal `?` in the original training portion (4,262 cells) and as empty fields in the original test portion (2,203 cells). Both were normalised to missing, giving 6,465 missing cells in 3,620 rows. Income labels with a trailing period (`<=50K.`, `>50K.`) were mapped to the canonical labels. All rows were kept; the raw file has 29 exact duplicate rows, and 52 after normalisation. In Bike Sharing, `casual` and `registered` (which add up to the target) were excluded by configuration; they are absent from the source export used here. The date column `dteday` was excluded from the predictors because other columns already encode its calendar information, and as a 731-level identifier it would let the random split share day-level information between training and test rows. Covertype and California Housing needed no cleaning.

### 3.2 Format generation and integrity validation

CSV (UTF-8, no index, missing values written as empty fields and read back with an explicit `na_values=[""]`) and Parquet (PyArrow, Snappy, no index) files were written from the same cleaned DataFrame. Both files were then reloaded with the exact readers used in the benchmark and compared with each other and with the source. The comparison required exact equality of column names and order, logical types, missing-value positions, duplicate counts, numerical and categorical values, and targets. All four datasets passed. Raw-file, generated-file and split-index checksums were checked again before benchmarking.

### 3.3 Experimental design

For each dataset × model family × format, one warm-up run was followed by ten measured repetitions. Within each repetition, the CSV and Parquet runs were executed back to back in an order shuffled with a seed specific to that dataset and model. All runs used the same stored 80/20 split (seed 42; stratified for classification). Each run executed in a freshly spawned process. BLAS/OpenMP thread pools, PyArrow's CPU and I/O pools and every estimator were limited to one thread.

Timing boundaries (`time.perf_counter`):

- **Loading:** the `pd.read_csv` / `pd.read_parquet` call only.
- **Preprocessing:** `ColumnTransformer.fit_transform` on the training rows plus `transform` on the test rows.
- **Training:** `model.fit`.
- **Prediction:** `model.predict`, reported separately.
- **Total pipeline time:** loading + preprocessing + training.

Module imports for the reader were completed before the timer started.

Preprocessing used median imputation for numerical features (plus standardisation for linear models only), and most-frequent imputation with dense one-hot encoding for categorical features. Models: `LogisticRegression(C=1.0, max_iter=1000)` and `LinearRegression`, and `RandomForestClassifier` / `RandomForestRegressor` with 100 trees. All used `random_state=42` where applicable, and none were tuned.

Peak memory is the process peak working set reported by `psutil` (Windows `peak_wset`), read once at the end of each run. It is an approximate process-level measure that includes the interpreter and libraries.

**Hardware and software:** Windows 10 (19045); Intel CPU with 4 physical cores (8 logical, family 6 model 94, 2.6 GHz); 16 GB RAM; Python 3.11.18, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1.

### 3.4 Statistical analysis

For each dataset × model group, the Parquet − CSV paired differences (n = 10) were tested with a two-sided exact Wilcoxon signed-rank test. The effect size is the matched-pairs rank-biserial correlation r, and uncertainty is reported as a 95% percentile bootstrap CI (10,000 resamples) of the median paired difference.

The primary family (total pipeline time, 8 tests) used Holm correction. The secondary, exploratory family (loading, preprocessing, training and prediction time, and peak memory; 40 tests) used Benjamini–Hochberg correction, with α = 0.05. The families were fixed before the analysis: with n = 10 the smallest attainable p-value is 0.00195, so a single Holm family of 48 tests could never reach significance.

Predictive equivalence was assessed against margins fixed in advance: absolute 0.001 for accuracy, macro-F1 and R², and relative 0.1% for MAE and RMSE. Paired TOST was used when the differences varied; when they did not, a deterministic bound was checked instead.

## 4. Results

All 176 runs (160 measured, 16 warm-up) completed. There were no failures, retries or convergence warnings.

### 4.1 Storage (RQ1, Fig. 1)

Parquet files were 90.0% smaller for Adult (5.03 → 0.50 MB), 90.3% for Covertype (71.69 → 6.92 MB), 89.6% for Bike Sharing (0.90 → 0.09 MB) and 57.2% for California Housing (1.81 → 0.77 MB). California Housing consists entirely of high-precision floating-point values, which compress poorly.

### 4.2 Loading time (RQ2, Fig. 2)

Every loading-time comparison except one (Adult/linear, adjusted p = 0.087) was significant in the exploratory family, but the direction depended on the dataset:

- **Parquet faster:** California Housing (−43% and −49%) and Bike Sharing (−35% and −34%), with all 10 pairs in the same direction (r = −1, adjusted p = 0.007).
- **Parquet slower:** Covertype (+27% in both model groups; adjusted p = 0.049 and 0.011; r = 0.82 and 0.96) and Adult (+5% to +13%; significant only in the Random Forest group, adjusted p = 0.011).

Absolute load times were 10–40 ms for the three smaller datasets and 0.30–0.44 s for Covertype.

### 4.3 Total pipeline time and components (RQ3, Figs. 3–5)

No primary comparison was significant (Holm-adjusted p = 0.39 for California Housing/linear and 1.00 for all others). Median differences ranged from −12.0% to +3.0%. The only unadjusted p-value below 0.05 was California Housing/linear (p = 0.049), whose total time is under 0.1 s.

Training dominated total time (for example, 98 s of about 100 s for Covertype/Random Forest), and no training-time difference was significant (adjusted p ≥ 0.52). One of the eight preprocessing comparisons was significant: Covertype/Random Forest was 6.3% faster with Parquet (adjusted p = 0.026, r = −0.89). No prediction-time difference was significant.

### 4.4 Peak memory (RQ4, Fig. 6)

Parquet runs had a higher peak process memory in all eight groups (adjusted p ≤ 0.011):

- about 8 MB higher for Adult (+2–3%);
- about 11 MB higher for California Housing and Bike Sharing (+4–7%);
- about 267 MB higher for Covertype (linear: 1,497 → 1,764 MB, +17.8%; Random Forest: 2,041 → 2,309 MB, +13.1%).

The loaded DataFrames had the same deep memory size in both formats (for example, 243.8 MB for Covertype).

### 4.5 Predictive performance (RQ5, Fig. 7)

Predictions were bit-identical across formats and repetitions in all eight groups (one prediction hash per group), so every metric difference was exactly zero. Equivalence within the predefined margins therefore holds trivially, by the deterministic bound. Mean test performance:

- Adult: accuracy 0.851 (linear) and 0.855 (Random Forest).
- Covertype: accuracy 0.724 (linear) and 0.954 (Random Forest).
- California Housing: R² 0.576 (linear) and 0.805 (Random Forest).
- Bike Sharing: R² 0.681 (linear) and 0.929 (Random Forest).

## 5. Discussion

When the logical data is held exactly constant, the file format affects storage and, to a smaller extent, loading and memory. For these datasets and models, the identical DataFrames produced identical predictions and metrics across the measured pairs; this study did not compare serialized model objects. The practical question is therefore whether the loading and memory differences matter compared with the rest of the pipeline. In this setting they did not. The largest loading-time gap was about 0.08 s (Covertype), against 50–100 s of training, and no total-pipeline difference was detectable. Total pipeline time means loading + preprocessing + training; prediction time was measured separately and excluded.

The direction of the loading-time effect deserves caution. Single-threaded Parquet decoding was faster than pandas' C CSV parser for the small, purely numeric California Housing table and for Bike Sharing. It was slower for the 581k-row, 55-column integer Covertype table and for the string-heavy Adult table. A plausible explanation is the fixed per-file overhead of each reader together with the cost of converting Arrow data to pandas, which grows with data size. This study did not test that mechanism. PyArrow normally decodes in parallel, so the protocol's single-thread restriction (chosen to isolate the format from parallelism) probably disadvantages Parquet on the larger table.

The higher measured peak process memory for Parquet is consistent with a plausible mechanism: the Arrow table may exist alongside the pandas DataFrame during conversion, together with PyArrow's memory pool. This mechanism was not directly measured, and the roughly 267 MB extra on Covertype is only an observed coincidence with the 243.8 MB DataFrame size, not proof of cause. The peak working-set figures are approximate. For memory-constrained workflows this result may matter more than the loading-time differences.

The bit-identical predictions follow from the integrity guarantees in Section 3.2 and the deterministic estimators. They confirm that the pipeline compared the formats and nothing else. They do not show that format choice can never affect model results: different type inference (for example, CSV reading without an explicit missing-value policy) could change the data, and therefore the results.

## 6. Limitations

- **One machine and software stack.** Results come from a single Windows machine, storage device and software stack, recorded in one session. Repetitions capture run-to-run variability, not variation across hardware, so absolute timings and the direction of small effects may not transfer.
- **Warm cache only.** Cold-cache reads from slow storage, where the smaller Parquet files might matter most, were not measured.
- **Single-threaded readers by protocol.** Multi-threaded Parquet decoding was disabled.
- **Each run is a fresh process.** Small one-time reader costs are therefore included in every load time.
- **Approximate memory figures.** Peak memory is a process-level working-set measure.
- **Small datasets, whole-file reads.** Four small-to-medium datasets (at most 72 MB as CSV) were read in full. Column-subset reads, very wide or very large tables, and nested data were not tested.
- **Only pandas readers.** Polars, DuckDB and explicitly typed CSV reading are out of scope.
- **Ten pairs per group.** Exploratory results with all pairs in one direction are reported as significant after Benjamini–Hochberg correction, but the minimum attainable p-value limits how strongly any of them can be stated.
- **Adult Random Forest load outliers.** Adult Random Forest Parquet loading had two high outlier runs (approximately 0.100 s and 0.115 s) versus a Parquet median of approximately 0.035 s. They were retained in all statistics. The median paired difference remained small (approximately 0.0011 s), but these runs widened the bootstrap confidence interval upper bound.

## 7. Conclusion

For these four datasets, one Windows machine, warm-cache, single-threaded pandas/PyArrow execution, and Snappy-compressed Parquet, converting CSV to Parquet reduced storage by 57–90% and left predictions and metrics identical across the measured Logistic Regression/Linear Regression and Random Forest pairs. Loading effects were small and dataset-dependent, and no detectable effect on total pipeline time was observed. Total pipeline time means loading + preprocessing + training; prediction time was measured separately and excluded. Parquet cost a modest amount of approximate extra peak process memory. The observed case for Parquet in this scope rests on storage efficiency, not on faster training pipelines.

## Reproducibility statement

Code, configuration, split indices and metadata are available in the repository, and the exact commands are listed in the README. Every run record includes the configuration fingerprint, and each session file records package versions, hardware and data checksums.
