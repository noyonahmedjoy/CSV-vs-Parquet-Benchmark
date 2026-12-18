# Beyond Storage Efficiency: CSV vs Parquet for Tabular Machine Learning

An empirical benchmark of how CSV and Snappy-compressed PyArrow Parquet affect data loading, preprocessing, model training, peak process memory, and predictive performance for Logistic Regression, Linear Regression, and Random Forest on one Windows machine. The measured scope is four datasets: Adult, Covertotype, California Housing, and Bike Sharing, using warm-cache, single-threaded pandas reads.

> **Status:** the full benchmark has been run once on a single Windows machine: 176 runs (160 measured + 16 warm-up), with no failures. The results below come from that run and apply only to that machine and configuration. The manuscript in `paper/` is a draft that has not been submitted or peer-reviewed.

## Research motivation

Parquet is often recommended over CSV because its files are smaller. Practitioners also care about loading, preprocessing, training, memory, and predictive results. This project measures those stages for four datasets and the configured Logistic Regression/Linear Regression and Random Forest models, with both formats produced from the same validated source data. It does not claim that the result represents every tabular ML workflow or hardware configuration.

## Research questions

1. **RQ1 – Storage:** How much smaller are Snappy-compressed Parquet files than equivalent CSV files for typical tabular ML datasets?
2. **RQ2 – Loading:** Does reading Parquet into a pandas DataFrame take a different amount of time than reading the equivalent CSV, under a warm OS file cache and single-threaded execution?
3. **RQ3 – Total pipeline time:** Does the file format measurably change total pipeline time for Logistic Regression/Linear Regression and Random Forest on the four datasets? Here, total pipeline time means loading + preprocessing + training; prediction time is measured separately and excluded.
4. **RQ4 – Memory:** Does the format change peak process memory?
5. **RQ5 – Predictive performance:** Are model predictions and metrics equivalent across formats within a margin fixed in advance?

## Experimental configuration (locked)

| Setting | Value |
|---|---|
| Scope | Adult, Covertype, California Housing, and Bike Sharing |
| Environment | Local Windows machine, CPU only |
| Datasets | 4 primary datasets |
| Formats | CSV, Parquet (PyArrow engine, Snappy compression) |
| Models | Linear (Logistic / Linear Regression), Random Forest |
| Repetitions | 1 warm-up + 10 measured runs per dataset × model × format |
| Split | 80/20, seed 42 (stratified for classification) |
| Parallelism | 1 thread (BLAS/OpenMP, PyArrow CPU and I/O pools, `n_jobs=1`) |
| Timing mode | Warm cache |
| Primary comparison | Paired CSV vs Parquet |

All settings live in [`configs/benchmark.yaml`](configs/benchmark.yaml). The locked values are also checked in code (`csv_parquet_benchmark.config.validate_locked_config`), so every script refuses to run if the configuration drifts from the protocol.

## Datasets

| Dataset | Source | Task | Target | Rows | Columns | Features used |
|---|---|---|---|---:|---:|---:|
| Adult Census Income | UCI ML Repository, id 2 | Binary classification | `income` | 48,842 | 15 | 14 (8 categorical) |
| Covertype | UCI ML Repository, id 31 | 7-class classification | `Cover_Type` | 581,012 | 55 | 54 |
| California Housing | scikit-learn / StatLib | Regression | `MedHouseVal` | 20,640 | 9 | 8 |
| Bike Sharing (hourly) | UCI ML Repository, id 275 | Regression | `cnt` | 17,379 | 14 | 12 (5 categorical) |

`student_success_dataset_1M.csv` (a synthetic dataset with 1M rows and two targets) is kept in `data/raw/` as an optional exploratory dataset. It is **excluded** from the primary experiment and is not processed by any script.

### Cleaning decisions

Each dataset has its own cleaning function in `src/csv_parquet_benchmark/datasets.py`; no generic rule is applied to all datasets. The raw files are never modified. Their SHA-256 checksums are recorded in `metadata/raw_checksums.json` and checked before and after every preparation, validation and benchmark step.

- **Adult.** Unknown values are encoded in two different ways in the raw export. A literal `?` appears in the rows from the original `adult.data` portion (rows 0–32,560): 4,262 cells. An empty field appears in the rows from the original `adult.test` portion: 2,203 cells. Both occur only in `workclass`, `occupation` and `native-country`, and both mean "unknown", so both are normalised to missing (6,465 missing cells in 3,620 rows). This explains the earlier audit discrepancy: pandas counted only the empty fields as missing. The test-portion labels have a trailing period (`<=50K.`, `>50K.`); these are mapped to `<=50K` and `>50K`. All 48,842 records are kept. The raw file has 29 exact duplicate rows; after normalisation there are 52. Duplicates are reported but **not removed**, which keeps the canonical row count. Duplicates that fall on both sides of the split affect both formats equally.
- **Covertype.** All 55 columns are integers with no missing values. The original column order (`Wilderness_Area1`, `Soil_Type1–40`, `Wilderness_Area2–4`) is preserved, and the 54 inputs are kept as `int64`. Class labels 1–7 and the 0/1 indicator columns are verified.
- **California Housing.** All 9 columns are `float64` with no missing values. All 8 non-target columns are numerical features.
- **Bike Sharing.** `casual` and `registered` add up to `cnt` and would leak the target. They are listed as excluded features, and the config validator refuses any configuration that would use them. The UCI export used here already lacks those columns. `dteday` is stored as an ISO date string but **excluded from the predictors**: `yr`, `mnth`, `weekday`, `holiday` and `workingday` already encode its calendar information, and as a 731-level identifier it would let the random split share day-level information between training and test rows. `season`, `mnth`, `hr`, `weekday` and `weathersit` are coded categories and are one-hot encoded.

### Format generation and integrity

Both files are written from the **same cleaned DataFrame**:

- **CSV:** UTF-8, no index, `\n` line endings, missing values written as empty fields and read back with `keep_default_na=False, na_values=[""]`. This makes the missing-value representation explicit, so strings such as `NA` are never misread as missing.
- **Parquet:** PyArrow engine, Snappy compression, no index; integer, float and string logical types are stored natively.

`scripts/validate_datasets.py` reloads both files with the exact readers the benchmark uses and checks each of them against a freshly cleaned source frame, and the two formats against each other. It checks row count, column count, names and order, logical schema, missing-value counts and positions, duplicate count, exact numerical values, exact categorical values, target values, and full `assert_frame_equal(check_exact=True)`. It also confirms that file checksums match the preparation manifest.

## Methodology

### Pipeline and timing boundaries

Each run executes in a **fresh, isolated Python process** (spawned with `max_tasks_per_child=1`). This gives an independent peak-memory reading for every run without a sampling thread.

| Measure | Boundary (`time.perf_counter()`) |
|---|---|
| `load_time_s` | `pd.read_csv` / `pd.read_parquet` call only: file → DataFrame |
| `preprocess_time_s` | `ColumnTransformer.fit_transform(X_train)` + `transform(X_test)` |
| `train_time_s` | `model.fit(X_train_transformed, y_train)` |
| `predict_time_s` | `model.predict(X_test_transformed)` (reported separately) |
| `total_time_s` | `load + preprocess + train` |

**Excluded from timing:** process start-up, library imports (the reader modules for the run's format are imported before the timer starts), configuration and split loading, feature/target selection, row subsetting by the stored split indices, metric computation and memory reads.

**Memory:** `peak_rss_mb` is the process peak working set (`psutil`'s `peak_wset` on Windows; `ru_maxrss` elsewhere), read once at the end of each run. `baseline_rss_mb` is read after imports and before loading, and `peak_rss_delta_mb` is the difference. These are approximate process-level measurements that include the interpreter and library footprint. `dataframe_memory_mb` records the deep memory usage of the loaded DataFrame.

### Preprocessing and models

scikit-learn `Pipeline` + `ColumnTransformer`, fitted on training rows only:

- Numerical: median imputation, plus `StandardScaler` for linear models only.
- Categorical: most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`, with dense output. Dense output is used because Random Forests on sparse matrices were several times slower in the pilot, and that cost has nothing to do with the file format.

| Task | Linear | Random Forest |
|---|---|---|
| Classification | `LogisticRegression(C=1.0, max_iter=1000, random_state=42)` | `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1)` |
| Regression | `LinearRegression(n_jobs=1)` | `RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=1)` |

No hyperparameters are tuned. Convergence warnings are counted for each run.

### Repetition design

For every dataset × model pair: one warm-up run per format, then 10 measured repetitions. Each repetition runs CSV and Parquet back to back, in an order shuffled with a seed for that dataset and model. This gives 4 datasets × 2 formats × 10 runs = **80 observations per model family** (160 measured runs in total). Every run uses the same stored split indices (`data/splits/*.npz`, digests in `metadata/splits.json`). Warm-up runs are recorded but excluded from all statistics.

### Statistical analysis

- Descriptive statistics for each dataset × model × format: n, mean, median, SD, 95% t-interval of the mean, min, max.
- **Paired tests:** a two-sided Wilcoxon signed-rank test on the Parquet − CSV differences across the 10 paired repetitions, with the matched-pairs rank-biserial correlation as the effect size and a 95% bootstrap CI of the median paired difference.
- **Multiple comparisons:** total pipeline time is the *primary* family (8 tests, Holm correction). Load, preprocessing, training and prediction time and peak RSS form a *secondary, exploratory* family (40 tests, Benjamini–Hochberg). With n = 10 pairs, the smallest possible exact two-sided Wilcoxon p-value is 0.00195. A Holm correction over all 48 tests could therefore never reach α = 0.05, which is why the families are separated in advance.
- Repetitions measure the variability of runs on one machine and one dataset. They are **not** independent datasets, so no claim is generalised across datasets from them.
- **Predictive equivalence:** margins are fixed in advance in the config (absolute 0.001 for accuracy, macro-F1 and R²; relative 0.1% for MAE and RMSE). If the paired differences have any variance, a paired TOST is used. If they are all identical (expected for deterministic models on identical data), a deterministic bound check is reported instead. Prediction hashes are also compared across formats.

## Results

**Test environment:** Windows 10 (build 19045), an Intel CPU with 4 physical cores (8 logical, family 6 model 94, 2.6 GHz) and 16 GB of RAM. Software: Python 3.11.18, pandas 3.1.1, PyArrow 26.0.1, scikit-learn 1.9.1, NumPy 2.4.6, SciPy 1.17.1. Every run was single-threaded with a warm file cache. All 8 dataset × model groups have 10 complete CSV/Parquet pairs. Full tables are in `results/processed/` and figures in `results/figures/`.

### RQ1 – Storage

| Dataset | CSV (MB) | Parquet (MB) | Reduction |
|---|---:|---:|---:|
| Adult | 5.03 | 0.50 | 90.0% |
| Covertype | 71.69 | 6.92 | 90.3% |
| California Housing | 1.81 | 0.77 | 57.2% |
| Bike Sharing | 0.90 | 0.09 | 89.6% |

California Housing compresses least because it consists entirely of high-precision floating-point values.

### RQ2 – Loading time (exploratory family, Benjamini–Hochberg adjusted)

| Dataset | Model run | CSV median (s) | Parquet median (s) | Δ median | Adjusted p | Rank-biserial r |
|---|---|---:|---:|---:|---:|---:|
| Adult | Linear | 0.0329 | 0.0373 | +13.4% | 0.087 | 0.75 |
| Adult | RF | 0.0330 | 0.0348 | +5.3% | 0.011 | 0.96 |
| Covertype | Linear | 0.345 | 0.438 | +26.9% | 0.049 | 0.82 |
| Covertype | RF | 0.301 | 0.383 | +27.2% | 0.011 | 0.96 |
| California Housing | Linear | 0.0191 | 0.0109 | −42.8% | 0.007 | −1.00 |
| California Housing | RF | 0.0201 | 0.0102 | −49.1% | 0.007 | −1.00 |
| Bike Sharing | Linear | 0.0179 | 0.0116 | −35.2% | 0.007 | −1.00 |
| Bike Sharing | RF | 0.0178 | 0.0118 | −34.0% | 0.007 | −1.00 |

The two formats load at different speeds, but which one is faster depends on the dataset. Single-threaded Parquet reading was faster for the two small, purely numeric-plus-date datasets and slower for Covertype (581k rows × 55 int64 columns) and Adult. In absolute terms every load took under 0.5 s.

### RQ3 – Total pipeline time (primary family, Holm adjusted)

| Dataset | Model | CSV median (s) | Parquet median (s) | Δ median | Wilcoxon W | p | Holm p |
|---|---|---:|---:|---:|---:|---:|---:|
| Adult | Linear | 1.456 | 1.388 | −4.7% | 25 | 0.846 | 1.000 |
| Adult | RF | 7.388 | 7.511 | +1.7% | 22 | 0.625 | 1.000 |
| Covertype | Linear | 50.33 | 51.86 | +3.0% | 14 | 0.193 | 1.000 |
| Covertype | RF | 101.1 | 98.94 | −2.1% | 16 | 0.275 | 1.000 |
| California Housing | Linear | 0.0915 | 0.0805 | −12.0% | 8 | 0.049 | 0.391 |
| California Housing | RF | 10.09 | 10.03 | −0.6% | 26 | 0.922 | 1.000 |
| Bike Sharing | Linear | 0.1496 | 0.1388 | −7.2% | 22 | 0.625 | 1.000 |
| Bike Sharing | RF | 11.20 | 11.04 | −1.5% | 15 | 0.232 | 1.000 |

No primary comparison was significant. Model training accounts for most of the total time, and the training-time differences were all non-significant (BH-adjusted p ≥ 0.52). Preprocessing differed in only one group: Covertype with Random Forest was 6.3% faster with Parquet (adjusted p = 0.026). Prediction times did not differ.

### RQ4 – Peak memory

In all 8 groups the Parquet runs had a higher peak process memory (BH-adjusted p ≤ 0.011, at least 9 of 10 pairs in the same direction):

- **Small datasets:** about 8–11 MB more (+2–7%).
- **Covertype:** about 267 MB more (1,497 → 1,764 MB for linear; 2,041 → 2,309 MB for Random Forest; +13–18%).

The loaded DataFrames themselves were the same size in both formats (for example, 243.8 MB for Covertype). The plausible explanation for the higher peak is that the Arrow table may exist alongside the pandas DataFrame during conversion, together with PyArrow's memory pool. This mechanism was not directly measured. Peak process memory is reported as an approximate Windows working-set measurement.

### RQ5 – Predictive performance

For these four datasets and the configured Logistic Regression/Linear Regression and Random Forest models, predictions were bit-identical across measured CSV/Parquet pairs and all 10 repetitions in every dataset-model group, and every metric difference was exactly 0. Every metric is therefore equivalent within the margins fixed in advance; with zero variance this is a deterministic bound check, not a TOST. Mean test metrics:

| Dataset | Linear | Random Forest |
|---|---|---|
| Adult | accuracy 0.851, macro-F1 0.780 | accuracy 0.855, macro-F1 0.790 |
| Covertype | accuracy 0.724, macro-F1 0.531 | accuracy 0.954, macro-F1 0.925 |
| California Housing | RMSE 0.746, R² 0.576 | RMSE 0.505, R² 0.805 |
| Bike Sharing | RMSE 100.4, R² 0.681 | RMSE 47.3, R² 0.929 |

### Interpretation

On this setup, choosing Snappy-compressed PyArrow Parquet over CSV saved 57–90% of storage across the four datasets. Across the measured CSV/Parquet pairs for these datasets and Logistic Regression/Linear Regression and Random Forest, predictions and metrics were identical. Its loading effect was small in absolute terms and could go either way, and no detectable total pipeline-time difference was observed. Total pipeline time means loading + preprocessing + training; prediction time was measured separately and excluded. Parquet also cost some extra approximate Windows peak process memory. Storage efficiency was the only consistently favorable difference observed. These conclusions are limited to one Windows machine, warm-cache, single-threaded pandas/PyArrow reads of whole files.

## Fresh-clone setup

A fresh clone does not include the ignored raw data, generated CSV/Parquet files, results, or figures. From an empty folder, run the setup commands in order:

```bash
git clone https://github.com/noyonahmedjoy/CSV-vs-Parquet-Benchmark.git
cd CSV-vs-Parquet-Benchmark
conda create -n csv-parquet python=3.11 -y
conda activate csv-parquet
pip install -r requirements.txt
pip install -e . --no-deps
```

The pinned dependencies are in `requirements.txt`. The editable install makes the `csv_parquet_benchmark` package importable from `scripts/` and `tests/`. `ucimlrepo` is included in `requirements.txt` and is needed by `scripts/download_datasets.py`.

## Usage

Run every command from the project root.

1. Download the raw data (only if `data/raw/` is empty):

```bash
python scripts/download_datasets.py
```

2. Clean the data and generate the CSV and Parquet files (also records the raw checksums):

```bash
python scripts/prepare_datasets.py
```

3. Validate CSV/Parquet integrity:

```bash
python scripts/validate_datasets.py
```

4. Generate the fixed train/test splits:

```bash
python scripts/generate_splits.py
```

5. Run the test suite:

```bash
python -m pytest
```

6. Run a pilot (one measured run per format, no warm-up, written to `results/raw/pilot/`):

```bash
python scripts/run_benchmark.py --pilot
```

7. Run the full benchmark (resumable; already completed run IDs are skipped):

```bash
python scripts/run_benchmark.py
```

8. Analyse the results and produce the figures:

```bash
python scripts/analyze_results.py
```

Add `--pilot` to analyse the pilot run instead. `--datasets adult bike_sharing` limits a run to a subset of datasets.

## Output structure

```text
metadata/                       small, tracked reproducibility metadata
  raw_checksums.json            SHA-256 of every raw file
  prepared_datasets.json        schema, profile, cleaning report, file checksums and sizes
  validation_report.json        per-dataset integrity check results
  splits.json                   split strategy, sizes and index digests
data/splits/*.npz               stored train/test row indices (tracked)
data/csv/, data/parquet/        generated datasets (ignored by Git)
results/raw/
  benchmark_runs.jsonl          one JSON record per run attempt (append-only)
  session_<id>.json             config, package versions, CPU/OS, file checksums
results/processed/              descriptive_statistics, paired_tests, predictive_equivalence,
                                prediction_identity, storage_comparison, dataset_level,
                                model_level, format_level, run_completeness (CSV)
results/figures/                01_file_size ... 07_model_performance (PNG, 300 DPI; Fig. 7 uses macro-F1 and R²)
```

## Reproducibility

- A single configuration file, with the locked values enforced in code. Each run record carries an `experiment_id` (a hash of the configuration), and the runner refuses to append to a results file from a different configuration.
- Raw-data checksums, generated-file checksums and split digests are checked before benchmarking.
- Every session records package versions, OS, CPU, memory and thread environment variables.
- Every attempt is appended and `fsync`-ed as soon as it finishes. Failed and interrupted runs are kept with their error message, and a resumed session repeats only measured runs that have no successful record.
- The format order inside each repetition is shuffled with a fixed seed, so a resumed run follows the same plan.

## Project structure

```text
configs/benchmark.yaml          central configuration
scripts/                        command-line entry points
src/csv_parquet_benchmark/      config, datasets (cleaning), conversion, validation, splits,
                                preprocessing, models, memory, benchmark, analysis, plotting
tests/                          pytest suite (does not run the benchmark)
paper/manuscript.md             manuscript draft
```

## Limitations

- One Windows machine, one storage device and one software stack. Absolute timings will not transfer to other hardware, and format differences may depend on the disk, the CPU and library versions.
- Warm-cache timing only. Cold-cache behaviour, which matters most for first reads from slow storage, is **not** measured.
- Single-threaded execution by design. PyArrow's multi-threaded Parquet decoding, a common practical advantage, is turned off to follow the 1-thread protocol.
- Each run is a new process, so one-time first-call costs inside each reader are included in every measurement. Module imports are excluded.
- Peak memory is an approximate process-level working-set figure that includes the interpreter and libraries.
- Four small-to-medium datasets (under 100 MB as CSV). Findings may not extend to much larger, wider or nested data, or to column-subset reads where Parquet's columnar layout matters most.
- Only pandas readers are tested, with default options apart from explicit missing-value handling. Polars, DuckDB and typed CSV reading are out of scope.
- Adult duplicate rows are kept and may fall on both sides of the split. This affects both formats identically.
- Adult Random Forest Parquet loading had two high outlier runs, approximately 0.100 s and 0.115 s, while the Parquet median was approximately 0.035 s. These runs were retained in all statistics. The median paired difference remained small, approximately 0.0011 s, but the bootstrap confidence interval upper bound was widened by these outliers.

## Citation

The paper has not been published or peer-reviewed. Until it is, please cite the software:

```bibtex
@software{csv_parquet_benchmark,
  title  = {Beyond Storage Efficiency: An Empirical Benchmark of CSV and Parquet for General-Purpose Tabular Machine Learning Workflows},
  author = {Noyon Ahmed Joy},
  year   = {2026},
  note   = {Software and experimental protocol; manuscript in preparation},
  url    = {https://github.com/noyonahmedjoy/CSV-vs-Parquet-Benchmark}
}
```

## Data sources

- Becker, B. & Kohavi, R. (1996). *Adult*. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20
- Blackard, J. (1998). *Covertype*. UCI Machine Learning Repository. https://doi.org/10.24432/C50K5N
- Pace, R. K. & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33, 291–297. Distributed via scikit-learn.
- Fanaee-T, H. (2013). *Bike Sharing*. UCI Machine Learning Repository. https://doi.org/10.24432/C5W894
