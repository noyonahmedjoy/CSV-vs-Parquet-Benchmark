# Beyond Storage Efficiency: An Empirical Benchmark of CSV and Parquet for Four Tabular Machine-Learning Datasets

*Draft manuscript. Not submitted, not peer-reviewed. All numbers come from the single benchmark run recorded in `results/raw/benchmark_runs.jsonl` and summarised in `results/processed/`.*

## Abstract

Apache Parquet is widely recommended over CSV for tabular data, mainly because its files are smaller. We measured whether that choice changes loading, preprocessing, training, total pipeline time, memory, or predictive results for four datasets (Adult, Covertype, California Housing, and Bike Sharing) on one Windows machine. CSV and Snappy-compressed PyArrow Parquet were each written from the same cleaned DataFrame and verified as logically identical. Logistic Regression/Linear Regression and Random Forest were trained on fixed 80/20 splits. Each run used an isolated single-threaded process with a warm file cache. One warm-up and ten paired, order-randomised repetitions were recorded per dataset, model, and format, giving 160 measured runs. Parquet reduced file size by 57–90% on these four datasets. Predictions and metrics were identical across all measured CSV/Parquet pairs for these datasets and models. No dataset-model combination showed a significant difference in total pipeline time (loading + preprocessing + training; prediction was measured separately and excluded from the total; Holm-adjusted p ≥ 0.39). Loading time differed significantly, but in both directions: Parquet was 34–49% faster on the two smallest datasets and 5–27% slower on Adult and Covertype, with all loads taking under 0.5 s. Peak Windows process memory was consistently higher with Parquet, by about 8–11 MB on small datasets and about 267 MB (13–18%) on Covertype. In this measured setting, the benefit was storage efficiency. It made no detectable difference to total pipeline time or to the measured predictions and metrics.

## 1. Introduction

Tabular machine-learning workflows begin with a practical storage decision. Comma-separated values remain ubiquitous because CSV is simple to inspect, exchange, and ingest with a wide range of tools. At the same time, CSV is a text representation: parsing it can require substantial CPU work, it carries little explicit schema, and it lacks the compression and internal organization that can reduce file size. Apache Parquet is a schema-bearing, compressed, columnar alternative. Its layout can reduce storage and support analytical access patterns, but reading Parquet requires a decoder and conversion into the in-memory structures used by statistical and machine-learning software. Consequently, smaller files do not necessarily imply a uniformly faster or less memory-intensive workflow.

Previous research has addressed this distinction across several levels. Column-oriented database systems and Parquet's lineage as a Dremel-derived format established the role of columnar layouts, compression, and encoding in analytical systems. Comparative studies have examined Hadoop and Spark engines, CSV, text, Avro, ORC, and Parquet, with results that depend on the engine, configuration, hardware, and workload. Larger end-to-end machine-learning studies have also tested file formats, including a recent clinical-data workflow that used GPU XGBoost and reported substantial input/output gains (Lee et al., 2026). These studies show that CSV-versus-Parquet behavior is important, but they do not establish that every result generalizes to a small, local, pandas-based tabular machine-learning pipeline.

The more specific gap addressed here is the comparison of the complete stages of a controlled classical tabular workflow. Storage reduction is readily measured by file size, but loading, preprocessing, and training are different operations, and they may respond differently to a format change. Prediction is also an independent stage because it occurs after the stored file has already been read and the transformed training data have been fitted. Likewise, format equivalence is not enough to describe a fair comparison: the two files must contain the same rows, columns, dtypes, categories, missing values, and row order. The benchmark therefore validates exact equivalence before timing paired runs. It also keeps the practical scope narrow by using one Windows machine, warm-file-cache timing, and single-threaded readers and estimators. The conclusions are thus suited to a local pandas workflow, rather than distributed processing, cold-cache storage, GPUs, or large-scale cloud analytics.

This study investigates five research questions. RQ1 asks how much smaller Snappy-compressed PyArrow Parquet files are than equivalent CSV files. RQ2 asks whether reading Parquet or CSV into a pandas DataFrame produces different loading times. RQ3 asks whether format choice changes total pipeline time, defined here strictly as loading + preprocessing + training. Prediction time is measured separately and is not included in this total. RQ4 asks whether the formats differ in approximate peak process memory. RQ5 asks whether predictive performance is equivalent across formats within the margins specified in advance.

The design uses four public datasets: Adult, Covertype, California Housing, and Bike Sharing. Adult and Covertype are classification tasks, while California Housing and Bike Sharing are regression tasks. Adult and Covertype have stratified 80/20 fixed splits; California Housing and Bike Sharing use random 80/20 fixed splits. Logistic Regression and Linear Regression represent the linear model family, and Random Forest represents the tree-based model family. Both formats are generated from the same cleaned DataFrame and checked with exact frame-equality validation. One warm-up run and ten measured repetitions are completed for every dataset-model-format combination. Each measured run executes in a freshly spawned process, and CSV and Parquet are presented in a randomly shuffled pair order within each repetition.

Pairwise format differences are analyzed within each dataset-model combination. Total pipeline time is the primary family of eight tests and uses Holm correction. Loading, preprocessing, training, prediction, and peak memory form a secondary exploratory family of 40 tests and use Benjamini–Hochberg correction. The unit of comparison is a paired repetition within a dataset-model combination. This design measures run-to-run variation on one system rather than variation across machines or independent datasets.

The headline findings are limited to the tested setting. Parquet files were 57–90% smaller than the corresponding CSV files across the four datasets. Loading was faster for the two numeric datasets but slower for Adult and Covertype. No dataset-model combination showed a significant difference in total pipeline time after the primary Holm correction. Parquet peak process memory was higher in all eight dataset-model groups, measured as an approximate Windows process working set. Across all measured pairs, predictions and metrics were identical for the datasets and models in the study. These observations do not establish model-object identity: the study compared predictions and predictive metrics, not serialized model parameters or internal model state.

The contribution of this paper is therefore modest and specific: it provides a reproducible, exact-equivalence comparison of CSV and Snappy-compressed PyArrow Parquet for four publicly available datasets and two classical model families, with explicit timing boundaries, fresh-process peak-memory measurements, paired repetitions, and multiplicity-controlled inference. It also separates storage, loading, preprocessing, training, prediction, peak memory, and predictive equivalence instead of combining format effects into an ambiguous end-to-end claim.

The remainder of the paper is organized as follows. Section 2 reviews prior columnar-storage, CSV-loading, file-format, machine-learning-pipeline, and benchmarking literature. Section 3 describes the datasets, format preparation, experimental design, timing boundaries, memory measurement, models, and statistical analysis. Section 4 presents the results. Section 5 discusses their interpretation, Section 6 states the limitations, Section 7 concludes, and Section 8 provides the reproducibility statement.

## 2. Related work

### 2.1 Columnar storage and the Parquet format

C-Store demonstrated the database consequences of column-oriented storage, including improved data placement and query execution for workloads that benefit from reading subsets of attributes (Stonebraker et al., 2005). This line of work established that layout alone can alter data-access costs, although C-Store was not a Parquet benchmark and therefore does not directly determine the behavior of pandas readers. Dremel, a system for interactive analysis of nested data at web scale, provides architectural lineage for modern columnar formats through its use of columnar encoding and distributed execution (Melnik et al., 2010). Dremel similarly does not establish the performance of the local Parquet reader used in this study.

Abadi et al. (2006) showed that compression and execution can be integrated within a column-oriented database system, allowing a format or storage layout to affect both the volume of data read and the amount of decoding work performed. Abadi et al. (2008) subsequently distinguished layout from implementation and argued that column-store-versus-row-store advantages cannot be explained solely by vertical partitioning. Their findings are relevant because they caution against attributing all differences to a file format while ignoring the execution engine, in-memory representation, and workload.

Recent format research continues to emphasize trade-offs rather than a universal ordering. Liu et al. (2025) reviewed analytical database data formats and identified performance trade-offs among formats and the costs associated with converting stored representations to in-memory structures. Zeng et al. (2023) empirically evaluated columnar storage formats and showed that smaller files do not automatically imply faster decoding. These findings are consistent with the possibility that a Parquet file can reduce storage while imposing fixed decoding or conversion costs. The present study does not decompose all of those mechanisms; it separates what can be observed at the file-read, preprocessing, training, prediction, memory, and total-pipeline boundaries.

### 2.2 CSV parsing and data loading

CSV loading is a parsing problem as well as a file-reading problem. Mühlbauer et al. (2013) described loading in main-memory database systems and showed that parser design, CPU cost, and parallelism can determine loading throughput. Their work is important for interpreting format comparisons because a CSV parser may benefit from CPU capabilities that differ substantially from those available to a single-threaded Pandas reader. It does not provide direct evidence for the local, one-thread protocol used here.

Ge et al. (2019) considered speculative distributed CSV parsing in a big-data analytics context. They identified parsing as a stage that can remain on the critical path even in a distributed Spark system. This is conceptually relevant to CSV loading, but the present work uses a local pandas process rather than distributed speculative parsing. The deliberate one-thread setting also means that its results do not measure the parallelism that can make either a CSV parser or a Parquet reader faster on another machine or engine.

### 2.3 File-format benchmarks

Plase et al. (2017) compared Avro and Parquet representations of HDFS data against text formats in Hadoop. Their work established that storage format can influence Hadoop workloads, but it did not isolate a pandas/PyArrow versus CSV workflow or a local CPU-only pipeline. Ivanov and Pergolesi (2020) compared ORC and Parquet with SQL-on-Hadoop engines and found that performance was dependent on engine and configuration. Their study also highlights Snappy compression as relevant to format behavior, although it did not assess the exact combination of pandas reads, Python preprocessing, and scikit-learn models studied here.

Belov et al. (2021) used Apache Spark to compare Avro, CSV, JSON, ORC, and Parquet storage formats. Their broader format comparison shows that engine and storage choice interact, but it is a distributed analytical benchmark rather than a classical tabular machine-learning benchmark. P. de Oliveira et al. (2022) analyzed Hadoop-Hive data warehouse configurations and reported that Parquet generally performed better than CSV. This result is informative but is also tied to Hive modeling, processing tools, and warehouse configuration. It does not test fixed 80/20 data splits, scikit-learn pipelines, fresh-process memory, or paired run repetition.

Lee et al. (2026) provide the closest prior end-to-end CSV-versus-Parquet comparison identified for this study. They evaluated 13.76 million clinical records in a precision-medicine workflow using GPU XGBoost and reported large input/output gains associated with Parquet. This is a much larger and more hardware-intensive study than the present benchmark. It differs in dataset scale, clinical data regime, GPU training, model family, storage system, and execution environment. It therefore establishes the importance of file format in one large-scale setting but does not determine the warm-cache, single-threaded behavior of Logistic Regression, Linear Regression, and Random Forest on the four datasets examined here.

### 2.4 Data loading in machine-learning pipelines

Mohan et al. (2021) analyzed data stalls in deep neural-network training and showed that storage, loading, and preprocessing can constrain accelerator utilization. Isenko et al. (2022) studied preprocessing and storage throughput in deep-learning pipelines and identified hidden trade-offs among data preparation, storage, and training throughput. These studies demonstrate that loading and preprocessing can be part of end-to-end performance, but they primarily address deep-learning data delivery and often incorporate GPUs or accelerator-oriented training regimes. The present study instead measures classical tabular models in isolated CPU processes. It also reports loading and preprocessing separately rather than assuming that all data-pipeline overhead must behave as a single bottleneck.

The narrower contrast is therefore intentional. This benchmark does not address DNN data stalls, GPU tensor transfer, distributed training, or cloud object storage. It asks whether format choice changes the observed stages of loading and preprocessing, the fit of Logistic Regression, Linear Regression, or Random Forest, and approximate process memory for four small-to-medium local datasets.

### 2.5 Benchmarking methodology and statistics

Raasveldt et al. (2018) identified common pitfalls in database performance testing, including unfair configurations, accidental warm or cold-cache differences, and incomplete reporting. These concerns motivate the locked configuration, exact format-equivalence validation, isolated processes, thread controls, fixed splits, and recorded session environment used here. Pineau et al. (2021) argued for stronger reproducibility reporting across machine-learning research. The present study follows that principle by retaining raw run records, session metadata, configuration fingerprints, checksums, split digests, and the analysis code. These practices increase traceability within the measured protocol, but they do not turn one Windows-machine result into evidence about every machine.

Demšar (2006) recommended non-parametric paired comparisons for statistical evaluation across multiple data sets. A Wilcoxon signed-rank test is used for the paired CSV-versus-Parquet differences in this study. Demšar's conceptual unit was the dataset in a classifier-comparison setting, whereas the unit here is a measured repetition within a dataset-model combination. The present analysis is therefore an adaptation to the available paired run repetitions, not a general claim of independent variation across datasets or classifiers.

The primary and secondary families address multiplicity explicitly. The primary family contains the eight total-pipeline comparisons and uses the sequential rejective procedure of Holm (1979). The secondary family contains 40 loading, preprocessing, training, prediction, and peak-memory comparisons and uses the false discovery rate procedure of Benjamini and Hochberg (1995). This separation is fixed before analysis rather than chosen after observing p-values. Bootstrap confidence intervals of median paired differences are reported alongside the signed-rank tests, and predictive margins are specified before testing.

The literature therefore supports the need to distinguish storage layout, decoding, engine, hardware, and pipeline stage. It does not support a general claim that Parquet is always faster or always preferable for local tabular machine learning. Prior work is strongest in analytical, distributed, or large-scale settings and in deep-learning pipeline bottlenecks. The gap addressed here is narrower: the exact equivalence of two local pandas inputs, the behavior of specific classical models under fixed splits, and paired measurements of loading, preprocessing, training, prediction, total pipeline time, and approximate peak memory on one controlled Windows system.

## 3. Materials and methods

### 3.1 Datasets

| Dataset | Task | Target | Rows | Columns | Features used |
|---|---|---|---:|---:|---:|
| Adult (UCI 2) | Binary classification | `income` | 48,842 | 15 | 14 (8 categorical) |
| Covertype (UCI 31) | 7-class classification | `Cover_Type` | 581,012 | 55 | 54 |
| California Housing (StatLib) | Regression | `MedHouseVal` | 20,640 | 9 | 8 |
| Bike Sharing, hourly (UCI 275) | Regression | `cnt` | 17,379 | 14 | 12 (5 categorical) |

Each dataset was cleaned with its own rules. Covertype was originally studied by Blackard and Dean (1999). Bike Sharing is described by Fanaee-T and Gama (2014). California Housing is distributed through scikit-learn (Pedregosa et al., 2011), whose implementation provides the StatLib-derived data described by Pace and Barry (1997). In Adult, unknown values appear as a literal `?` in the original training portion (4,262 cells) and as empty fields in the original test portion (2,203 cells). Both were normalised to missing, giving 6,465 missing cells in 3,620 rows. Income labels with a trailing period (`<=50K.`, `>50K.`) were mapped to the canonical labels. All rows were kept; the raw file has 29 exact duplicate rows, and 52 after normalisation. In Bike Sharing, `casual` and `registered` (which add up to the target) were excluded by configuration; they are absent from the source export used here. The date column `dteday` was excluded from the predictors because other columns already encode its calendar information, and as a 731-level identifier it would let the random split share day-level information between training and test rows. Covertype and California Housing needed no cleaning.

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

## 8. Reproducibility statement

Code, configuration, split indices and metadata are available in the repository, and the exact commands are listed in the README. Every run record includes the configuration fingerprint, and each session file records package versions, hardware and data checksums.

## References

Abadi, D. J., Madden, S. R., & Ferreira, M. C. (2006). Integrating compression and execution in column-oriented database systems. In *Proceedings of the 2006 ACM SIGMOD International Conference on Management of Data* (pp. 671–682). Association for Computing Machinery. https://doi.org/10.1145/1142473.1142548

Abadi, D. J., Madden, S. R., & Hachem, N. (2008). Column-stores vs. row-stores: How different are they really? In *Proceedings of the 2008 ACM SIGMOD International Conference on Management of Data*. Association for Computing Machinery. https://doi.org/10.1145/1376616.1376712

Belov, V., Tatarintsev, A., & Nikulchev, E. (2021). Choosing a data storage format in the Apache Hadoop system based on experimental evaluation using Apache Spark. *Symmetry, 13*(2), Article 195. https://doi.org/10.3390/sym13020195

Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B, 57*(1), 289–300. https://doi.org/10.1111/j.2517-6161.1995.tb02031.x

Blackard, J. A., & Dean, D. J. (1999). Comparative accuracies of artificial neural networks and discriminant analysis in predicting forest cover types from cartographic variables. *Computers and Electronics in Agriculture, 24*(3), 131–151. https://doi.org/10.1016/S0168-1699(99)00046-0

Demšar, J. (2006). Statistical comparisons of classifiers over multiple data sets. *Journal of Machine Learning Research, 7*(1), 1–30. https://jmlr.org/papers/v7/demsar06a.html

Fanaee-T, H., & Gama, J. (2014). Event labeling combining ensemble detectors and background knowledge. *Progress in Artificial Intelligence, 2*(2–3), 113–127. https://doi.org/10.1007/s13748-013-0040-3

Ge, C., Li, Y., Eilebrecht, E., Chandramouli, B., & Kossmann, D. (2019). Speculative distributed CSV data parsing for big data analytics. In *Proceedings of the 2019 International Conference on Management of Data* (pp. 883–899). Association for Computing Machinery. https://doi.org/10.1145/3299869.3319898

Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics, 6*(2), 65–70. https://www.jstor.org/stable/4615733

Isenko, A., Mayer, R., Jedele, J., & Jacobsen, H.-A. (2022). Where is my training bottleneck? Hidden trade-offs in deep learning preprocessing pipelines. In *Proceedings of the 2022 International Conference on Management of Data*. Association for Computing Machinery. https://doi.org/10.1145/3514221.3517848

Ivanov, T., & Pergolesi, M. (2020). The impact of columnar file formats on SQL-on-Hadoop engine performance: A study on ORC and Parquet. *Concurrency and Computation: Practice and Experience, 32*(5), Article e5523. https://doi.org/10.1002/cpe.5523

Lee, J., Hwang, S., & Lee, K. H. (2026). Scalable and privacy-conscious end-to-end processing of large-scale clinical data for precision medicine: Empirical evaluation study. *JMIR Medical Informatics, 14*, Article e83487. https://doi.org/10.2196/83487

Liu, C., Pavlenko, A., Interlandi, M., & Haynes, B. (2025). Data formats in analytical DBMSs: Performance trade-offs and future directions. *The VLDB Journal, 34*, Article 30. https://doi.org/10.1007/s00778-025-00911-1

Melnik, S., Gubarev, A., Long, J. J., Romer, G., Shivakumar, S., Tolton, M., & Vassilakis, T. (2010). Dremel: Interactive analysis of web-scale datasets. *Proceedings of the VLDB Endowment, 3*(1), 330–339. https://doi.org/10.14778/1920841.1920886

Mohan, J., Phanishayee, A., Raniwala, A., & Chidambaram, V. (2021). Analyzing and mitigating data stalls in DNN training. *Proceedings of the VLDB Endowment, 14*(5), 771–784. https://doi.org/10.14778/3446095.3446100

Mühlbauer, T., Rödiger, W., Seilbeck, R., Reiser, A., Kemper, A., & Neumann, T. (2013). Instant loading for main memory databases. *Proceedings of the VLDB Endowment, 6*(14), 1702–1713. https://doi.org/10.14778/2556549.2556555

P. de Oliveira, B. F., O. Valente, A. S., Victorino, M., Ribeiro, E., & Holanda, M. (2022). Analysis of the influence of modeling, data format and processing tool on the performance of Hadoop-Hive based data warehouse. *Journal of Information and Data Management, 13*(3). https://doi.org/10.5753/jidm.2022.2516

Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters, 33*(3), 291–297. https://doi.org/10.1016/S0167-7152(96)00140-X

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research, 12*(85), 2825–2830. https://jmlr.csail.mit.edu/papers/v12/pedregosa11a.html

Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d’Alché-Buc, F., Fox, E., & Larochelle, H. (2021). Improving reproducibility in machine learning research. *Journal of Machine Learning Research, 22*(164), 1–20. http://jmlr.org/papers/v22/20-303.html

Plase, D., Niedrite, L., & Taranovs, R. (2017). A comparison of HDFS compact data formats: Avro versus Parquet. *Mokslas – Lietuvos Ateitis / Science – Future of Lithuania, 9*(3), 267–276. https://doi.org/10.3846/mla.2017.1033

Raasveldt, M., Holanda, P., Gubner, T., & Mühleisen, H. (2018). Fair benchmarking considered difficult: Common pitfalls in database performance testing. In *Proceedings of the Workshop on Testing Database Systems*. Association for Computing Machinery. https://doi.org/10.1145/3209950.3209955

Stonebraker, M., Abadi, D. J., Batkin, A., Chen, X., Cherniack, M., Ferreira, M., Lau, E., Lin, A., Madden, S., O’Neil, E. J., O’Neil, P. E., Rasin, A., Tran, N., & Zdonik, S. B. (2005). C-Store: A column-oriented DBMS. In *Proceedings of the 31st VLDB Conference* (pp. 553–564).

Zeng, X., Hui, Y., Shen, J., Pavlo, A., McKinney, W., & Zhang, H. (2023). An empirical evaluation of columnar storage formats. *Proceedings of the VLDB Endowment, 17*(2), 148–161. https://doi.org/10.14778/3626292.3626298
