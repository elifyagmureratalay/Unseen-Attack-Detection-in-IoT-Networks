# Unseen Attack Detection in IoT Networks

## A Comparative Study of Machine Learning Models with Distribution Shift-Based Reliability Monitoring

**Course:** CMP656 - Advanced Computer and Network Security<br>
**Institution:** Hacettepe University  
**Project Type:** Doctoral Course Research Project  
**Status:** Experimental results available

## 1. Project Overview

This project investigates the generalization capabilities and
reliability of machine learning-based intrusion detection systems
(IDSs) in Internet of Things (IoT) networks.

Random Forest, XGBoost, and Isolation Forest are compared under
standard and leave-one-attack-family-out (LOAFO) evaluation scenarios.

Beyond conventional intrusion detection, the project investigates
whether feature distribution shifts and changes in model prediction
distributions can identify conditions associated with detection
performance degradation without requiring immediate access to
ground-truth labels.

The experimental framework includes controlled attack prevalence,
model-aware distribution shift monitoring, prediction-based monitoring,
hybrid monitoring, and repeated statistical evaluation.

## 2. Research Questions

- **RQ1:** How does intrusion detection performance change when
  an attack family is excluded from training?

- **RQ2:** How do supervised classifiers and benign-only anomaly
  detection compare in unseen attack detection?

- **RQ3:** Can distribution shift monitoring identify traffic
  batches associated with degraded IDS performance?

The third research question is further investigated through attack
prevalence analysis, model-aware monitoring, prediction-based
monitoring, and statistical reliability analysis.

## 3. Dataset

The project uses CICIoT2023, a publicly available IoT intrusion
detection dataset developed by the Canadian Institute for Cybersecurity.

### Raw Dataset

| Property | Value |
|---|---:|
| Selected CSV files | 103 |
| Raw records | 15,648,122 |
| Numerical traffic features | 39 |
| Attack types | 33 |
| Attack families | 7 |
| Benign traffic category | 1 |

The [source inventory](results/metrics/dataset_inventory.csv) describes
the selected subset. Its VulnerabilityScan file contains 373,351 records.
Table 3 of the [dataset paper](https://www.mdpi.com/1424-8220/23/13/5941)
reports 37,382. The reason for the difference is unresolved. Use the
inventory counts when interpreting this study.

### Attack Family Distribution

| Family | Source Files | Raw Records |
|---|---:|---:|
| Benign | 4 | 1,098,191 |
| BruteForce | 1 | 13,064 |
| DDoS | 52 | 9,367,300 |
| DoS | 17 | 3,461,370 |
| Mirai | 15 | 506,376 |
| Recon | 5 | 690,534 |
| Spoofing | 3 | 486,458 |
| Web | 6 | 24,829 |
| **Total** | **103** | **15,648,122** |

### Processed Dataset

A reproducible sampling and cleaning procedure produces a dataset
containing 387,711 records.

| Split | Records |
|---|---:|
| Training | 232,627 |
| Validation | 77,575 |
| Test | 77,509 |
| **Total** | **387,711** |

The dataset preserves attack-family labels, attack-type labels,
source-file identifiers, and source-row identifiers.

Experiment-specific overlap filtering may reduce these sample counts.

## 4. Machine Learning Models

| Model | Learning Approach | Training Data |
|---|---|---|
| Random Forest | Supervised classification | Benign and known attacks |
| XGBoost | Supervised classification | Benign and known attacks |
| Isolation Forest | Anomaly detection | Benign traffic only |

All IDS decision thresholds use labeled validation data, including
the threshold for Isolation Forest.

## 5. Experimental Methodology

The experimental pipeline consists of:

1. Dataset inventory and exploratory data analysis.
2. Source-aware train, validation, and test partitioning.
3. Stratified sampling and data cleaning.
4. Cross-split feature overlap analysis.
5. Machine learning model training.
6. Standard intrusion detection evaluation.
7. Leave-one-attack-family-out evaluation.
8. Baseline KS-based monitoring.
9. Low-FPR threshold sensitivity analysis.
10. Attack prevalence analysis.
11. Model-aware distribution shift monitoring.
12. Prediction-based and hybrid monitoring.
13. Reliability degradation analysis.
14. Multi-seed statistical evaluation.

Metadata and label information are excluded from model input features.

## 6. Detection Experiments

### 6.1 Standard Detection

Models are evaluated on held-out records from attack families
represented during training.

### 6.2 Unseen Attack Detection

Three attack families are individually excluded from training
and validation:

- Mirai
- Recon
- Web-based attacks

Known and unseen performance is additionally compared using
matching test records.

### 6.3 Threshold Sensitivity Analysis

Two IDS decision threshold selection strategies are evaluated:

- Maximum validation F1-score.
- Validation false positive rate constrained to 5%.

These experiments investigate the trade-off between attack
detection sensitivity and false alarms.

### 6.4 Attack Prevalence Analysis

Traffic batches are constructed with different attack prevalence levels.

| Attack Prevalence | Benign Samples | Attack Samples |
|---|---:|---:|
| 0% | 500 | 0 |
| 1% | 495 | 5 |
| 5% | 475 | 25 |
| 10% | 450 | 50 |
| 25% | 375 | 125 |
| 50% | 250 | 250 |

Each traffic scenario contains 16 batches of 500 observations.

Three attack-containing traffic conditions are considered:

- Known attacks.
- Unseen attacks.
- Mixed known and unseen attacks.

A separate benign-only condition is evaluated at 0% prevalence.

## 7. Distribution Shift-Based Reliability Monitoring

The monitoring framework investigates whether unlabeled traffic
and model-output distributions can indicate reduced IDS reliability.

### 7.1 Feature-Based Monitoring

The following Kolmogorov-Smirnov (KS) aggregation methods are
compared:

- Legacy Mean KS based on eight predefined features.
- Mean KS across all 39 features.
- Maximum KS.
- Feature importance-weighted KS.

Feature weights are derived using:

| Model | Feature Importance Method |
|---|---|
| Random Forest | Impurity-based importance |
| XGBoost | Gain-based importance |
| Isolation Forest | Anomaly score perturbation |

### 7.2 Prediction-Based Monitoring

Prediction-based monitoring evaluates distribution changes in:

- Attack probability scores.
- Prediction confidence scores.
- Decision margins.
- Isolation Forest anomaly scores.

Confidence-based monitoring is applied only to supervised classifiers.

### 7.3 Hybrid Monitoring

The hybrid monitoring method combines normalized feature-based
and prediction-based shift scores.

The hybrid normalization parameters are estimated exclusively
from permitted validation data.

### 7.4 Monitoring Baselines

Two simple baseline warning strategies are included:

- Always-warning.
- Never-warning.

### 7.5 Monitoring Threshold Calibration

Two warning threshold selection strategies are evaluated:

- Maximum validation warning F1-score.
- Validation false warning rate constrained to 5%.

The original KS study uses a validation-score 95th percentile if
calibration labels have only one class. In the extended study, maximum
warning F1 falls back to the 95th percentile of reference scores when
either class is absent. FWR calibration uses that fallback only when
there are no non-degraded batches.

## 8. Reliability Degradation Analysis

Reliability degradation is evaluated relative to validation-derived
reference performance.

The primary degradation targets are:

- Balanced accuracy loss.
- False positive rate increase.

The original KS study flags a batch as degraded if balanced accuracy
falls **more than** 0.05 below the validation median. Its Spearman
correlation compares KS with balanced accuracy, so a negative value
links larger shifts to poorer performance.

The extended study partitions permitted validation records within
each source file. The target shares are 40% for IDS threshold selection,
30% for reference performance and 30% for monitor calibration. A loss
of **at least** 0.05 from reference balanced accuracy or an increase
of at least 0.05 in FPR defines degradation for the respective target.
Spearman correlation now compares monitoring scores with loss, so a
positive value links larger shifts to greater degradation. Benign-only
batches contribute to FPR analysis and have undefined balanced accuracy.

The reliability quadrant analysis investigates four possible conditions:

| Condition | Distribution Shift | Performance Degradation |
|---|---|---|
| Stable | Low | No |
| Harmless shift | High | No |
| Silent failure | Low | Yes |
| Harmful shift | High | Yes |

Distribution shift is interpreted as a potential reliability signal,
not as direct evidence of an attack or performance failure.

## 9. Evaluation Metrics

### Intrusion Detection

- Accuracy
- Precision
- Recall
- F1-score
- False Positive Rate (FPR)
- False Negative Rate (FNR)
- Balanced Accuracy
- ROC-AUC
- Per-family recall

### Reliability Monitoring

- Warning precision
- Warning recall
- Warning F1-score
- False warning rate
- Warning AUROC
- Average precision (AP)
- Spearman correlation

Metrics that are undefined due to missing classes or zero
denominators are explicitly handled.

## 10. Statistical Evaluation

The reliability monitoring experiments are repeated using five
random seeds:

- 42
- 123
- 2026
- 7
- 99

The statistical evaluation includes:

- Mean performance.
- Standard deviation.
- Approximate 95% Monte Carlo confidence intervals.
- Paired monitoring method comparisons.
- Spearman rank correlation.
- Numerical reproducibility checks.

The evaluation includes 23,040 batch-level model and IDS threshold
evaluations across the five seeds.

The random seeds vary batch sampling rather than model training.
The confidence intervals therefore describe conditional sampling
variability, not uncertainty across independently trained models
or independently collected datasets.

## 11. Repository Structure

| Directory | Description |
|---|---|
| `data/raw/` | Original CICIoT2023 CSV files |
| `data/processed/` | Prepared training, validation, and test datasets |
| `notebooks/` | English walkthrough of the saved dataset and evaluation tables |
| `src/` | Core experimental and monitoring modules |
| `experiments/` | Detection and reliability experiment scripts |
| `tests/` | Synthetic unit tests and validation checks |
| `models/` | Locally trained model artifacts |
| `results/metrics/` | Original experimental results |
| `results/figures/` | Original experimental figures |
| `results/reliability/calibration/` | Monitoring calibration results |
| `results/reliability/metrics/` | Extended reliability evaluation results |
| `results/reliability/figures/` | Extended academic figures |

## 12. Installation

Run commands from the repository root. The pinned packages and the
saved-result checks were tested with Python 3.14.7 on Windows.

On Linux or macOS, create and activate the virtual environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows, use PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the pinned dependencies in the active environment.

```bash
python -m pip install -r requirements.txt
```

The dependency export includes [appnope 1.0.0](https://pypi.org/project/appnope/1.0.0/),
a macOS App Nap utility. The project does not import it directly.
On macOS, XGBoost may additionally require the OpenMP runtime.

```bash
brew install libomp
```

### Review the saved results without training

Run the tests and check the available artifacts before preparing any data.
The scripts also support package execution, for example
`python -m src.final_validation --skip-gitignored`.

```bash
python -m pytest -q tests
python src/final_validation.py --skip-gitignored
python src/final_reliability_validation.py --skip-gitignored
```

The flag skips only missing local splits, models or large batch tables.
Both validators check available files and report any omissions. A partial
check cannot establish that the raw data or fitted models reproduce the
saved results. The [exploration notebook](notebooks/01_data_exploration.ipynb)
reads only saved CSVs.

## 13. Dataset Preparation

Obtain the attack-specific feature CSVs from the
[CICIoT2023 dataset site](https://www.unb.ca/cic/datasets/iotdataset-2023.html).
For the reported splits, place exactly the 103 files listed in the
[original inventory](results/metrics/dataset_inventory.csv) under
`data/raw/`. Preserve the relative paths in `source_file`, original row
order and contents. For example, the first path is
`data/raw/Backdoor_Malware/Backdoor_Malware.pcap.csv`.
The merged, shuffled distribution cannot supply these source identities.

Preparation and experiment commands write to fixed paths. Save a separate
copy of the published tables and figures before a reproduction run.
In particular, the inventory and manifest scripts replace their input
references for later comparisons.

Optionally run `python src/inspect_dataset.py` to inspect column names,
missing values, infinities and duplicate rows. It replaces the six-file
`pilot_dataset_summary.csv` with a summary of every raw CSV it finds.
The following preparation steps do not require the pilot inspection.

```bash
python src/dataset_inventory.py
python src/create_split_manifest.py
python src/prepare_dataset.py
python src/validate_dataset.py
```

Compare the regenerated [split manifest](results/metrics/split_manifest.csv)
with the original, including the start and exclusive end of every block.
The prepared splits should contain 232,627 training, 77,575 validation and
77,509 test rows before experiment-specific overlap filtering.

## 14. Running the Experiments

### Phase 1: Original Detection and Monitoring Experiments

```bash
python experiments/standard_detection.py
python experiments/loafo_experiment.py
python experiments/ks_monitoring.py
python experiments/ks_extended_monitoring.py
python experiments/low_fpr_experiment.py
```

Generate figures and validate the original results. Strict validation
checks all 17 Phase 1 CSVs, figures 01 to 07, the three local Parquet
splits under `data/processed/` and 12 model files under `models/standard/`
and `models/loafo/`. The raw files are needed upstream for preparation.

```bash
python src/plot_results.py
python src/final_validation.py
```

### Phase 2: Extended Reliability Monitoring

```bash
python experiments/attack_prevalence_experiment.py
python experiments/model_aware_monitoring.py
python experiments/prediction_hybrid_calibration.py
python experiments/monitoring_comparison.py
python experiments/reliability_quadrant_analysis.py
```

### Phase 3: Multi-Seed Statistical Evaluation

```bash
python experiments/multi_seed_experiment.py
```

If the seed-42 comparison passes, this command writes the final
`multiseed_*.csv` tables directly. Proceed to paired analysis.

The recorded run followed a recovery path. A mismatch deliberately
raises `AssertionError` after saving the comparison and completed runs
under `results/reliability/metrics/reproducibility_diagnostics/`.
The [four affected rows](results/reliability/metrics/multiseed_numerical_discrepancies.csv)
are for Recon, Random Forest, `max_f1` and `margin_ks`. The largest
absolute Spearman difference is approximately 0.000103. Inspect the
diagnostics from the current run before continuing. Investigate other
failures separately.

For this specific discrepancy, run the finalizer before paired analysis.
It checks the repeated results against the original seed-42 warnings
and writes the finalized tables. Do not use archived diagnostics from a
previous run.

```bash
python experiments/finalize_multiseed_results.py
```

Once the tables are finalized, run the paired comparisons.

```bash
python experiments/paired_statistical_analysis.py
```

### Phase 4: Academic Figures and Final Validation

```bash
python src/plot_reliability_results.py
python src/final_reliability_validation.py
```

Strict reliability validation requires two local tables under
`results/reliability/metrics/`. The Phase 2 script
`monitoring_comparison.py` writes `monitoring_warning_results.csv`,
which the finalizer also needs. The subsequent
`reliability_quadrant_analysis.py` writes `reliability_quadrant_batches.csv`.
Both files are excluded from version control. Recreating them through
Phase 2 requires the prepared splits and trained LOAFO models.

## 15. Key Findings

### Standard Detection

| Model | Precision | Recall | F1-score | FPR |
|---|---:|---:|---:|---:|
| Random Forest | 85.88% | 95.28% | 90.34% | 44.82% |
| XGBoost | 86.03% | 95.28% | 90.42% | 44.28% |
| Isolation Forest | 82.11% | 90.61% | 86.15% | 56.49% |

In the [standard evaluation](results/metrics/standard_detection_results.csv),
XGBoost achieves the highest standard detection F1-score.
However, high false positive rates reveal important operational
reliability limitations.

### Unseen Attack Detection

- All three models achieve 100% Mirai recall under the original
  maximum-F1 threshold strategy.
- Recon and Web attacks present greater generalization challenges.
- Isolation Forest demonstrates competitive unseen attack detection
  despite being trained exclusively on benign data.
- With the [5% validation FPR constraint](results/metrics/low_fpr_results.csv),
  unseen Mirai recall ranges from 99.62% to 99.91%, Recon from 31.22%
  to 39.78% and Web from 7.44% to 22.07%. Observed test FPR across
  the 12 evaluations ranges from 7.99% to 11.41%.

### Reliability Monitoring

For balanced accuracy degradation under the extended 5% validation
FPR policy, [five-seed results](results/reliability/metrics/multiseed_monitoring_statistics.csv)
give mean KS a macro warning AUROC of 0.703 and the hybrid 0.604.
These averages weight the nine family/model contexts equally.
At the 5% validation FWR target, their macro warning recalls are
0.009 and 0.000 respectively. The two 5% targets govern different
decisions, classifying individual records and warning about batches.

- Distribution shift does not consistently correspond to
  detection performance degradation.
- Harmless distribution shifts and silent performance failures
  are both observed.
- Attack prevalence influences detection metrics and monitoring
  effectiveness.
- Feature importance weighting does not consistently improve
  monitoring performance.
- Hybrid monitoring does not consistently outperform simpler
  feature-based approaches.
- Validation-calibrated warning thresholds may fail to transfer
  reliably to held-out traffic.
- Monitoring scores can provide useful ranking information
  without necessarily producing effective operational warnings.

## 16. Research Contributions

The main contributions of this study are:

1. A reproducible framework for evaluating unseen IoT attack detection.
2. A comparative analysis of supervised and benign-only learning approaches.
3. A controlled evaluation of attack prevalence and traffic composition.
4. A comparative investigation of feature-based, model-aware,
   prediction-based, and hybrid reliability monitoring.
5. An empirical characterization of harmless distribution shifts
   and silent IDS performance failures.
6. A repeated statistical evaluation of monitoring effectiveness
   and its limitations.

The study does not propose a universally reliable intrusion
detection or distribution shift monitoring algorithm.

## 17. Limitations

- The experiments use a selected subset of CICIoT2023.
- Some attack types require within-file partitioning because of
  limited source files.
- Exact cross-split feature overlap removal does not eliminate
  all potential traffic dependencies.
- Univariate KS statistics may fail to capture multivariate shifts.
- Controlled offline batches do not fully represent real-time
  deployment conditions.
- Prediction confidence is not necessarily a calibrated measure
  of correctness.
- Only three attack families are individually withheld.
- The same underlying test pool is reused across sampling scenarios.
- Multi-seed evaluation measures batch-sampling variability
  rather than model-training uncertainty.
- No independent external dataset is used.

## 18. Reproducibility

The repository includes:

- Dataset inventory and split manifests.
- Data preparation and validation scripts.
- Documented model configurations.
- Monitoring calibration procedures.
- Fixed random seeds.
- Experimental result tables.
- Statistical comparisons.
- Academic figures in PNG and PDF formats.

Raw datasets, processed datasets, trained IDS models, and selected
large intermediate result files are excluded from version control.

These artifacts can be regenerated using the provided scripts.

Ground-truth labels are used for model development, validation,
and retrospective evaluation. The monitoring scores themselves
do not require ground-truth labels from incoming traffic batches.

## 19. References

1. Neto, E. C. P., et al. (2023). CICIoT2023: A Real-Time Dataset
   and Benchmark for Large-Scale Attacks in IoT Environment.
   Sensors, 23(13), 5941.
   https://doi.org/10.3390/s23135941

2. Canadian Institute for Cybersecurity. CICIoT2023 Dataset.
   https://www.unb.ca/cic/datasets/iotdataset-2023.html

3. CICIoT2023 UAG-IDS Benchmark.
   https://github.com/ahyurttakal/CICIoT2023-UAG-IDS-Benchmark

## 20. Academic Context

This repository was developed as part of CMP656 -
Advanced Computer and Network Security at Hacettepe University.
