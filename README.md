# CMP656 IoT Intrusion Detection

IoT ağ trafiğinde saldırı tespiti, eğitimde görülmeyen saldırı ailelerinin değerlendirilmesi ve veri dağılımındaki değişimlerin izlenmesi için proje iskeleti.

| Dizin | İçerik |
| --- | --- |
| `data/raw/` ve `data/processed/` | Ham ve işlenmiş veri |
| `notebooks/` | Veri keşfi |
| `src/` | Veri yükleme, ön işleme, eğitim, değerlendirme ve dağılım izleme |
| `experiments/` | Standart tespit, LOAFO ve KS deneyleri |
| `results/metrics/` ve `results/figures/` | Deney metrikleri ve grafikler |
| `models/` | Eğitilmiş modeller |
| `tests/` | Proje testleri |


# Unseen Attack Detection in IoT Networks

## A Comparative Study of Machine Learning Models with Distribution Shift-Based Reliability Monitoring

**Course:** CMP656 – Advanced Computer and Network Security

## 1. Project Overview

This project investigates the ability of machine learning-based intrusion detection systems (IDS) to detect previously unseen attack families in Internet of Things (IoT) networks.

Random Forest, XGBoost, and Isolation Forest are compared under standard and leave-one-attack-family-out (LOAFO) evaluation scenarios. A lightweight distribution shift monitoring mechanism based on the Kolmogorov–Smirnov (KS) statistic is additionally evaluated to investigate whether changes in network traffic distributions are associated with reduced detection reliability.

## 2. Research Questions

- RQ1: How does intrusion detection performance change when an attack family is excluded from training?
- RQ2: How do supervised classifiers and benign-only anomaly detection compare in unseen attack detection?
- RQ3: Can KS-based distribution shift monitoring identify batches associated with degraded IDS performance?

## 3. Dataset

The project uses CICIoT2023, a publicly available IoT intrusion detection dataset.

The selected raw dataset consists of:

- 103 CSV files
- 15,648,122 records
- 39 numerical traffic features
- 33 attack types
- Seven attack families and benign traffic

A reproducible sampling procedure produces a dataset containing 387,711 records.

| Split | Records |
|---|---:|
| Training | 232,627 |
| Validation | 77,575 |
| Test | 77,509 |

The dataset preserves attack-family labels, attack-type labels, source-file identifiers, and source-row identifiers.

## 4. Methodology

The experimental pipeline includes:

1. Dataset inventory and exploratory data analysis.
2. Source-aware train, validation, and test partitioning.
3. Stratified sampling and data cleaning.
4. Cross-split feature overlap analysis.
5. Machine learning model training.
6. Standard intrusion detection evaluation.
7. Leave-one-attack-family-out evaluation.
8. KS-based distribution shift monitoring.
9. Extended monitoring with known and unseen attack batches.
10. Low-FPR threshold sensitivity analysis.

Metadata and label information are excluded from model input features.

## 5. Models

- Random Forest: Supervised binary classifier.
- XGBoost: Supervised gradient-boosted binary classifier.
- Isolation Forest: Anomaly detection model trained exclusively on benign traffic.

Decision thresholds are determined using validation data.

## 6. Experiments

### Standard Detection

Models are evaluated on held-out records from attack families represented during training.

### Unseen Attack Detection

Three attack families are individually excluded from training and validation:

- Mirai
- Recon
- Web-based attacks

Known and unseen performance is additionally compared on matching test records.

### Distribution Shift Monitoring

The KS statistic is computed across eight predefined numerical traffic features. The mean KS statistic is used as a lightweight shift indicator.

Warning thresholds and performance degradation criteria are determined using validation batches.

### Low-FPR Analysis

An additional experiment evaluates decision thresholds selected to constrain validation false positive rates to 5%.

## 7. Installation

Create and activate a Python virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

On macOS, XGBoost may additionally require the OpenMP runtime:

```bash
brew install libomp
```

## 8. Dataset Preparation

Download the CICIoT2023 feature CSV files from the official dataset website and preserve the attack-type folder structure under `data/raw/`.

Run:

```bash
python src/dataset_inventory.py
python src/create_split_manifest.py
python src/prepare_dataset.py
python src/validate_dataset.py
```

## 9. Running the Experiments

```bash
python experiments/standard_detection.py
python experiments/loafo_experiment.py
python experiments/ks_monitoring.py
python experiments/ks_extended_monitoring.py
python experiments/low_fpr_experiment.py
```

## 10. Generating Figures and Validating Results

```bash
python src/plot_results.py
python src/final_validation.py
```

## 11. Key Findings

- XGBoost achieves the highest overall F1-score in standard detection, with an F1-score of 90.42%.
- All three models successfully detect the held-out Mirai attack family with 100% recall under maximum-F1 thresholds.
- Unseen Recon and Web attacks present greater generalization challenges.
- Isolation Forest provides competitive unseen attack detection performance despite being trained exclusively on benign traffic.
- KS-based distribution shift measurements do not consistently predict IDS performance degradation.
- Restricting validation false positive rates substantially reduces detection recall for unseen Recon and Web attacks.
- Validation-based false positive rate constraints do not consistently transfer to held-out test traffic.

## 12. Limitations

- The experiments use a selected subset of CICIoT2023 rather than the complete dataset.
- Attack types with limited source files require within-file partitioning.
- Removing exact cross-split feature matches reduces duplication-related leakage risks but does not eliminate all potential traffic dependencies.
- Distribution shift monitoring uses univariate KS statistics and may not capture changes in multivariate feature relationships.
- Controlled traffic batches do not represent every possible real-world network condition.
- The extended monitoring and low-FPR experiments are supplementary analyses.

## 13. Reproducibility

The project uses a fixed random seed of 42, documented data partitioning, saved model configurations, experiment results, and dependency specifications.

Reproducing the reported sample counts requires the same selected source CSV files.

## 14. References

1. Neto, E. C. P., et al. (2023). CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment. Sensors, 23(13), 5941. https://doi.org/10.3390/s23135941

2. Canadian Institute for Cybersecurity. CICIoT2023 Dataset. https://www.unb.ca/cic/datasets/iotdataset-2023.html

3. CICIoT2023 UAG-IDS Benchmark. https://github.com/ahyurttakal/CICIoT2023-UAG-IDS-Benchmark