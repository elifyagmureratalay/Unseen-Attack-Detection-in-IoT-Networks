# CMP656 IEEE report corrections

Review of the eight-page draft `CMP656_IEEE_Extended_Final_Report.pdf`, 13 December 2026

Page numbers refer to the original PDF. Search for the short text in each instruction. Paste the quoted replacements into the manuscript and retain the existing section numbers. The two Web correlations in Table VII are the only numerical changes to the results tables. All other table edits clarify the population, operating point or interpretation.

## Page 1

### Author line and document properties

Replace the full line containing `[Team Member Name]` and center it below the title.

> Elif Yağmur Eratalay and Ercan Coş

Use the same names in the document's Author property. The proposal lists both authors on page 1. The PDF metadata lists only Yagmur Eratalay. Check that **ğ** and **ş** survive export and text extraction.

### Abstract

Replace the passage from `At a validation` through `for these methods.` Keep the next sentence about harmless shifts and silent failures.

> With a validation false positive rate (FPR) limit of 5%, unseen recall ranged from 7.44% to 22.07% for Web and from 99.62% to 99.91% for Mirai. Test FPR across 12 evaluations ranged from 7.99% to 11.41%. We then compared feature, model-output and hybrid Kolmogorov-Smirnov (KS) monitors across five batch-sampling seeds, holding models and calibration fixed. Under the extended 5% validation FPR policy, mean KS and the hybrid achieved macro AUROCs of 0.703 and 0.604 for identifying batches with a balanced accuracy loss of at least 0.05. At a separate 5% validation false warning rate target, their macro warning recalls were 0.009 and 0.000, respectively.

**Evidence.** [Phase 1 low-FPR results](../../results/metrics/low_fpr_results.csv) give the record-level ranges. [Five-seed monitoring statistics](../../results/reliability/metrics/multiseed_monitoring_statistics.csv) give the batch-level results for nine family and model combinations. Threshold calibration differs between these studies.

### Section I. Scope of a warning

Replace the sentence beginning `Our study is an offline`.

> We evaluate whether an unlabeled batch score identifies degradation in that same batch. The offline design measures neither advance warning time nor detection of previously unknown exploits. An unseen family is one excluded from fitting and calibration.

**Evidence.** The [batch evaluation](../../experiments/monitoring_comparison.py) compares a warning and a degradation label with the same batch identifier. The [sampler](../../src/batch_generator.py) randomizes records within each scenario. There is no future prediction horizon.

## Page 2

### Section III.A. Source selection and Table I

Replace the paragraph beginning `We downloaded the attack-specific`.

> We selected 103 attack-specific and benign CSV files from CICIoT2023 [1], [2], preserving their relative paths and row order. The selected files contain 15,648,122 records (approximately 3.02 GB) and cover 33 attack types plus benign traffic. Each attack type contributes at most five files. Table I reports counts for this selection. The file paths and row counts are listed in dataset_inventory.csv.

**Evidence.** The [inventory](../../results/metrics/dataset_inventory.csv) and [type summary](../../results/metrics/attack_type_summary.csv) document the selection. A complete dated release listing would be needed to support the original claim that all available files for certain families were selected. The [inventory code](../../src/dataset_inventory.py) divides bytes by 1024². The rounded file sizes sum to 2,876.75 MiB, about 2.81 GiB or 3.02 GB.

### Section III.C. Source overlap and Table II

Replace the sentence beginning `Source-aware partitioning reduces`.

> Of the 103 source files, 86 appeared in one partition only. Two files spanned two partitions, and 15 spanned all three. Every Recon and Web file was divided into disjoint row ranges. Distinct rows from the same capture may remain statistically dependent.

**Evidence.** The [split manifest](../../results/metrics/split_manifest.csv) contains 135 ranges. Grouping by source file and counting distinct splits gives the three counts above. [Table II inputs](../../results/metrics/sampling_summary.csv) describe the sampled rows before experiment-specific filtering.

### Section III.D. Leakage controls, continuing onto page 3

Replace the paragraph beginning `Structural validation confirms` through `are not ruled out.`

> We excluded attack type, attack family, label, source file and source row from the 39 model inputs. No pair of source file and row identifiers occurred in multiple partitions. Before filtering, 168 validation rows matched training feature hashes. Of the test rows, 281 matched training hashes and 92 matched validation hashes. These pairwise counts overlap. We retained training rows, removed validation matches to training, then removed test matches to training or retained validation. Standard detection used 232,627 training, 77,407 validation and 77,163 test rows. For each LOAFO run, we excluded the held-out family from training and validation before filtering.

**Evidence.** The [audit](../../results/metrics/leakage_audit.csv) distinguishes matching rows from distinct shared hashes (163, 262 and 85). Each [standard confusion matrix](../../results/metrics/standard_detection_results.csv) totals 77,163, so 346 of 77,509 prepared test rows were excluded. The [loader](../../src/data_loader.py) controls removal order. The [dataset validator](../../src/validate_dataset.py) prints constant features but does not assert that none exist. Retain that claim only with the corresponding run output.

## Page 3

### Section IV.B. Matched versus standalone samples

Replace the sentence beginning `Known versus unseen comparisons`.

> Table V uses all eligible LOAFO test records. For Fig. 1, we joined the standard and LOAFO predictions by source file and row. The matched sets contain 29,956 records for Mirai, 29,945 for Recon and 24,812 for Web, including benign traffic. Recall uses only the attack records in each matched set.

**Evidence.** Compare [standalone test sizes](../../results/metrics/loafo_results.csv) of 29,978, 29,973 and 24,827 with [matched sample counts](../../results/metrics/known_vs_unseen_comparison.csv). The [one-to-one join](../../experiments/loafo_experiment.py) preserves matched record identities.

### Section IV.C. Phase 1 correlation

After `KS and BA are reported.` insert the following sentence.

> In both Phase 1 KS experiments, a negative Spearman correlation associates higher shift scores with lower balanced accuracy (BA).

**Evidence.** The [30-batch](../../experiments/ks_monitoring.py) and [54-batch](../../experiments/ks_extended_monitoring.py) experiments correlate KS directly with BA. Both define degradation as a drop **greater than** 0.05 from median validation BA. Keep the original signs.

### Section IV.E. Calibration and sampling units

Replace the passage from `The original maximum-F1` through `which protocol is used.`

> Phase 1 used all permitted validation records to select each IDS threshold. In the extended protocol, we recalibrated both the maximum-F1 and 5% FPR thresholds on the 40% IDS subset. The other two subsets supplied the performance reference and the monitor calibration data. The held-out family contributed to none of these steps.

Replace the passage from `This yields 256` through `4,849).`

> The five positive prevalences and three traffic mixtures define 15 attack-containing scenarios. A benign-only scenario brings the total to 16. Each scenario contributes 16 batches per held-out family and seed. Across three families and five seeds, the resulting 3,840 batch identifiers each occur under three models and two IDS policies, yielding 23,040 evaluations. We sampled without replacement within a scenario. Records may recur across scenarios and seeds. The largest unseen-only scenario required 4,000 attack records.

**Evidence.** See the [validation split](../../src/reliability_data.py), [calibration roles](../../src/reliability_config.py) and [batch identifiers](../../results/reliability/metrics/multiseed_detection_results.csv). The 4,849 Web attacks are the Phase 1 LOAFO true positives plus false negatives. Direct verification of the extended source pool requires the processed data.

## Page 4

### Section IV.E. Calibration denominators and correlation direction

Replace the passage from `Warning thresholds maximize` through `prospective FWR.`

> Of the 71 calibration batches, 60 contain attacks and support BA evaluation. All 71 support FPR evaluation. We select the warning cutoff either by maximizing warning F1 or by limiting the fraction of non-degraded batches flagged to 5%. The first rule falls back to a cutoff just above the 95th percentile of reference scores when either class is absent. The second uses that fallback only when no non-degraded batch is available.

Replace `Scores are correlated with performance loss` and the rest of that sentence.

> In the extended protocol, a positive Spearman correlation associates a higher monitor score with a larger BA loss or FPR increase. For each target, a change of at least 0.05 in the adverse direction counts as degradation.

**Evidence.** [Calibration batches](../../src/calibration_batches.py), [cutoff rules](../../src/monitoring_calibration.py) and [loss correlations](../../src/reliability_evaluation.py) define these denominators and directions. Benign-only batches lack attack recall and hence BA.

### Section V.A. Timing paragraph below Table IV

Replace the paragraph beginning `Recorded standard fit times`.

> Using the configurations in Section IV.A with 39 features and n_jobs = -1, RF and XGB trained on 232,627 records and IF on 59,995 benign records. Their respective fit times were 4.147, 0.757 and 0.198 s. Scoring and thresholding 77,163 test records took 0.091, 0.012 and 0.380 s. These single-run measurements describe different training workloads and do not establish deployment latency.

**Evidence.** [Recorded times](../../results/metrics/standard_detection_results.csv), [timing boundaries](../../experiments/standard_detection.py) and [model settings](../../src/train_models.py). The saved table does not identify the original hardware.

## Page 5

### Section V.B. Figure 1 and matched recall

Replace the caption beginning `Fig. 1. Matched-record`.

> Fig. 1. Attack recall on matched test records with each family included or withheld during development. In both settings, we chose each detector's threshold by maximizing F1 on the permitted validation data.

Replace the sentence beginning `IF uses the same benign`.

> IF uses the same benign training population in both settings. The permitted labeled validation set changes when a family is withheld, so threshold recalibration can change recall even on identical test records.

**Evidence.** The [paired results](../../results/metrics/known_vs_unseen_comparison.csv) give recall losses of 0 percentage points for Mirai, 5.50 to 7.68 for Recon and 4.49 to 9.08 for Web. The [training routine](../../src/train_models.py) restricts IF fitting to benign records. The fitted model files are unavailable for a direct equality check.

### Sections V.C and V.D. Tables VI and VII

Replace the heading `Extended reliability monitoring` with **Phase 1 KS monitoring on known and unseen batches**. Keep the 30-batch Table VI and the 54-batch Table VII distinct from the later 40%/30%/30% validation protocol.

In Table VII, replace only the two Web cells in the final column. Round the [original Spearman values](../../results/metrics/ks_extended_results.csv) directly to three decimal places.

| Row | Find | Saved correlation | Paste |
|---|---|---:|---:|
| Web RF | `+.074` | +0.07345569608134947 | **+0.073** |
| Web IF | `+.341` | +0.34045554333584144 | **+0.340** |

Keep Web XGB at +0.104. Keep all nine rows in one column or label the repeated header **TABLE VII (CONTINUED)**. Add this note below Table VII.

> Each run includes 30 unseen-family batches and 24 known-family batches. The coefficient ρ compares mean KS with BA. FWR is undefined when every batch is degraded.

**Evidence.** The [primary results](../../results/metrics/ks_monitoring_results.csv) and [supplementary batches](../../results/metrics/ks_extended_batches.csv) distinguish class absence from zero errors. For example, Mirai IF in Table VI has no degraded batches, so warning recall is undefined despite 30 warnings.

### Section V.E. Figure 2 and Table VIII

Replace the caption beginning `Fig. 2. Unseen recall`.

> Fig. 2. Phase 1 unseen attack recall with thresholds chosen for maximum validation F1 or a validation FPR of at most 5%. The 5% constraint applies to validation traffic. Observed test FPRs appear in Table VIII.

**Evidence.** Use [Phase 1 threshold sensitivity](../../results/metrics/low_fpr_results.csv). The [extended prevalence summary](../../results/reliability/metrics/prevalence_summary.csv) uses recalibrated thresholds. Its 10% prevalence slice supplies repository figure 09 and cannot replace Fig. 2.

## Page 6

### Section V.F. Table IX and Figure 3

Replace the sentence beginning `Table IX averages` across the page 5 to 6 break.

> Each entry in Table IX is the arithmetic mean of 240 batch metrics at a fixed held-out family and prevalence, covering 16 unseen-only batches, three models and five sampling seeds. We compute F1 separately for each batch before averaging.

Replace the caption beginning `Fig. 3. Mirai metrics`.

> Fig. 3. Mean F1, balanced accuracy and recall for unseen Mirai batches at five positive attack prevalences under the extended 5% validation FPR policy. Each point averages three detectors and five sampling seeds as in Table IX.

**Evidence.** Filter [five-seed detection results](../../results/reliability/metrics/multiseed_detection_results.csv) to `condition=unseen` and `threshold_method=fpr_5_percent`. Group by held-out family and prevalence. The [repository plotting script](../../src/plot_reliability_results.py) uses pooled seed-42 metrics for figure 08. Keep the report's five-seed chart. Match the size of its 12 pt caption to the approximately 8 pt captions of Figs. 1 and 2, and check axis labels at final column width.

### Sections V.G and V.H. Table captions

Replace each caption after its table number. Use the final row on page 7.

| Table | Find | Replacement caption |
|---|---|---|
| X | `FIVE-SEED MACRO WARNING METRICS` | Five-seed macro metrics for BA degradation at the 5% validation IDS FPR target, with maximum warning F1 calibration |
| XI | `WARNING METRICS AT VALIDATION FWR TARGET` | Five-seed macro metrics for BA degradation at the 5% validation IDS FPR target and 5% validation FWR target |
| XII | `MEAN KS QUADRANTS AT SEED 42` | Mean KS quadrants for BA degradation at seed 42, with the 5% validation IDS FPR target and maximum warning F1 calibration |
| XIII | `HYBRID MINUS MEAN KS AUROC` | Paired warning AUROC differences for BA degradation at the 5% validation IDS FPR target, hybrid minus mean KS |

Below Tables X and XI, add this note to define the asterisk and the averaging unit.

> \* Confidence KS covers six supervised model and family combinations. The other methods cover nine combinations. We average defined seed estimates within each combination, then weight the combinations equally. N/A denotes an undefined metric.

Replace the two sentences beginning `Confidence KS achieves` and `Prediction KS averages`.

> Among the same six supervised combinations, confidence KS yielded a mean AUROC of 0.744 and mean KS yielded 0.681. Across all nine combinations, prediction KS and margin KS yielded 0.509 and 0.448, respectively.

In Table X, change `AUC` to **AUROC**. In Tables X and XI, change `Score KS` to **Prediction KS** to match Section IV.E. Replace the sentence beginning `Mean KS obtains` with the following.

> With maximum warning F1 calibration, mean KS attained warning recall of 0.964 and FWR of 0.819. Its macro F1 and that of always warning both round to 0.547. At the 5% validation FWR target, the mean KS test recall and FWR fell to 0.009 and 0.023, respectively.

**Evidence.** In the [monitoring statistics](../../results/reliability/metrics/multiseed_monitoring_statistics.csv), select `threshold_method=fpr_5_percent` and `degradation_target=balanced_accuracy`. Table X uses `max_warning_f1`, Table XI uses `fwr_5_percent`, and [Table XII](../../results/reliability/metrics/reliability_quadrant_summary.csv) uses `mean_ks` and `max_warning_f1` at seed 42. The unrounded macro F1 estimates for mean KS and always warning are approximately 0.54700 and 0.54733.

### Section V.G. Single-class calibration

Replace the sentence beginning `The FPR target remains`.

> For the FPR-increase target, 115 of 138 monitor configurations had no degraded calibration batches. In these configurations, the maximum warning F1 strategy used the reference quantile. The FWR strategy still used the available non-degraded batches.

**Evidence.** Combine the [feature thresholds](../../results/reliability/calibration/feature_monitoring_thresholds.csv) and [prediction and hybrid thresholds](../../results/reliability/calibration/prediction_hybrid_thresholds.csv). Count each FPR-target configuration only once per strategy. All 138 BA-target configurations had both calibration classes.

## Page 7

### Section V.H. Quadrants, prevalence and Spearman correlations

Replace the sentence beginning `The quadrant names describe`.

> A harmless shift is a warning without measured degradation. A silent failure is degradation without a warning. A harmful shift denotes concurrent warning and degradation. These categories describe agreement under fixed thresholds and do not establish that shift caused the loss.

Replace the full paragraph beginning `Across the five seeds, mean KS AUROC`, including the phrase `Pooled macro Spearman`.

> Under the policy in Table X, mean KS achieved warning AUROCs of 0.594, 0.790, 0.909, 0.890 and 0.652 at 1%, 5%, 10%, 25% and 50% attack prevalence, respectively. At each prevalence we evaluated 48 batches per family, model and seed across the three traffic mixtures. Of 45 such groups, 45, 32, 32, 30 and 30 contained both degradation classes and contributed to the respective AUROC means. All 45 groups contributed to each mean FWR, yielding 0.996, 0.943, 0.733, 0.430 and 0.969. The changing set of eligible groups limits comparisons across prevalences.
>
> Across all positive prevalences, we computed Spearman's ρ between mean KS and BA loss within each family, model and seed. Averaging these coefficients over five seeds and then over nine family and model combinations gave 0.291. The three Mirai combinations had negative mean correlations, whereas all Recon and Web combinations had positive means.

**Evidence.** [Prevalence-specific results](../../results/reliability/metrics/multiseed_by_prevalence.csv) provide separate counts of defined AUROC and FWR values. The [overall statistics](../../results/reliability/metrics/multiseed_monitoring_statistics.csv) supply the within-context coefficients. The mean of the 45 correlation coefficients is 0.291.

### Section V.I. Table XIII and sampling uncertainty

Below Table XIII, add the following note.

> Each row pairs five sampling seeds. We report the maximum warning F1 configuration. The alternative 5% validation FWR policy yields the same AUROC differences because it changes only the binary warning cutoff.

Replace the passage from `The hybrid underperforms` through `multiplicity adjustment.`

> The hybrid's mean AUROC was lower than that of mean KS in eight of nine combinations. For Web RF, the difference was -0.004 and the 95% Monte Carlo interval spanned zero [-0.061, +0.054]. Web XGB yielded the only positive mean difference, +0.075 [+0.003, +0.147]. These intervals summarize variation across five paired sampling seeds with the dataset, models and calibration fixed. They exclude variation due to retraining or independent traffic collection. We made no adjustment for multiple comparisons.

**Evidence.** The [paired table](../../results/reliability/metrics/paired_monitoring_comparison.csv) compares `hybrid` with `mean_ks` on `warning_auroc`. Use the Table X filter once. The same continuous scores appear under both warning policies, so the AUROC differences are identical. The [interval calculation](../../experiments/paired_statistical_analysis.py) uses the mean difference plus or minus the 97.5th percentile of Student's t with four degrees of freedom times the sample standard deviation divided by √5.

### Section V.I. Seed-42 numerical agreement

Replace the passage beginning `Seed-42 repetition` through `bitwise reproducibility.`

> At seed 42, all 4,608 paired evaluations agreed on detection confusion counts and degradation labels. Reapplying the frozen cutoffs to the two saved sets of scores produced identical results for all 136,896 warning decisions, excluding the constant baselines. Some continuous scores differed. For Recon RF at maximum IDS F1, the margin KS score for one mixed batch changed from 0.1308 to 0.1311, reversing its rank relative to a second batch scored at 0.1310. This affected four Spearman estimates across two targets and two warning policies. The largest absolute difference was 0.000103.

**Evidence.** Join the [original](../../results/reliability/metrics/monitoring_test_batches.csv) and [repeated](../../results/reliability/metrics/multiseed_detection_results.csv) rows on family, model, IDS policy and batch ID. The affected batch was `Recon_mixed_p025_s42_b008`. The [four summary discrepancies](../../results/reliability/metrics/multiseed_numerical_discrepancies.csv) concern that rank change. Other differences beyond NumPy's default `isclose` tolerance occurred in detection AUROC (6 rows), detection AP (58), confidence KS (2) and margin KS (3). Reconstructed decisions are a check of the saved scores and cutoffs. The original per-warning file was unavailable.

### Section VI. Dataset limitations

Replace the sentence beginning `The local VulnerabilityScan count`.

> The selected VulnerabilityScan file contains 373,351 records, whereas Table 3 of [1] reports 37,382. The reason for the discrepancy remains unresolved. Our analyses use the local inventory count.

**Evidence.** Compare [VulnerabilityScan in the inventory](../../results/metrics/dataset_inventory.csv) with [Neto et al., Table 3](https://www.mdpi.com/1424-8220/23/13/5941). Neither source establishes a cause. Retain the surrounding limitations on capture dependence, reuse of the test pool and lack of external validation.

### Section VII. Conclusion

Replace the final sentence beginning `The primary contribution`.

> In this offline evaluation, the ability to rank degraded batches did not guarantee useful warnings at a fixed false warning budget. Prospective evaluation on new captures is needed to assess whether these findings transfer to deployment.

**Evidence.** Tables X and XI use the same scores and degradation target. The different warning cutoffs change recall and FWR. Neither table measures lead time.

## Pages 7 and 8

### Section VIII. Reproduction and verification

Replace the paragraph beginning `Implementation uses Python` through `independent scientific replication.`

> The repository provides pinned dependencies, the 103-file inventory, the split manifest and the experiment sequence. Reproduction requires the original CSV contents, paths and row order. We used seed 42 for model fitting and seeds 42, 123, 2026, 7 and 99 for batch sampling. The multi-seed script writes the final tables directly when its seed-42 comparison passes. In the recorded run it saved diagnostics and stopped at the discrepancy in Section V.I. The finalizer checks that specific discrepancy and verifies the original warning decisions before producing the tables for paired analysis.
>
> The available checks cover the archived result tables and figures. The processed splits, fitted models and two large batch-level files were unavailable for strict validation in the reviewed copy. These checks establish internal consistency of the available outputs. Independent reproduction from raw traffic remains unverified.

**Evidence.** Follow [README Sections 12 to 14](../../README.md) in a separate working copy. The [multi-seed driver](../../experiments/multi_seed_experiment.py) and [finalizer](../../experiments/finalize_multiseed_results.py) define the conditional recovery path. Use current-run diagnostics only. The [Phase 1 validator](../../src/final_validation.py) requires three Parquet files and 12 models in strict mode. The [reliability validator](../../src/final_reliability_validation.py) additionally requires `monitoring_warning_results.csv` and `reliability_quadrant_batches.csv`. Running with `--skip-gitignored` checks available files and reports missing local inputs.

### Page 8. References

Keep the bibliographic details for [7], verified against [Crossref](https://api.crossref.org/works/10.1214/aoms/1177730256). The original full text was unavailable. The [SciPy definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html) independently confirms the two-sided KS statistic used in [Section IV.C](../../src/shift_monitor.py).

Replace entry [8], found by searching for `TESSERACT: Eliminating`. The draft starts its page range at 681. The [USENIX proceedings record](https://www.usenix.org/conference/usenixsecurity19/presentation/pendlebury) gives 729-746.

> [8] F. Pendlebury, F. Pierazzi, R. Jordaney, J. Kinder, and L. Cavallaro, “TESSERACT: Eliminating experimental bias in malware classification across space and time,” in Proc. 28th USENIX Security Symp., 2019, pp. 729-746.

For [11], search for `Predicting with confidence`. Keep the pagination of the [CVF proceedings copy](https://openaccess.thecvf.com/content/ICCV2021/papers/Guillory_Predicting_With_Confidence_on_Unseen_Distributions_ICCV_2021_paper.pdf), pp. 1134-1144. Link the title to that copy so the version is unambiguous.

**Final layout check.** Keep table headers with their rows, balance the last page's columns and verify that the URL in [3] resolves to the [UAG-IDS archive](https://github.com/ahyurttakal/CICIoT2023-UAG-IDS-Benchmark) after line wrapping. Verify the author names, signed correlations and reference pagination in the exported text as well as on the rendered pages.
