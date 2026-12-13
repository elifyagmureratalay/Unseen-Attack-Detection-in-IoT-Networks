# CMP656 | Oral defense guide

**Unseen Attack Detection in IoT Networks**  
**Sözlü savunma rehberi**  
13 December 2026 / 13 Aralık 2026

**Elif Yağmur Eratalay** covers the dataset, detection and generalization. **Ercan Coş** covers monitoring, calibration and uncertainty. The name beside each question identifies the first speaker. Use either language and keep the linked evidence for follow-up questions.

**Elif Yağmur Eratalay** veri kümesi, saldırı tespiti ve genelleme sorularını, **Ercan Coş** ise izleme, kalibrasyon ve belirsizlik sorularını yanıtlar. Her sorunun başında ilk söz alacak kişinin adı yer alır. Yanıtı tek dilde verin. Ayrıntı sorulursa bağlantılardaki bulgulara başvurun.

| Questions / Sorular | Topic / Konu | Speaker / Konuşmacı |
|---|---|---|
| 01-06 | Detection and operating thresholds / Saldırı tespiti ve karar eşikleri | Elif |
| 07-13 | Shift and warning quality / Dağılım kayması ve uyarıların başarısı | Ercan |
| 14-15 | Sampling and uncertainty / Örnekleme ve belirsizlik | Ercan |
| 16-20 | Scope, contribution and reproduction / Kapsam, katkı ve tekrarlanabilirlik | Elif, Ercan |
| 21-24 | Technical follow-ups / Teknik ek sorular | Ercan |

**Units matter.** The intrusion detection system (IDS) flags **records**. Its false positive rate (FPR) uses benign records as the denominator. The monitor warns about **batches**. Its false warning rate (FWR) uses non-degraded batches as the denominator.

**Ölçüm birimi önemlidir.** Saldırı tespit sistemi (IDS) **kayıtları** sınıflandırır. Yanlış pozitif oranının (FPR) paydası normal kayıt sayısıdır. İzleyici **kayıt grupları** için uyarı verir. Yanlış uyarı oranının (FWR) paydası, performans düşüşü ölçütünü karşılamayan grup sayısıdır.

## Detection and operating thresholds / Saldırı tespiti ve karar eşikleri

### 01. Elif | Why did you select Mirai, Recon and Web?

*Neden Mirai, Recon ve Web ailelerini seçtiniz?*

**EN** These three cases let us compare flood traffic, reconnaissance and application-level activity. We held out one family at a time, a design called leave-one-attack-family-out (LOAFO). This gives us three contrasting tests of generalization. The other four families were never held out, so our conclusions cover only the three cases we tested.

**TR** Bu üç aile, yoğun trafik üreten saldırıları, keşif faaliyetlerini ve uygulama düzeyindeki saldırıları karşılaştırmamıza olanak verdi. Her deneyde bir saldırı ailesini eğitim ve doğrulama dışında bıraktık. Bu yönteme LOAFO diyoruz. Diğer dört aileyi aynı şekilde sınamadığımız için genelleme bulgularımız bu üç örnekle sınırlı.

**Evidence / Dayanak** [CICIoT2023 categories](https://www.unb.ca/cic/datasets/iotdataset-2023.html), [Family counts](../../results/metrics/family_summary.csv), [LOAFO protocol](../../experiments/loafo_experiment.py)

### 02. Elif | Why was Mirai easy to detect even when withheld?

*Mirai eğitim dışında kaldığı hâlde neden yüksek oranda tespit edildi?*

**EN** In Phase 1, all three models detected all 10,000 held-out Mirai attack records at their maximum validation F1 thresholds. Recall stayed at or above 99.62% under the 5% validation FPR policy. Mirai traffic may resemble familiar floods or differ sharply from benign traffic. We did not isolate which features explain the result.

**TR** İlk aşamada doğrulama F1 değerini en yükseğe çıkaran eşiklerde üç model de testteki 10.000 Mirai saldırı kaydının tamamını yakaladı. Doğrulamada %5 FPR sınırı uygulandığında bile duyarlılık en az %99,62 oldu. Mirai trafiği bilinen yoğun trafik örüntülerine benziyor ya da normal trafikten belirgin biçimde ayrılıyor olabilir. Hangi özniteliklerin bu sonucu açıkladığını ayrıca sınamadık.

**Evidence / Dayanak** [Phase 1 threshold comparison, Mirai rows](../../results/metrics/low_fpr_results.csv), [Matched comparisons](../../results/metrics/known_vs_unseen_comparison.csv)

### 03. Elif | Why did Web recall fall so sharply at a stricter threshold?

*Karar eşiği yükselince Web saldırılarında duyarlılık neden bu kadar düştü?*

**EN** Many Web attack scores fell between the two cutoffs. With the same Phase 1 XGBoost model and the same 4,849 Web attacks, raising the cutoff from 0.454 to 0.977 reduced detections from 3,965 to 401. False positives fell from 8,594 to 1,959 among 19,978 benign records. This quantifies the trade-off without identifying its underlying cause.

**TR** Çok sayıda Web saldırısının skoru iki eşik arasında kaldı. İlk aşamada aynı XGBoost modeliyle 4.849 Web saldırısını değerlendirdik. Eşiği 0,454'ten 0,977'ye yükselttiğimizde yakalanan saldırı sayısı 3.965'ten 401'e indi. Aynı anda 19.978 normal kayıttaki yanlış alarm sayısı 8.594'ten 1.959'a düştü. Bu sonuç ödünleşimin boyutunu gösteriyor. Skorların neden bu aralıkta toplandığını ayrıca incelemedik.

**Evidence / Dayanak** [Phase 1, Web, XGBoost, both thresholds](../../results/metrics/low_fpr_results.csv)

### 04. Elif | How can high F1 coexist with so many false alarms?

*F1 yüksekken yanlış alarm sayısı nasıl bu kadar yüksek olabilir?*

**EN** Attack F1 combines precision and recall. It counts false positives but leaves true negatives out of the formula. In the standard test, attacks accounted for 57,185 of 77,163 records. XGBoost detected 54,486 attacks and scored 90.42% F1. Yet it flagged 8,847 of the 19,978 benign records, giving a 44.28% FPR.

**TR** Saldırı sınıfının F1 değeri, kesinlik ve duyarlılığı birleştirir. Yanlış pozitifler formüle girer, doğru negatifler girmez. Standart testte 77.163 kaydın 57.185'i saldırıydı. XGBoost 54.486 saldırıyı yakalayarak %90,42 F1 elde etti. Buna karşılık 19.978 normal kaydın 8.847'sine saldırı dedi. Bu da %44,28 FPR demek.

**Evidence / Dayanak** [Standard XGBoost confusion counts](../../results/metrics/standard_detection_results.csv), [Metric definitions](../../src/evaluation.py)

### 05. Elif | Why did test FPR exceed the 5% validation target?

*Testteki FPR neden doğrulama için belirlenen %5 sınırını aştı?*

**EN** We chose an IDS cutoff using the benign scores in validation, then froze it. A larger share of benign test scores crossed that cutoff. Across the 12 Phase 1 model and scenario combinations, test FPR ranged from 7.99% to 11.41%. Different source traffic and sampling variation are possible explanations. The experiment does not separate their effects.

**TR** IDS karar eşiğini doğrulamadaki normal kayıtların skorlarına göre seçip sabitledik. Testte normal kayıtların daha büyük bir bölümü bu eşiği aştı. İlk aşamadaki 12 model ve senaryo birleşiminde test FPR değeri %7,99 ile %11,41 arasında değişti. Kaynak trafiğindeki farklılıklar ve örnekleme değişkenliği olası açıklamalar. Deney bu etkileri birbirinden ayırmıyor.

**Evidence / Dayanak** [Validation and test FPR, fpr_5_percent rows](../../results/metrics/low_fpr_results.csv), [Threshold selection](../../src/evaluation.py)

### 06. Elif | Is Isolation Forest truly unsupervised here?

*Bu çalışmada Isolation Forest gerçekten denetimsiz mi?*

**EN** Isolation Forest learns without labels during fitting. We use labels to select benign training rows and labeled validation data to choose the decision threshold. We therefore describe the method as benign-only fitting with labeled calibration. The held-out attack family is excluded from both steps.

**TR** Isolation Forest eğitim sırasında yalnızca normal kayıtların öznitelik değerlerini alır. Bu kayıtları seçerken etiketlerden yararlanırız. Karar eşiğini de etiketli doğrulama verisiyle belirleriz. Dolayısıyla model normal trafik üzerinde denetimsiz öğrenir, eşik ise etiketlerle kalibre edilir. Dışarıda bıraktığımız saldırı ailesi iki aşamada da kullanılmaz.

**Evidence / Dayanak** [Training mask and scores](../../src/train_models.py), [Family exclusion](../../src/data_loader.py), [Threshold comparison](../../experiments/low_fpr_experiment.py)

## Shift and warning quality / Dağılım kayması ve uyarıların başarısı

### 07. Ercan | Why use the two-sample Kolmogorov-Smirnov statistic?

*Neden iki örneklemli Kolmogorov-Smirnov istatistiğini kullandınız?*

**EN** KS gives us a simple distance from zero to one. For each feature we find the largest vertical gap between the reference and incoming empirical cumulative distributions. This needs no incoming labels. We use the distance as a score and calibrate a warning cutoff on validation data. A change confined to relationships between features can escape these one-feature comparisons.

**TR** KS, sıfır ile bir arasında yorumlanabilir bir uzaklık ölçüsü verir. Her öznitelik için referans ve gelen verinin ampirik birikimli dağılım eğrileri arasındaki en büyük dikey farkı buluruz. Gelen kayıtların etiketlerine gerek yoktur. Bu uzaklığı skor olarak kullanıp uyarı eşiğini doğrulama verisinde belirleriz. Yalnızca öznitelikler arasındaki ilişkiler değiştiğinde bu yöntem kaymayı kaçırabilir.

**Evidence / Dayanak** [Two-sided KS definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ks_2samp.html), [Feature KS and aggregation](../../src/reliability_scores.py), [Warning calibration](../../src/monitoring_calibration.py)

### 08. Ercan | Why use balanced accuracy to define degradation?

*Performans düşüşünü neden dengeli doğrulukla tanımladınız?*

**EN** Balanced accuracy (BA) gives equal weight to attack recall and benign specificity. In the extension, we flag a drop of at least five percentage points from the reference BA. In the five-seed unseen Mirai results under the 5% validation FPR policy, mean BA stayed near 95% as attack prevalence rose from 1% to 50%. Mean batch F1 rose from 18.9% to 95.2%.

**TR** Dengeli doğruluk (BA), saldırıları yakalama oranına ve normal kayıtları doğru tanıma oranına eşit ağırlık verir. Genişletilmiş deneyde referans BA değerinden en az beş yüzde puanlık gerilemeyi performans düşüşü sayarız. Beş tohumlu deneyde, doğrulamada %5 FPR sınırı altında, Mirai saldırılarının oranı %1'den %50'ye çıkarken ortalama BA yaklaşık %95 kaldı. Grupların ortalama F1 değeri ise %18,9'dan %95,2'ye çıktı.

**Evidence / Dayanak** [Degradation rule](../../src/monitoring_calibration.py), [BA calculation](../../src/reliability_evaluation.py), [Mirai, unseen, fpr_5_percent, 16 batches × 3 models × 5 seeds per prevalence](../../results/reliability/metrics/multiseed_detection_results.csv)

### 09. Ercan | How did you handle batches containing only benign traffic?

*Yalnızca normal trafik içeren grupları nasıl değerlendirdiniz?*

**EN** With no attacks, the denominator for attack recall is zero. We leave recall, BA and attack F1 undefined. We can still measure FPR and its increase from baseline. Of 256 batches per family and seed, 240 contain attacks and contribute to BA monitoring. All 256 contribute to FPR monitoring.

**TR** Grupta hiç saldırı yoksa saldırı duyarlılığının paydası sıfırdır. Duyarlılık, BA ve saldırı sınıfının F1 değerini tanımsız bırakırız. FPR'yi ve referansa göre artışını yine ölçebiliriz. Her aile ve tohum için 256 grubun 240'ında saldırı vardır. BA izlemesinde bu 240 grubu, FPR izlemesinde ise 256 grubun tamamını kullanırız.

**Evidence / Dayanak** [Missing-class handling](../../src/reliability_evaluation.py), [Target-specific batch counts](../../results/reliability/metrics/monitoring_comparison_summary.csv)

### 10. Ercan | Why can a shift occur without malicious activity?

*Saldırı olmadığı hâlde dağılım neden değişebilir?*

**EN** A score can change simply because the traffic mix changes. Our KS reference contains 30% known attacks. Even a purely benign batch can look different from that mixture. With Recon held out at seed 42, mean KS warned on all 16 benign-only batches for Isolation Forest under maximum warning F1. None met the FPR-increase criterion.

**TR** Trafiğin bileşimi değiştiğinde skor da değişebilir. KS referansında %30 oranında bilinen saldırı var. Tamamen normal trafik bile bu karışımdan farklı görünebilir. Recon dışarıda tutulduğunda, 42 numaralı tohumda, uyarı F1 değerini en yükseğe çıkaran eşikle ortalama KS, Isolation Forest için yalnızca normal trafik içeren 16 grubun tamamında uyarı verdi. Hiçbirinde FPR artışı belirlenen sınıra ulaşmadı.

**Evidence / Dayanak** [Recon, IsolationForest, benign_only, fpr_5_percent, FPR target, mean_ks, max_warning_f1](../../results/reliability/metrics/monitoring_by_condition.csv), [Training reference](../../experiments/model_aware_monitoring.py)

### 11. Ercan | Why did mean KS outperform the hybrid?

*Ortalama KS neden hibrit yöntemden daha başarılı oldu?*

**EN** For BA degradation at the 5% validation IDS FPR operating point, mean KS had the higher average ranking score. Its macro warning AUROC was 0.703 versus 0.604 for the hybrid. The hybrid equally weights percentiles of weighted KS and prediction KS. Prediction KS alone scored 0.509, so it may have weakened the ranking. We did not establish causality. Web XGBoost favored the hybrid.

**TR** Doğrulamada %5 IDS FPR sınırıyla BA düşüşünü incelerken ortalama KS ile daha iyi bir sıralama elde ettik. Makro uyarı AUROC değeri ortalama KS için 0,703, hibrit yöntem için 0,604 oldu. Hibrit yöntem, ağırlıklı KS ile tahmin skorlarına uygulanan KS'nin yüzdelik sıralarına eşit ağırlık veriyor. İkinci bileşenin tek başına AUROC değeri 0,509. Bu bileşen sıralamayı zayıflatmış olabilir. Nedenselliği göstermedik. Web ve XGBoost birleşiminde hibrit yöntem daha başarılıydı.

**Evidence / Dayanak** [Five-seed means](../../results/reliability/metrics/multiseed_monitoring_statistics.csv), [Hybrid calculation](../../src/hybrid_monitor.py), [Paired AUROC differences](../../results/reliability/metrics/paired_monitoring_comparison.csv)

### 12. Ercan | Why can a reasonable AUROC still produce poor warnings?

*AUROC makul düzeydeyken uyarılar neden yetersiz kalabilir?*

**EN** AUROC measures ranking across cutoffs. A deployed warning uses one fixed cutoff. For Web held out with XGBoost and mean KS at seed 42, AUROC stayed at 0.734. Maximum warning F1 caught 214 of 221 degraded batches but falsely warned on 17 of 19 others. The 5% validation FWR policy produced no warnings and missed all 221.

**TR** AUROC, farklı eşiklerdeki sıralama başarısını özetler. Uygulamada ise tek bir sabit eşik kullanılır. Web'i dışarıda bıraktığımız XGBoost deneyinde, 42 numaralı tohum ve ortalama KS ile AUROC iki eşikte de 0,734 oldu. Uyarı F1 değerini en yükseğe çıkaran eşik, performansı düşen 221 grubun 214'ünü yakaladı, diğer 19 grubun 17'sinde yanlış uyarı verdi. Doğrulamada %5 FWR sınırıyla seçilen eşik hiç uyarı vermedi ve 221 düşüşün tamamını kaçırdı.

**Evidence / Dayanak** [Web, XGBoost, mean_ks, 5% validation IDS FPR, BA target](../../results/reliability/metrics/monitoring_comparison_summary.csv), [Four outcomes](../../results/reliability/metrics/reliability_quadrant_summary.csv)

### 13. Ercan | Does low warning recall mean the research failed?

*Uyarı duyarlılığının düşük olması araştırmanın başarısız olduğu anlamına mı geliyor?*

**EN** No. We asked whether shift scores could support useful warnings. Under the 5% validation FWR policy, mean KS had 0.9% macro warning recall and 2.3% test FWR. Under maximum warning F1, recall reached 96.4% and FWR reached 81.9%. The finding is that neither tested cutoff achieved both high recall and few false warnings for this monitor.

**TR** Hayır. Araştırma sorumuz, dağılım kayması skorlarının işe yarar uyarılar sağlayıp sağlayamayacağıydı. Doğrulamada %5 FWR sınırıyla ortalama KS'nin makro uyarı duyarlılığı %0,9, test FWR değeri %2,3 oldu. Uyarı F1 değerini en yükseğe çıkaran eşikte duyarlılık %96,4'e, FWR ise %81,9'a çıktı. Bu izleyici için sınadığımız iki eşik de yüksek duyarlılığı düşük yanlış uyarı oranıyla birlikte sağlayamadı.

**Evidence / Dayanak** [Mean KS, BA target, 5% validation IDS FPR, both warning strategies, nine contexts](../../results/reliability/metrics/multiseed_monitoring_statistics.csv)

## Sampling and uncertainty / Örnekleme ve belirsizlik

### 14. Ercan | What do the five sampling seeds establish?

*Beş farklı örnekleme tohumu kullanmak bize ne gösteriyor?*

**EN** They show how much the results vary when we redraw test batches from the same data. We used 42, 123, 2026, 7 and 99. We kept the split, trained detectors, KS reference and calibration fixed. The repetitions tell us about sensitivity to batch composition. They cannot tell us how much retraining or changing networks would affect performance.

**TR** Aynı test havuzundan yeniden grup seçtiğimizde sonuçların ne kadar değiştiğini ölçüyoruz. Örnekleme için 42, 123, 2026, 7 ve 99 değerlerini kullandık. Veri bölümlerini, eğitilmiş modelleri, KS referansını ve kalibrasyonu sabit tuttuk. Bu tekrarlar grup bileşimine duyarlılığı gösterir. Modeli yeniden eğitmenin veya farklı bir ağa geçmenin etkisini ölçmez.

**Evidence / Dayanak** [Fixed artifacts and sampling loop](../../experiments/multi_seed_experiment.py), [Per-seed monitoring results](../../results/reliability/metrics/multiseed_monitoring_results.csv)

### 15. Ercan | What do the statistical intervals measure?

*İstatistiksel aralıklar hangi belirsizliği ölçüyor?*

**EN** We paired monitors on the same batches for each seed. The approximate 95% Monte Carlo t-interval describes uncertainty in their mean difference under repeated batch sampling. For hybrid minus mean KS warning AUROC, the Web Random Forest interval runs from -0.061 to +0.054. It includes zero. The Web XGBoost interval runs from +0.003 to +0.147. Both are conditional on this test pool and these models.

**TR** Her tohumda izleyicileri aynı gruplar üzerinde karşılaştırdık. Yaklaşık %95'lik Monte Carlo t aralığı, grupları yeniden örneklediğimizde ortalama farkın tahminindeki belirsizliği gösterir. Hibrit yöntemin uyarı AUROC değerinden ortalama KS'ninkini çıkardık. Web ve Random Forest için aralık -0,061 ile +0,054 arasında ve sıfırı içeriyor. Web ve XGBoost için +0,003 ile +0,147 arasında. İki sonuç da bu test havuzu ve sabit modeller için geçerli.

**Evidence / Dayanak** [Paired t calculation](../../experiments/paired_statistical_analysis.py), [Hybrid minus mean KS, BA target, 5% validation IDS FPR, five valid seeds](../../results/reliability/metrics/paired_monitoring_comparison.csv)

## Scope, contribution and reproduction / Kapsam, katkı ve tekrarlanabilirlik

### 16. Elif | Can you guarantee that all leakage was prevented?

*Veri sızıntısının tamamen önlendiğini garanti edebilir misiniz?*

**EN** No. The audit found zero shared source rows. We excluded the five metadata fields and filtered feature-vector hash matches between partitions. The standard test set went from 77,509 to 77,163 rows. Some source files still span multiple partitions. Related traffic from the same capture can remain statistically dependent even after exact matches are removed.

**TR** Hayır. Denetimde veri bölümleri arasında ortak kaynak satırı bulunmadı. Beş üstveri alanını model girdilerinden çıkardık. Bölümler arasında öznitelik vektörlerinin özet değerleri eşleşen kayıtları ayıkladık. Standart test kümesi 77.509 kayıttan 77.163'e indi. Bazı kaynak dosyalar birden fazla bölüme dağılıyor. Birebir eşleşmeleri çıkarsak bile aynı trafik kaydından gelen örnekler arasında istatistiksel bağımlılık kalabilir.

**Evidence / Dayanak** [Source blocks](../../results/metrics/split_manifest.csv), [Overlap audit](../../results/metrics/leakage_audit.csv), [Filtering order](../../src/data_loader.py), [Standard confusion counts](../../results/metrics/standard_detection_results.csv)

### 17. Ercan | What does this work contribute beyond UAG-IDS?

*Bu çalışmanın UAG-IDS ile karşılaştırıldığında katkısı nedir?*

**EN** UAG-IDS already evaluates held-out families, calibrated thresholds, Isolation Forest and prevalence sensitivity. Our additional question is whether traffic or prediction distributions can warn us when a detector loses performance before incoming labels arrive. We compare ranking, false warnings and missed degradations. Different sampling and threshold policies rule out a direct performance comparison.

**TR** UAG-IDS zaten eğitim dışında bırakılan saldırı ailelerini, eşik kalibrasyonunu, Isolation Forest'ı ve saldırı oranına duyarlılığı inceliyor. Bizim ek sorumuz izleme ile ilgili. Gelen trafiğin etiketlerini henüz bilmediğimiz sırada, trafik veya tahmin dağılımlarına bakarak modelin performansının düştüğünü fark edebilir miyiz? İzleyicileri sıralama başarısı, yanlış uyarılar ve kaçırılan düşüşler açısından karşılaştırdık. Örnekleme ve eşik seçimi farklı olduğu için iki çalışmanın skorlarını doğrudan karşılaştıramayız.

**Evidence / Dayanak** [UAG-IDS benchmark, workflow steps 2, 6, 7 and 10](https://github.com/ahyurttakal/CICIoT2023-UAG-IDS-Benchmark), [Monitor comparison](../../experiments/monitoring_comparison.py), [Quadrant counts](../../results/reliability/metrics/reliability_quadrant_summary.csv)

### 18. Elif | Does this demonstrate genuine zero-day detection?

*Bu deney gerçek sıfırıncı gün saldırılarının tespit edilebildiğini gösteriyor mu?*

**EN** No. Here, unseen means that the target family was excluded from training, validation and calibration. The family was already identified in the dataset, and we scored the detector against those labels. The experiment measures generalization to withheld families within CICIoT2023. We have no prospective evidence about previously unknown vulnerabilities.

**TR** Hayır. Bu çalışmada görülmemiş saldırı, ilgili ailenin eğitim, doğrulama ve kalibrasyon dışında tutulduğu anlamına geliyor. Aile veri kümesinde zaten tanımlıydı. Başarıyı bu etiketlerle ölçtük. Deney, CICIoT2023 içinde dışarıda bırakılan ailelere genellemeyi ölçüyor. Daha önce bilinmeyen güvenlik açıklarına ilişkin ileriye dönük bir değerlendirme yapmadık.

**Evidence / Dayanak** [Family exclusion](../../experiments/loafo_experiment.py), [Extended validation roles](../../src/reliability_data.py), [CICIoT2023 labels](https://www.unb.ca/cic/datasets/iotdataset-2023.html)

### 19. Ercan | Is the system ready for real IoT networks?

*Bu sistem gerçek IoT ağlarında kullanıma hazır mı?*

**EN** We have evidence from controlled offline batches only. At the stricter thresholds we still observed false alarms in detection and missed degradations in monitoring. Before relying on either, we would test on a separate network over time, measure the alert workload and delay, and agree on acceptable costs for false alarms and missed events with operators.

**TR** Elimizde yalnızca kontrollü çevrimdışı deneylerden elde edilen bulgular var. Daha sıkı eşiklerde bile saldırı tespitinde yanlış alarmlar, izlemede ise kaçırılan performans düşüşleri gördük. Gerçek kullanımdan önce sistemi başka bir ağda zaman içinde sınamak, uyarıların iş yükünü ve gecikmesini ölçmek, yanlış alarmlar ile kaçırılan olayların kabul edilebilir maliyetini ağ işletmecileriyle belirlemek gerekir.

**Evidence / Dayanak** [Detector error rates](../../results/metrics/low_fpr_results.csv), [Warning trade-offs](../../results/reliability/metrics/multiseed_monitoring_statistics.csv), [Study limitations](../../README.md#17-limitations)

### 20. Elif | What would you need to reproduce the full experiments?

*Deneyleri baştan sona tekrarlamak için neler gerekir?*

**EN** We need the exact 103 source CSVs with their original paths, contents and row order, plus the pinned dependencies. In a separate copy, we would verify the split manifest, prepare three splits, fit 12 models, calibrate monitors and repeat the batch and paired analyses. Full validation also needs the local warning and quadrant tables. Here we could check only the saved outputs.

**TR** Özgün dosya yolları, içerikleri ve satır sıraları korunmuş 103 kaynak CSV dosyasına ve sürümleri sabitlenmiş bağımlılıklara ihtiyacımız var. Ayrı bir kopyada bölme planını doğrular, üç veri bölümünü hazırlar, 12 modeli eğitir ve izleyicileri kalibre ederiz. Ardından grup deneylerini ve eşleştirilmiş karşılaştırmaları tekrarlarız. Tam doğrulama için uyarı ve dört durum analizinin ayrıntılı yerel tabloları da gerekli. Burada yalnızca kayıtlı sonuçları kontrol edebildik.

**Evidence / Dayanak** [Source inventory](../../results/metrics/dataset_inventory.csv), [Dependencies](../../requirements.txt), [Preparation and execution order](../../README.md#13-dataset-preparation), [Strict validation](../../src/final_reliability_validation.py)

## Technical follow-ups / Teknik ek sorular

### 21. Ercan | Which data supply the KS reference and the performance baseline?

*KS referansı ile performansın referans değeri hangi verilerden geliyor?*

**EN** In both protocols the KS reference is a fixed training sample of 7,000 benign records and 3,000 known attacks. Phase 1 uses median BA over 48 validation batches. In the extension, roughly 40% of permitted validation rows select IDS cutoffs, 30% supply 12 batches for median BA and FPR baselines, and 30% supply 71 calibration batches. Only 60 of those have defined BA.

**TR** İki protokolde de KS referansı eğitimden alınan 7.000 normal kayıt ve bilinen ailelerden 3.000 saldırı kaydından oluşur. İlk aşamada 48 doğrulama grubunun ortanca BA değerini kullanırız. Genişletilmiş deneyde doğrulama verisinin yaklaşık %40'ıyla IDS eşiklerini seçeriz. %30'undan oluşturulan 12 grubun BA ve FPR ortancalarını referans alırız. Kalan %30'la izleyici kalibrasyonu için 71 grup oluştururuz. Yalnızca saldırı içeren 60 grupta BA tanımlıdır.

**Evidence / Dayanak** [Phase 1 reference](../../experiments/ks_monitoring.py), [Extended reference](../../experiments/model_aware_monitoring.py), [Validation partitions](../../src/reliability_data.py), [Baseline and calibration rows](../../results/reliability/calibration/feature_monitoring_calibration_batches.csv)

### 22. Ercan | How do you calibrate when one degradation class is missing?

*Kalibrasyonda performans düşüşü sınıflarından biri eksikse eşik nasıl seçiliyor?*

**EN** For the FPR-increase target, 115 of 138 monitor configurations had no degraded calibration batches. The maximum warning F1 strategy then used a cutoff just above the 95th percentile of scores from the baseline batches. The constrained FWR strategy could still use non-degraded calibration batches. It needs the fallback only if none are available. With only one class, warning AUROC is undefined.

**TR** FPR artışını hedef aldığımızda 138 izleyici yapılandırmasının 115'inde kalibrasyon sırasında performans düşüşü görülen grup yoktu. Bu durumda uyarı F1 değerini en yükseğe çıkaran strateji, referans gruplarının skor dağılımındaki 95. yüzdeliğin hemen üstünü eşik olarak aldı. FWR kısıtlı strateji ise düşüş görülmeyen kalibrasyon gruplarını kullanabildi. Bu strateji ancak böyle bir grup bulunmazsa yüzdelik yöntemine başvurur. Tek sınıf varsa uyarı AUROC değeri tanımsızdır.

**Evidence / Dayanak** [Fallback conditions](../../src/monitoring_calibration.py), [Feature thresholds](../../results/reliability/calibration/feature_monitoring_thresholds.csv), [Prediction and hybrid thresholds](../../results/reliability/calibration/prediction_hybrid_thresholds.csv)

### 23. Ercan | Are the 23,040 evaluations independent observations?

*23.040 değerlendirme birbirinden bağımsız gözlemler mi?*

**EN** No. Each held-out family and seed gives 16 scenarios with 16 batches each. Across three families and five seeds this yields 3,840 batch IDs. Three models and two IDS thresholds evaluate each batch, giving 23,040 evaluations. We avoid reusing rows within a scenario, but scenarios and seeds may share rows. We pair monitors on the same batches.

**TR** Hayır. Her aile ve tohum için 16 senaryonun her birinde 16 grup var. Üç aile ve beş tohum boyunca toplam 3.840 grup kimliği elde ediyoruz. Her grubu üç model ve iki IDS eşiğiyle değerlendirdiğimiz için sayı 23.040'a çıkıyor. Aynı senaryoda satırları tekrar kullanmıyoruz. Farklı senaryolar ve tohumlar arasında aynı satırlar yeniden seçilebilir. İzleyicileri aynı gruplar üzerinde eşleştirerek karşılaştırıyoruz.

**Evidence / Dayanak** [Sampling constraints](../../src/batch_generator.py), [Scenario grid](../../experiments/monitoring_comparison.py), [Batch IDs and policies](../../results/reliability/metrics/multiseed_detection_results.csv)

### 24. Ercan | What reproduced at seed 42 and what changed?

*42 numaralı tohumla tekrarda hangi sonuçlar aynı kaldı, hangileri değişti?*

**EN** All 4,608 confusion matrices and degradation labels matched. Reapplying the frozen cutoffs to the saved scores also gave matching warning decisions. At maximum IDS F1, a rank change in the Recon Random Forest margin KS scores affected four Spearman summaries. The largest absolute change was 0.000103. Other raw scores differed too. The original detailed warning file is unavailable here, so the warning comparison uses reconstructed decisions.

**TR** 4.608 değerlendirmedeki hata matrisleri ve performans düşüşü etiketleri aynı kaldı. Sabit eşikleri kayıtlı skorlara yeniden uyguladığımızda uyarı kararları da eşleşti. Recon ve Random Forest deneyinde, IDS F1 değerini en yükseğe çıkaran eşikte marjin KS skorlarının sıralaması değişti. Bu durum dört Spearman sonucunu etkiledi. En büyük mutlak fark 0,000103 oldu. Başka ham skorlarda da farklar vardı. Özgün ayrıntılı uyarı dosyası burada bulunmadığı için yeniden hesaplanan kararları karşılaştırdık.

**If asked about recovery / Tekrar süreci sorulursa**

**English** A clean run writes final tables directly. The recorded run stopped after saving diagnostics. The finalizer is for the documented discrepancy only, after verifying the current run and its original warnings.

**Türkçe** Sonuçlar eşleşirse betik nihai tabloları doğrudan yazar. Kayıtlı çalıştırma tanı dosyalarını yazdıktan sonra durdu. Sonuçları tamamlayan betiği yalnızca belgelenen fark için, o çalıştırmanın tanı dosyalarını ve özgün uyarılarını doğruladıktan sonra kullanırız.

**Evidence / Dayanak** [Original batches](../../results/reliability/metrics/monitoring_test_batches.csv), [Repeated batches](../../results/reliability/metrics/multiseed_detection_results.csv), [Four affected rows](../../results/reliability/metrics/multiseed_numerical_discrepancies.csv), [Recovery checks](../../experiments/finalize_multiseed_results.py)
