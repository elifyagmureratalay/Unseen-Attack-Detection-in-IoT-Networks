# CMP656 Presentation Speaker Notes

**Title** Unseen Attack Detection in IoT Networks: A Comparative Study of Machine Learning Models with Distribution Shift-Based Reliability Monitoring  
**Course** CMP656 Advanced Computer and Network Security, Department of Computer Engineering, Hacettepe University  
**Presenters** Elif Yağmur Eratalay (`N26140089`) and Ercan Coş (`N26140087`)

The 12-minute schedule covers slides 1 to 18, with six minutes for each speaker. Choose one language for delivery. Elif hands over to Ercan at the end of slide 9. Ercan closes the talk on slide 18. Both presenters take questions. Slides 19 to 22 and the evidence notes are available for discussion outside the timed talk.

## Timing and Presenter Assignment

| Slide | Title | Presenter | Estimated duration | English words |
|---:|---|---|---:|---:|
| 01 | Unseen attack detection in IoT networks | Elif Yağmur Eratalay | 20 s | 39 |
| 02 | Content | Elif Yağmur Eratalay | 15 s | 32 |
| 03 | Research questions | Elif Yağmur Eratalay | 35 s | 69 |
| 04 | CICIoT2023 and dataset preparation | Elif Yağmur Eratalay | 45 s | 85 |
| 05 | Experimental design | Elif Yağmur Eratalay | 50 s | 95 |
| 06 | Standard detection performance | Elif Yağmur Eratalay | 35 s | 71 |
| 07 | Generalization to unseen attack families | Elif Yağmur Eratalay | 45 s | 74 |
| 08 | Threshold sensitivity | Elif Yağmur Eratalay | 50 s | 87 |
| 09 | Web attack detection at two operating points | Elif Yağmur Eratalay | 65 s | 124 |
| 10 | Monitoring detection reliability | Ercan Coş | 45 s | 91 |
| 11 | Validation and monitoring protocol | Ercan Coş | 55 s | 106 |
| 12 | Attack prevalence and detection performance | Ercan Coş | 40 s | 73 |
| 13 | When does a shift warning help? | Ercan Coş | 55 s | 94 |
| 14 | Comparing reliability monitors | Ercan Coş | 45 s | 80 |
| 15 | Ranking performance and warning utility | Ercan Coş | 45 s | 89 |
| 16 | Limitations and future evaluation | Ercan Coş | 35 s | 69 |
| 17 | Scientific contribution and conclusion | Ercan Coş | 30 s | 59 |
| 18 | Questions and discussion | Ercan Coş | 10 s | 18 |
| 19 | Phase 1 KS monitoring across 30 and 54 batches | Ercan Coş (Appendix) | Excluded | 91 |
| 20 | Paired comparison and seed-42 diagnostics | Ercan Coş (Appendix) | Excluded | 94 |
| 21 | References 1/2: Dataset, benchmark and models | Elif Yağmur Eratalay & Ercan Coş (References) | Excluded | 36 |
| 22 | References 2/2: Distribution shift and evaluation methodology | Elif Yağmur Eratalay & Ercan Coş (References) | Excluded | 40 |
| **1-9** | **Part I subtotal** | **Elif Yağmur Eratalay** | **360 s (6 min)** | **676** |
| **10-18** | **Part II subtotal** | **Ercan Coş** | **360 s (6 min)** | **679** |
| **1-18** | **Main presentation total** | **Both presenters** | **720 s (12 min)** | **1,355** |

## Slide 01. Unseen attack detection in IoT networks

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 20 seconds

### English

What would you make of an intrusion detector with an F1 score above 90 percent? Ercan Coş and I asked how much protection that score implies when an IoT network encounters an attack family the detector has never seen.

### Türkçe

F1 skoru yüzde 90’ın üzerinde olan bir saldırı tespit sistemine ne kadar güvenirsiniz? Ercan Coş ile birlikte şu sorunun peşine düştük. Bir IoT ağında sistemin daha önce hiç görmediği bir saldırı ailesiyle karşılaştığımızda bu yüksek skor bize ne kadar güvence veriyor?

### Evidence

The project proposal defines the research questions. The opening example uses the standard XGBoost result in `results/metrics/standard_detection_results.csv`.

## Slide 02. Content

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 15 seconds

### English

I’ll show how we tested that question and why the choice of threshold matters. Ercan will then examine whether changes in the traffic can help analysts recognize a loss of detection performance.

### Türkçe

Önce bu soruyu nasıl sınadığımızı ve karar eşiği seçiminin sonuçları nasıl etkilediğini anlatacağım. Ardından Ercan, analistlerin tespit performansındaki düşüşü trafik dağılımındaki değişimlerden anlayıp anlayamayacağını ele alacak.

### Evidence

Slides 3 to 9 cover detection. Slides 10 to 18 cover monitoring, limitations and conclusions.

## Slide 03. Research questions

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 35 seconds

### English

Imagine an analyst reviewing alerts from a network of connected devices. A familiar attack may be easy to spot. What happens to recall if an entire attack family was missing from training? Would a model trained only on benign traffic handle that family better than a supervised classifier? And while the analyst is still investigating, could a change in traffic patterns tell us that the detector is missing attacks?

### Türkçe

Birbirine bağlı cihazlardan oluşan bir ağda çalışan ve alarmları inceleyen bir güvenlik analisti düşünün. Sistem, tanıdığı bir saldırıyı kolayca yakalayabilir. Peki, bir saldırı ailesini eğitimden tamamen çıkarırsak o ailedeki saldırıların ne kadarını yakalayabiliriz? Yalnızca normal trafikle eğitilen bir model, denetimli bir sınıflandırıcıdan daha başarılı olur mu? Analist incelemesini sürdürürken trafik örüntülerindeki değişim, sistemin saldırıları kaçırdığına dair bir ipucu verebilir mi?

### Evidence

Research questions 1 to 3 in the project proposal. The analyst scenario illustrates the questions. The evaluations use offline records.

## Slide 04. CICIoT2023 and dataset preparation

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 45 seconds

### English

We selected 103 files from CICIoT2023, covering seven attack families. DDoS alone accounts for nearly 60 percent of the raw records. We assigned source rows to training, validation and test blocks, then limited how many records each family contributed. That left about 388,000 records and 39 numerical features. We kept labels and source identifiers out of the model inputs. Removing exact feature matches against training and retained validation data reduced the standard test set by 346 records to 77,163. Some partitions still share a capture.

### Türkçe

CICIoT2023’ten yedi saldırı ailesini kapsayan 103 dosya seçtik. Ham kayıtların yaklaşık yüzde 60’ı yalnızca DDoS saldırılarına ait. Önce her dosyadaki satırları eğitim, doğrulama ve test için ayırdık. Ardından her aileden alacağımız kayıt sayısını sınırladık. Böylece yaklaşık 388 bin kayıt ve 39 sayısal öznitelik elde ettik. Etiketleri ve kaynak bilgilerini modellere girdi olarak vermedik. Eğitimdeki veya filtreleme sonrasında doğrulama kümesinde kalan kayıtlarla tüm öznitelikleri aynı olan 346 kaydı çıkardık. Standart test kümesinde 77.163 kayıt kaldı. Yine de aynı trafik oturumunun farklı bölümleri ayrı kümelerde yer alabiliyor.

### Evidence

See `results/metrics/dataset_inventory.csv`, `results/metrics/family_summary.csv`, `results/metrics/split_manifest.csv`, `results/metrics/sampling_summary.csv`, `results/metrics/leakage_audit.csv` and `src/data_loader.py`. The 281 test matches against training and 92 against validation overlap. Sequential filtering removes 281 and a further 65 from 77,509 records. File-level duplicate counts describe the raw inventory.

## Slide 05. Experimental design

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 50 seconds

### English

Our benchmark includes seven attack families. We then hold out three families in turn. Mirai includes botnet flooding, Recon includes network scans, and Web includes application-layer attacks such as SQL injection. Each held-out family is absent from training, feature selection and calibration. We test it alongside benign traffic. This lets us ask how well each detector generalizes to an unfamiliar family. Random Forest and XGBoost learn from labeled examples of both classes. Isolation Forest learns from benign traffic alone. Choosing its decision threshold still requires labeled validation data, an important consideration when labels are scarce.

### Türkçe

Standart testimizde yedi saldırı ailesi var. Ardından üç aileyi sırayla dışarıda bırakıyoruz. Mirai’de botnet kaynaklı trafik taşırma saldırıları, Recon’da ağ taramaları, Web’de ise SQL enjeksiyonu gibi uygulama katmanı saldırıları yer alıyor. Dışarıda bıraktığımız aileyi eğitimde, öznitelik seçiminde ve kalibrasyonda kullanmıyoruz. Testte bu aileyi normal trafikle birlikte değerlendiriyoruz. Böylece her modelin daha önce karşılaşmadığı bir aileye ne kadar iyi genelleme yaptığını ölçüyoruz. Random Forest ve XGBoost her iki sınıftan etiketli örneklerle, Isolation Forest ise yalnızca normal trafikle eğitiliyor. Yine de Isolation Forest’ın karar eşiğini belirlemek için etiketli doğrulama verisine ihtiyacımız var. Etiket bulmanın güç olduğu ortamlarda bu ayrım önemli.

### Evidence

See `results/metrics/attack_type_summary.csv`, `experiments/standard_detection.py`, `experiments/loafo_experiment.py`, `src/train_models.py` and `src/data_loader.py`. The held-out test records are still checked for overlap against the permitted development data.

## Slide 06. Standard detection performance

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 35 seconds

### English

Here we choose each threshold to maximize F1 on validation data. XGBoost leads by a narrow margin, with a test F1 of 90.42 percent. How many false alarms would that produce? Of nearly 20,000 benign records, XGBoost flags 8,847 as attacks. That gives a false positive rate of 44.28 percent. In this test set, malicious records outnumber benign ones by nearly three to one, which helps explain how those results coexist.

### Türkçe

Bu deneyde her modelin karar eşiğini, doğrulama kümesinde en yüksek F1 skorunu verecek şekilde seçtik. XGBoost, testte yüzde 90,42 F1 skoruyla az farkla önde. Bir de bu sonucun analiste getireceği iş yüküne bakalım. XGBoost, yaklaşık 20 bin normal kaydın 8.847’sini saldırı olarak işaretliyor. Yanlış pozitif oranı yüzde 44,28. Test kümesinde kötü amaçlı kayıtların sayısı normal kayıtların neredeyse üç katı. Bu sınıf dağılımı, iki oranın da nasıl bu kadar yüksek olabildiğini açıklıyor.

### Evidence

See `results/metrics/standard_detection_results.csv`. The 77,163 records comprise 57,185 attacks and 19,978 benign records. XGBoost has 8,847 false positives.

## Slide 07. Generalization to unseen attack families

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 45 seconds

### English

We matched predictions by source file and row number. Both tests used thresholds chosen to maximize validation F1. Recall measures the share of malicious records detected. All three models recognized every one of the 9,978 matched Mirai records. Flood traffic may stand out more clearly from benign traffic in these captures. With Recon withheld, recall fell by 5.50 to 7.68 percentage points across models. For Web, the loss ranged from 4.49 to 9.08 points.

### Türkçe

Tahminleri kaynak dosya ve satır numarasına göre eşleştirdik. Her iki testte de doğrulamada F1 skorunu en yüksek yapan eşikleri kullandık. Duyarlılık, kötü amaçlı trafik kayıtlarının ne kadarını yakaladığımızı gösteriyor. Üç model de eşleştirdiğimiz 9.978 Mirai kaydının tamamını yakaladı. Bu veri kümesinde taşırma saldırılarının ürettiği trafik, normal trafikten daha kolay ayırt ediliyor olabilir. Recon’u dışarıda bıraktığımızda duyarlılık, modele göre 5,50 ile 7,68 yüzde puan arasında azaldı. Web’de kayıp 4,49 ile 9,08 yüzde puan arasındaydı.

### Evidence

See `results/metrics/known_vs_unseen_comparison.csv` and `results/metrics/standard_detection_by_family.csv`. The matched populations contain 9,978 Mirai, 9,967 Recon or 4,834 Web attack records, each with 19,978 benign records. Differences use unrounded recall. The explanation for Mirai is a hypothesis about these captures.

## Slide 08. Threshold sensitivity

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 50 seconds

### English

What if the security team needs fewer false alarms? We kept the fitted models and limited the validation false positive rate to five percent. We used each family’s full test population. Mirai recall stayed above 99.6 percent. Isolation Forest led on Recon and Web, detecting roughly 40 and 22 percent of malicious records, respectively. One possibility is that some unfamiliar patterns look anomalous even when supervised scores fall below the stricter cutoff. All twelve test false positive rates exceeded the target, ranging from 7.99 to 11.41 percent.

### Türkçe

Güvenlik ekibi daha az yanlış alarm istiyorsa ne olur? Modelleri yeniden eğitmeden doğrulama kümesindeki yanlış pozitif oranını yüzde beşle sınırladık. Her aile için ilgili test kümesinin tamamını kullandık. Mirai’de duyarlılık yüzde 99,6’nın üzerinde kaldı. Recon ve Web’de en başarılı model Isolation Forest oldu. Kötü amaçlı kayıtların Recon’da yaklaşık yüzde 40’ını, Web’de ise yüzde 22’sini yakaladı. Bunun olası bir açıklaması var. Bazı yeni trafik örüntüleri, denetimli modellerin daha yüksek karar eşiğini aşamasalar bile Isolation Forest’a sıra dışı görünebilir. On iki değerlendirmenin tamamında testteki yanlış pozitif oranı hedefi aştı ve yüzde 7,99 ile 11,41 arasında değişti.

### Evidence

See `results/metrics/low_fpr_results.csv`. The twelve `fpr_5_percent` rows cover three models in the standard test and three separate family holdouts. Standalone populations differ from the matched rows on slide 7. The aggregate results do not identify the mechanism behind the recall differences.

## Slide 09. Web attack detection at two operating points

**Presenter** Elif Yağmur Eratalay  
**Estimated duration** 65 seconds

### English

Consider XGBoost on 4,849 malicious Web records and 19,978 benign records. We count traffic records here. A single incident could involve several records. At the threshold that maximizes validation F1, the detector identifies 3,965 malicious records and incorrectly flags 8,594 benign ones. With the stricter threshold, false positives fall to 1,959. That looks encouraging until we check which records went undetected. Only 401 malicious records now trigger an alert. The other 4,448 pass unnoticed. Recall falls from 81.77 percent to 8.27 percent. An analyst seeing fewer alerts might conclude that the network has become safer. We can see those misses because we have the test labels. In practice, labels may arrive much later. Ercan, what can we learn from the traffic while we wait?

### Türkçe

XGBoost’un sonuçlarına 4.849 kötü amaçlı Web kaydı ve 19.978 normal kayıt üzerinden bakalım. Burada trafik kayıtlarını sayıyoruz. Tek bir güvenlik olayı birden fazla kayda karşılık gelebilir. Doğrulamada F1 skorunu en yüksek yapan eşikte sistem 3.965 kötü amaçlı kaydı yakalıyor ve 8.594 normal kaydı yanlışlıkla saldırı olarak işaretliyor. Eşiği yükselttiğimizde yanlış pozitif sayısı 1.959’a düşüyor. Gözden kaçan kayıtlara bakana kadar bu sonuç olumlu görünebilir. Artık yalnızca 401 kötü amaçlı kayıt alarm üretiyor. Diğer 4.448 kayıt gözden kaçıyor. Duyarlılık yüzde 81,77’den yüzde 8,27’ye düşüyor. Daha az alarm gören bir analist ağın daha güvenli hâle geldiğini düşünebilir. Biz, test etiketleri sayesinde hangi kayıtların gözden kaçtığını biliyoruz. Gerçek bir ağda bu etiketlere çok daha geç ulaşabiliriz. Ercan, o zamana kadar trafiğin kendisinden ne öğrenebiliriz?

### Evidence

See `results/metrics/low_fpr_results.csv` for the two Web XGBoost rows. Recall changes from 81.77% to 8.27% and test FPR from 43.02% to 9.81%. The alert queue illustrates an operational interpretation of record counts.

## Slide 10. Monitoring detection reliability

**Presenter** Ercan Coş  
**Estimated duration** 45 seconds

### English

We can measure how much the traffic has changed, Elif. In both protocols, we draw a reference sample from training data with 7,000 benign records and 3,000 known attack records. For each feature, the two-sample Kolmogorov-Smirnov statistic measures the largest vertical gap between the two cumulative distribution curves. We compare each incoming batch of 500 records with that reference. The monitor can score the batch without its labels. A score at or above the calibrated threshold triggers a reliability warning. We use the labels afterwards to assess whether detection performance fell.

### Türkçe

Trafiğin ne kadar değiştiğini ölçebiliriz Elif. Her iki deney düzeninde de eğitim verisinden 7 bin normal kayıt ve bilinen ailelerden 3 bin saldırı kaydı seçerek bir referans örneklem oluşturuyoruz. Her öznitelik için iki örneklemli Kolmogorov-Smirnov istatistiği, iki birikimli dağılım eğrisi arasındaki en büyük dikey uzaklığı ölçüyor. Gelen her 500 kayıtlık grubu bu referansla karşılaştırıyoruz. İzleme skoru hesaplanırken o grubun etiketlerine ihtiyaç yok. Skor, kalibrasyonda belirlediğimiz eşiğe ulaştığında veya bu eşiği aştığında sistem güvenilirlikle ilgili bir uyarı veriyor. Tespit performansı gerçekten düştü mü diye sonradan bakarken etiketleri kullanıyoruz.

### Evidence

See `experiments/ks_monitoring.py`, `experiments/model_aware_monitoring.py`, `src/shift_monitor.py` and `src/reliability_config.py`. The KS distribution reference is drawn from permitted training rows. Test labels support scenario construction and retrospective evaluation.

## Slide 11. Validation and monitoring protocol

**Presenter** Ercan Coş  
**Estimated duration** 55 seconds

### English

The extended study gives validation data three roles. We reserve 40 percent to choose the detector threshold, 30 percent to estimate baseline performance from twelve batches, and 30 percent to calibrate warnings. We count a drop of at least five percentage points in balanced accuracy as degradation. Balanced accuracy averages attack recall and the fraction of benign records classified correctly. It’s undefined for batches containing only benign records. That leaves 60 of the 71 calibration batches for this analysis. A separate test covers every batch, including benign traffic alone. It asks whether the false positive rate rose by at least five percentage points above its baseline.

### Türkçe

Genişletilmiş çalışmada doğrulama verisini üç ayrı amaçla kullanıyoruz. Yüzde 40’ıyla tespit eşiğini seçiyoruz. Yüzde 30’undan oluşturduğumuz 12 grupla referans performansı belirliyoruz. Kalan yüzde 30’la uyarı eşiklerini ayarlıyoruz. Dengeli doğrulukta referansa göre en az beş yüzde puanlık düşüşü performans kaybı sayıyoruz. Dengeli doğruluk, yakalanan saldırıların oranıyla doğru sınıflandırılan normal kayıtların oranının ortalaması. Hiç saldırı içermeyen gruplarda bu ölçüt tanımsız. Bu nedenle 71 kalibrasyon grubunun 60’ını bu analizde kullanabiliyoruz. Ayrı bir değerlendirmede, yalnızca normal trafik içerenler de dahil olmak üzere tüm gruplarda yanlış pozitif oranının referans değerine göre en az beş yüzde puan artıp artmadığına bakıyoruz.

### Evidence

See `src/reliability_data.py`, `src/calibration_batches.py`, `src/reliability_evaluation.py` and `results/reliability/metrics/multiseed_detection_results.csv`. There are 71 calibration batches, including 60 with defined balanced accuracy. Across five seeds, three families, three detectors and two threshold policies, 256 batches per configuration yield 23,040 model and threshold evaluations.

**Optional discussion point in English**

When we looked specifically at increases in the detector’s false positive rate, 115 of 138 configurations had no degraded calibration batches. In those cases the maximum warning F1 procedure used a cutoff just above the 95th percentile of the reference scores. The false warning constraint used the available non-degraded batches. All 138 balanced accuracy configurations had examples of degradation.

**Türkçe ek açıklama**

Tespit sisteminin yanlış pozitif oranındaki artışı ayrı olarak incelediğimizde, 138 yapılandırmanın 115’inde kalibrasyon gruplarının hiçbiri belirlediğimiz artış sınırına ulaşmadı. Bu durumlarda uyarı F1 skorunu en yüksek yapmayı amaçlayan yöntemde eşik, referans skorlarının 95. yüzdelik değerinin hemen üzerinde belirlendi. Yanlış uyarı oranını sınırlayan yöntemde ise performans kaybı görülmeyen gruplar kullanıldı. Dengeli doğruluğa göre değerlendirdiğimiz 138 yapılandırmanın tamamında performans kaybı örnekleri vardı.

See `results/reliability/calibration/feature_monitoring_thresholds.csv`, `results/reliability/calibration/prediction_hybrid_thresholds.csv` and `src/monitoring_calibration.py`. Count each configuration once per target using `max_warning_f1`.

## Slide 12. Attack prevalence and detection performance

**Presenter** Ercan Coş  
**Estimated duration** 40 seconds

### English

Why use balanced accuracy? Consider the unseen Mirai results under the five percent validation false positive rate target. With only five malicious records in 500, the detectors catch almost all five, yet raise about 44 false alarms on average. F1 is only 18.9 percent. When half the records are malicious, F1 reaches 95.2 percent. Across the three models and five sampling seeds, balanced accuracy stays near 95 percent as the attack prevalence changes.

### Türkçe

Neden dengeli doğruluğu seçtik? Doğrulamada yüzde beş yanlış pozitif oranı hedeflediğimiz ve Mirai’yi eğitim dışında bıraktığımız deneye bakalım. Her 500 kaydın yalnızca beşi kötü amaçlı olduğunda modeller bu beş kaydın neredeyse tamamını yakalıyor. Buna karşılık ortalama 44 yanlış alarm üretiyorlar. F1 skoru yalnızca yüzde 18,9. Kayıtların yarısı kötü amaçlı olduğunda F1 yüzde 95,2’ye çıkıyor. Üç model ve beş farklı örnekleme üzerinden aldığımız ortalamada ise kötü amaçlı kayıtların oranı değişse de dengeli doğruluk yüzde 95 civarında kalıyor.

### Evidence

See `results/reliability/metrics/multiseed_detection_results.csv`. For unseen Mirai under `fpr_5_percent`, each positive prevalence pools 16 batches per model and seed. At 1% prevalence the mean false positive count is 43.6 per 500 records.

## Slide 13. When does a shift warning help?

**Presenter** Ercan Coş  
**Estimated duration** 55 seconds

### English

We now return to XGBoost with Web held out, using the extended five percent detector FPR policy and sampling seed 42. Our 240 batches contain known attacks, unseen attacks or a mixture. Balanced accuracy fell by at least five points in 221 batches. With the threshold chosen to maximize warning F1, mean KS caught 214 of those cases. It also warned on 17 of the other 19 batches. Limiting false warnings to five percent during calibration eliminated all warnings here. The ranking stayed identical, with an AUROC of 0.734, yet every degradation went unreported.

### Türkçe

Şimdi Web’i eğitim dışında bıraktığımız XGBoost deneyine dönelim. Bu kez genişletilmiş protokoldeki yüzde beşlik yanlış pozitif hedefini kullanıyoruz. Örnekleme için başlangıç değerimiz 42. İncelediğimiz 240 grupta bilinen saldırılar, daha önce görülmeyen saldırılar ya da her ikisi birlikte var. Grupların 221’inde dengeli doğruluk en az beş yüzde puan düştü. Uyarı F1 skorunu en yüksek yapan eşikte ortalama KS bu grupların 214’ünü yakaladı. Kalan 19 grubun 17’sinde de yanlış uyarı verdi. Kalibrasyonda yanlış uyarı oranını yüzde beşle sınırladığımızda testte hiç uyarı çıkmadı. Sıralama aynı kaldı, AUROC yine 0,734’tü. Buna rağmen performans kaybı yaşanan grupların tamamı gözden kaçtı.

### Evidence

See `results/reliability/metrics/monitoring_comparison_summary.csv`, `results/reliability/metrics/reliability_quadrant_summary.csv` and `results/reliability/metrics/monitoring_test_batches.csv`. The 240 eligible batches include 80 known, 80 unseen and 80 mixed batches. Sixteen benign-only batches have undefined balanced accuracy.

## Slide 14. Comparing reliability monitors

**Presenter** Ercan Coş  
**Estimated duration** 45 seconds

### English

How consistently do the monitors rank degraded batches above the others? We average across five sampling seeds and give equal weight to each of nine family and detector combinations. Averaging KS over all 39 features gives a warning AUROC of 0.703. Weighting features by importance gives 0.664. Combining that score with shifts in model predictions gives 0.604. Confidence scores are available for the two supervised models. Across those six combinations, confidence KS reaches 0.744, compared with 0.681 for mean KS.

### Türkçe

İzleme yöntemleri, performans kaybı yaşanan grupları diğerlerinden ne ölçüde ayırt edebiliyor? Beş farklı örneklemenin ortalamasını alıp dokuz aile ve model birleşiminin her birine eşit ağırlık verdik. 39 özniteliğin KS değerlerini ortaladığımızda uyarı AUROC değeri 0,703 çıktı. Öznitelikleri önemlerine göre ağırlıklandırdığımızda 0,664’e, bu skoru model tahminlerindeki dağılım değişimiyle birleştirdiğimizde ise 0,604’e düştü. Tahmin güvenini yalnızca iki denetimli model için değerlendirdik. Bu altı karşılaştırmada güven skoruna dayalı KS için AUROC 0,744, ortalama KS için 0,681 oldu.

### Evidence

See `results/reliability/metrics/multiseed_monitoring_statistics.csv`. Use `fpr_5_percent` and `balanced_accuracy`. The confidence comparison restricts both methods to Random Forest and XGBoost. The hybrid averages the calibrated percentiles of weighted KS and prediction KS.

## Slide 15. Ranking performance and warning utility

**Presenter** Ercan Coş  
**Estimated duration** 45 seconds

### English

Warning precision asks what fraction of warnings correspond to real degradation. Warning recall asks what fraction of degraded batches we flag. At maximum warning F1, mean KS flags 96.4 percent of degraded batches, but also 81.9 percent of the others. That second figure is the false warning rate. Always warning gives nearly identical average F1. Limiting it to five percent on validation data brings the average test rate down to 2.3 percent. Recall falls to 0.9 percent for mean KS and to zero for the weighted and hybrid methods.

### Türkçe

Uyarı kesinliği, verdiğimiz uyarıların ne kadarının gerçek bir performans kaybına karşılık geldiğini gösteriyor. Uyarı duyarlılığı ise performans kaybı yaşanan grupların ne kadarını yakaladığımızı ölçüyor. Uyarı F1 skorunu en yüksek yapan eşikte ortalama KS, performans kaybı yaşanan grupların yüzde 96,4’ünü, diğer grupların ise yüzde 81,9’unu işaretliyor. İkinci sayı, yanlış uyarı oranı. Her grupta uyarı verdiğimizde de ortalama F1 skoru neredeyse aynı çıkıyor. Doğrulamada bu oranı yüzde beşle sınırladığımızda testteki ortalama oran yüzde 2,3’e iniyor. Uyarı duyarlılığı ortalama KS’de yüzde 0,9’a, ağırlıklı KS’de ve hibrit yöntemde ise sıfıra düşüyor.

### Evidence

See `results/reliability/metrics/multiseed_monitoring_statistics.csv` for the same nine combinations and detector policy as slide 14. Compare `max_warning_f1` with `fwr_5_percent`. FPR counts benign records classified as attacks. FWR counts non-degraded batches that trigger a warning.

## Slide 16. Limitations and future evaluation

**Presenter** Ercan Coş  
**Estimated duration** 35 seconds

### English

We held out three attack families from a single dataset. Some source files span multiple partitions, so records may remain related even after exact matches are removed. The extended experiments reuse the same test pool. We varied batch sampling across five seeds while keeping models and calibration fixed. To assess performance in deployment, we would need independent captures in time order, repeated training runs and measurements of alert latency.

### Türkçe

Tek bir veri kümesinde üç saldırı ailesini sırayla dışarıda bıraktık. Bazı kaynak dosyalar birden fazla kümeye dağıldığı için birebir eşleşmeleri temizledikten sonra bile kayıtlar birbiriyle ilişkili olabilir. Genişletilmiş deneylerde aynı test havuzunu yeniden kullandık. Modelleri ve kalibrasyonu sabit tutarak beş farklı başlangıç değeriyle örnekleme yaptık. Gerçek bir ağdaki performansı değerlendirmek için bağımsız trafik kayıtlarını zaman sırasına göre incelememiz, modelleri tekrar eğitmemiz ve alarmların ne kadar geciktiğini ölçmemiz gerekir.

### Evidence

See `results/metrics/split_manifest.csv`, `experiments/multi_seed_experiment.py` and `README.md`. All five Recon files and all six Web files span more than one partition. Sampling variability is conditional on the fitted models, calibration and available test data.

## Slide 17. Scientific contribution and conclusion

**Presenter** Ercan Coş  
**Estimated duration** 30 seconds

### English

A high F1 score can coexist with thousands of false alarms. Tightening the threshold left most unseen Recon and Web records undetected, even for Isolation Forest, which performed best on those families at that setting. A shift score can help prioritize an investigation. Before relying on it, we would check actual missed attacks and false alarms against delayed labels.

### Türkçe

Yüksek bir F1 skoruna rağmen binlerce yanlış alarm oluşabiliyor. Karar eşiğini yükselttiğimizde daha önce görülmeyen Recon ve Web saldırılarına ait kayıtların çoğu gözden kaçtı. Bu koşulda en başarılı model olan Isolation Forest için de sonuç böyleydi. Dağılımdaki değişim, hangi olayları önce inceleyeceğimize karar verirken yardımcı olabilir. Bu sinyale güvenmeden önce, sonradan gelen etiketlerle kaçırılan saldırıları ve yanlış alarmları kontrol etmemiz gerekir.

### Evidence

See `results/metrics/standard_detection_results.csv`, `results/metrics/low_fpr_results.csv` and `results/reliability/metrics/multiseed_monitoring_statistics.csv`. Investigation triage is a proposed use. The offline experiment did not measure analyst workload or prospective warning lead time.

## Slide 18. Questions and discussion

**Presenter** Ercan Coş  
**Estimated duration** 10 seconds

### English

Thank you for listening. Elif and I would be happy to discuss the results and take your questions.

### Türkçe

Bizi dinlediğiniz için teşekkür ederiz. Elif’le birlikte sonuçları tartışmaktan ve sorularınızı yanıtlamaktan memnuniyet duyarız.

### Evidence

Ercan closes the timed presentation. Both presenters take questions.

## Slide 19. Phase 1 KS monitoring across 30 and 54 batches

**Presenter** Ercan Coş (Appendix)  
**Estimated duration** Optional discussion outside the timed talk

### English

In Phase 1 we first examined 30 batches containing attacks from the held-out family. The 54-batch analysis also includes 24 batches with known attacks. Each batch contains one attack family alongside benign traffic. Here, degradation requires balanced accuracy to fall more than five percentage points below the validation median. A negative Spearman correlation means larger shifts accompany lower accuracy. In the later protocol we correlate shift with performance loss, so a positive correlation has that interpretation. For Mirai and Isolation Forest, the first test produced 30 warnings and no degraded batches.

### Türkçe

İlk aşamada önce dışarıda bıraktığımız aileden saldırılar içeren 30 grubu inceledik. 54 grupluk analizde ayrıca bilinen ailelerden saldırılar içeren 24 grup var. Her grupta normal trafikle birlikte tek bir aileden saldırılar yer alıyor. Bu aşamada performans kaybından söz edebilmek için dengeli doğruluğun, doğrulama kümesindeki medyan değerin beş yüzde puandan fazla altına inmesi gerekiyor. Spearman korelasyonunun negatif olması, dağılımdaki değişim arttıkça doğruluğun düştüğünü gösteriyor. Sonraki deneylerde performans kaybıyla korelasyona baktığımız için aynı ilişki bu kez pozitif bir değerle ifade ediliyor. İlk testte Mirai ve Isolation Forest için 30 uyarı aldık. Grupların hiçbirinde tanımladığımız düzeyde performans kaybı yoktu.

### Evidence

See `results/metrics/ks_monitoring_results.csv`, `results/metrics/ks_extended_results.csv` and `experiments/ks_extended_monitoring.py`. In the 54-batch Web analysis the Spearman correlations are +0.073 for Random Forest and +0.340 for Isolation Forest.

## Slide 20. Paired comparison and seed-42 diagnostics

**Presenter** Ercan Coş (Appendix)  
**Estimated duration** Optional discussion outside the timed talk

### English

We subtracted mean KS warning AUROC from hybrid AUROC for each matched sampling seed. Eight of the nine averages favor mean KS. The interval for Web with Random Forest includes zero, and Web with XGBoost favors the hybrid. The 95 percent Monte Carlo intervals describe sampling variation with fixed models and calibration. At seed 42, all 4,608 confusion matrices and degradation labels agreed across the two saved runs. Reapplying the thresholds to the saved scores gave 136,896 identical warning decisions. Some scores differed slightly, with the largest reported change in Spearman correlation about 0.000103.

### Türkçe

Aynı başlangıç değeriyle oluşturulan her örneklemde hibrit yöntemin uyarı AUROC değerinden ortalama KS’nin AUROC değerini çıkardık. Dokuz ortalama farkın sekizi ortalama KS lehine. Web ve Random Forest için aralık sıfırı içeriyor. Web ve XGBoost içinse hibrit yöntem önde. Yüzde 95’lik Monte Carlo aralıkları, modeller ve kalibrasyon sabitken örneklemeden kaynaklanan değişkenliği gösteriyor. Başlangıç değeri 42 olan iki kayıtlı çalışmada 4.608 hata matrisinin tamamı ve performans kaybı etiketleri eşleşti. Eşikleri kayıtlı skorlara yeniden uyguladığımızda 136.896 uyarı kararının hepsi aynı çıktı. Bazı skorlar biraz değişmişti. Spearman korelasyonunda raporlanan en büyük fark yaklaşık 0,000103’tü.

### Evidence

See `results/reliability/metrics/paired_monitoring_comparison.csv`, `results/reliability/metrics/multiseed_numerical_discrepancies.csv`, `results/reliability/metrics/monitoring_test_batches.csv`, `results/reliability/metrics/multiseed_detection_results.csv` and both threshold tables in `results/reliability/calibration/`. The 136,896 reconstructed decisions exclude constant baselines. The original per-warning exports were unavailable for direct comparison. The largest reported difference concerns Recon, Random Forest, margin KS and the FPR increase target under the maximum-F1 detector threshold.

## Slide 21. References 1/2: Dataset, benchmark and models

**Presenter** Elif Yağmur Eratalay & Ercan Coş (References)  
**Estimated duration** Optional discussion outside the timed talk

### English

These sources describe CICIoT2023, a related public benchmark and the three models we evaluated. When comparing results across studies, it helps to check which attack families were held out and how the decision threshold was chosen.

### Türkçe

Bu kaynaklarda CICIoT2023 veri kümesi, ilgili bir kıyaslama çalışması ve değerlendirdiğimiz üç model anlatılıyor. Farklı çalışmaların sonuçlarını karşılaştırırken hangi saldırı ailelerinin eğitim dışında bırakıldığına ve karar eşiğinin nasıl seçildiğine bakmak gerekiyor.

### Evidence

References [1] and [2] describe the dataset. Reference [3] is the UAG-IDS benchmark. References [4] to [6] cover Random Forest, XGBoost and Isolation Forest.

## Slide 22. References 2/2: Distribution shift and evaluation methodology

**Presenter** Elif Yağmur Eratalay & Ercan Coş (References)  
**Estimated duration** Optional discussion outside the timed talk

### English

The remaining references cover distribution shift, evaluation bias and class imbalance. They provide context for a distinction we saw in our results. A change in traffic can be easy to detect even when its effect on the detector remains uncertain.

### Türkçe

Diğer kaynaklar dağılım kaymasını, değerlendirme yanlılığını ve sınıf dengesizliğini ele alıyor. Sonuçlarımızda gördüğümüz bir ayrımı da bu çerçevede düşünebiliriz. Trafiğin değiştiğini kolayca fark etsek bile bu değişimin tespit performansını nasıl etkilediğini kestirmek güç olabilir.

### Evidence

References [7] to [13] cover the statistical and evaluation methods. Reference [8] appears on pages 729 to 746 of the 2019 USENIX Security proceedings.
