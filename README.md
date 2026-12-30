# From Black-Box to Explainability: Probabilistic Automata for Time Series Analysis

Yazılım Geliştirme Dersi – 2. Proje. Bu repo, zaman serisi anomali tespitinde iki modelleme paradigmasını karşılaştırır:

* **Black-box derin öğrenme**: LSTM, GRU, 1D-CNN (çok değişkenli girdi, kayan pencere).
* **Yorumlanabilir olasılıksal otomata**: PCA → PC1 → PAA → SAX → sliding window pattern → 1. dereceden Markov geçişleri (Laplace smoothing) → path probability.

Amaç tek bir "en iyi model" seçmek değil; modellerin farklı veri setlerinde, gürültü altında ve bilinmeyen (unseen) örüntülerle karşılaştığında **nasıl davrandığını** ve farkların **istatistiksel olarak anlamlı olup olmadığını** sistematik olarak incelemektir.

> Modellerin teorik anlatımı, literatür karşılaştırması ve hipotezler için: [`docs/Model_Rehberi_ve_Literatur_Karsilastirmasi.pdf`](docs/Model_Rehberi_ve_Literatur_Karsilastirmasi.pdf)

---

## İçindekiler

1. [Hızlı başlangıç](#1-hızlı-başlangıç)
2. [Veri setleri](#2-veri-setleri)
3. [Yazılım mimarisi](#3-yazılım-mimarisi)
4. [Ön işleme ve deney protokolü](#4-ön-işleme-ve-deney-protokolü)
5. [Modeller](#5-modeller)
6. [Sonuçlar ve analiz](#6-sonuçlar-ve-analiz)
7. [Tartışma ve sınırlılıklar](#7-tartışma-ve-sınırlılıklar)
8. [Önceki sürümde düzeltilen hatalar](#8-önceki-sürümde-düzeltilen-hatalar)
9. [Kaynaklar](#9-kaynaklar)

---

## 1. Hızlı başlangıç

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python main.py --mode all
```

`--mode` seçenekleri:

| Mod | Ne yapar |
|---|---|
| `test` | Birim testleri çalıştırır (Levenshtein, PAA/SAX, geçiş olasılıkları, path probability, metrikler, ön işleme) |
| `skab` | SKAB: 5 seed × 5 fold, 4 model, 3 senaryo |
| `batadal` | BATADAL: 5 seed, zaman sıralı %60/%20/%20 |
| `cross` | Çapraz veri seti deneyi (SKAB ↔ BATADAL, ortak PC1 temsili, 5 seed) |
| `params` | Otomata parametre duyarlılığı (window, alphabet ∈ {3,4,5,6}) |
| `ablation` | SKAB otomata ablasyonu (PC1'in ne taşıdığı) |
| `stats` | Wilcoxon / McNemar + Holm düzeltmesi |
| `report` | Tüm tablolar (`results/summary_tables.md`), görseller ve açıklama JSON'ları. Grafikler için `skab`/`batadal` koşularının yazdığı `results/*.pkl` dosyaları gerekir; bunlar depoda tutulmaz |
| `all` | Hepsi sırayla (test → skab → batadal → cross → params → ablation → stats → report) |

Tüm çıktılar `results/` altına yazılır. Bu README'deki tüm sayılar `results/summary_tables.md` ve `results/*.json` dosyalarından alınmıştır; kod yeniden çalıştırıldığında aynı tablolar yeniden üretilir.

---

## 2. Veri setleri

### 2.1 SKAB (valve1 + valve2)

| Özellik | Değer |
|---|---|
| Dosyalar | valve1: 16 `.csv`, valve2: 4 `.csv` (toplam 20 deney dosyası) |
| Satır | 22 472 (valve1: 18 160, valve2: 4 312) |
| Girdi | 8 sensör: `Accelerometer1RMS`, `Accelerometer2RMS`, `Current`, `Pressure`, `Temperature`, `Thermocouple`, `Voltage`, `Volume Flow RateRMS` |
| Hedef | `anomaly` (0/1) |
| Anomali oranı | %34.8 (valve1 %34.7, valve2 %35.2) |
| Girdiye alınmayanlar | `datetime`, `changepoint`, `source_group`, `source_file` |

Birleştirme sırasında `source_group` (valve1/valve2) ve `source_file` sütunları eklenir. `source_file` değeri **`valve1/0.csv`** biçimindedir. Yalnızca dosya adı kullanılsaydı `valve1/0.csv` ile `valve2/0.csv` aynı grup sayılırdı ve iki farklı deney aynı fold'a zorlanırdı.

### 2.2 BATADAL (Training Dataset 2)

| Özellik | Değer |
|---|---|
| Dosya | `training_dataset_2_batadal.csv` |
| Satır / süre | 4 177 saatlik ölçüm, 04.07.2016 – 25.12.2016 |
| Girdi | 43 sensör/aktüatör değişkeni (`L_T*` tank seviyeleri, `F_PU*`/`S_PU*` pompa debisi/durumu, `F_V2`/`S_V2`, `P_J*` basınçlar) |
| Zaman sütunu | `DATETIME`: **girdi değildir**, yalnızca sıralama ve yorum için kullanılır |
| **Etiket sütunu** | **`ATT_FLAG`** |
| Etiket değerleri | `1` = saldırı (219 satır), `-999` = saldırı yok / etiketsiz (3 958 satır) → **0** olarak kodlandı |
| Saldırı oranı | %5.2 |

Dosyadaki sütun adlarının başında boşluk vardır (`" L_T1"`). Bu yüzden okuma `skipinitialspace=True` ile yapılır. `ATT_FLAG = -999` kodu "saldırı yok" anlamına gelir; eksik veri değildir. Yönerge gereği Training Dataset 1 (yalnızca normal) ve etiketsiz Test Dataset kullanılmamıştır.

Zaman sıralı %60/%20/%20 bölme sonrası saldırı dağılımı:

| Bölüm | Satır | Tarih aralığı | Saldırı satırı | Oran | İçerdiği saldırı olayları |
|---|---|---|---|---|---|
| Train | 2 506 | 04.07 – 16.10.2016 | 102 | %4.1 | 2 olay |
| Validation | 835 | 16.10 – 20.11.2016 | 37 | %4.4 | 1 olay |
| Test | 836 | 20.11 – 25.12.2016 | 80 | %9.6 | 2 olay (7 ve 73 satır) |

Bu tablo BATADAL sonuçlarını yorumlamak için kritiktir: eşik **tek bir doğrulama saldırısına** göre seçilir ve test kümesinde **farklı türde** iki saldırı vardır (bkz. §6.2).

---

## 3. Yazılım mimarisi

```
yazlab2/
├── configs/config.py              # TÜM parametreler (tek merkez, dataclass)
├── main.py                        # --mode ile pipeline orkestrasyonu
├── src/
│   ├── data/                      # SKABLoader, BATADALLoader, Preprocessor (scaler+PCA), gürültü
│   ├── automata/                  # PAA, SAX, Levenshtein, ProbabilisticAutomata (+explain, counterfactual)
│   ├── models/                    # BaseModel, KerasSequenceModel, LSTM/GRU/1D-CNN, ModelFactory, sequence_builder
│   ├── evaluation/                # metrikler, StratifiedGroupKFold / zaman sıralı bölme, Wilcoxon/McNemar/Holm
│   ├── pipelines/                 # experiment_core (tek split), skab, batadal, cross_dataset, param_sensitivity, ablation
│   └── utils/                     # logger, visualizer, report_builder
├── tests/                         # 61 birim test
├── docs/                          # model rehberi + literatür karşılaştırması (PDF)
└── results/                       # JSON loglar, tablolar, görseller, açıklama JSON'ları
```

* **Merkezi konfigürasyon**: `configs/config.py` içindeki `DataConfig`, `PreprocessingConfig`, `AutomataConfig`, `DeepLearningConfig`, `ExperimentConfig`. Kodda sabit sayı yoktur. Örneğin `window_size` değiştirilirse PAA/SAX/pattern/otomata/görseller/açıklamalar baştan üretilir.
* **Pipeline**: `experiment_core.run_split()` tek bir (train, val, test) bölmesi için ön işleme → otomata → DL modelleri → 3 senaryo → kayıt adımlarını yapar. SKAB ve BATADAL pipeline'ları yalnızca bölmeyi üretir ve bu çekirdeği çağırır. Böylece iki veri setinde **birebir aynı** işlem uygulanır.
* **ModelFactory**: modeller isimle (`"LSTM"`, `"GRU"`, `"1D-CNN"`) üretilir. Yeni bir model, `KerasSequenceModel`'den türeyip `build_network` yazılarak eklenir.
* **Loglama**: her kayıt `dataset, seed, fold, model, scenario, params, metrics` alanlarıyla `results/skab_results.json` ve `results/batadal_results.json` dosyalarına yazılır (karşılaştırılabilir düz format). BATADAL test tahminleri McNemar için `batadal_test_predictions.npz` dosyasında saklanır.

---

## 4. Ön işleme ve deney protokolü

### 4.1 Ön işleme (her bölmede yalnızca train'e fit)

1. Sentinel değerler (`-999`, `-9999`) → NaN, ardından ileri doldurma; kalan boşluklar **train medyanı** ile doldurulur.
2. Train'de sabit olan sütunlar atılır (BATADAL'da `S_PU1, F_PU3, S_PU3, F_PU5, S_PU5, F_PU9, S_PU9` train boyunca sabittir).
3. `StandardScaler` → yalnızca train'e fit, val/test'e aynı dönüşüm. Kırpma (clipping) yapılmaz; dağılım dışı değerler modele olduğu gibi gider.
4. `PCA(n_components=1)` → yalnızca train'e fit. PC1, **train istatistikleriyle z-normalize** edilir (SAX kesim noktaları N(0,1) varsayar).
5. DL modelleri **tüm standartlaştırılmış özellikleri** alır. Otomata yalnızca **PC1**'i alır (yönerge gereği).

### 4.2 Bölme stratejisi

| | SKAB | BATADAL |
|---|---|---|
| Dış bölme | `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`, grup = `source_file` | Zaman sıralı %60 / %20 / %20 |
| Doğrulama | Train dosyalarının %20'si (yine **dosya bazlı**, `GroupShuffleSplit`) | %20'lik orta dilim |
| Tekrar | 5 seed × 5 fold = 25 koşu / model | 5 seed (bölme sabit, model başlatma değişir) |
| Raporlama | Fold ortalaması ± std ve fold bazlı tablo | Seed ortalaması ± std ve seed bazlı tablo |

Her fold'da train ile test dosyalarının kesişmediği `assert` ile kontrol edilir. Sequence'lar dosya (SKAB) veya bölüm (BATADAL) sınırını **geçmez**. Otomata geçişleri de yalnızca aynı dosyanın içinde sayılır.

### 4.3 Eğitim parametreleri (tüm DL modelleri)

Epoch üst sınırı 50, batch 32, `EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)`, Adam (lr=1e-3), seed ∈ {42, 123, 2026, 7, 999} (`tf.keras.utils.set_random_seed`). Sınıf dengesizliği için `class_weight="balanced"` kullanılır.

### 4.4 Karar eşiği

Tüm modeller sürekli bir skor üretir: DL için P(anomali), otomata için path probability. İkili karar eşiği **doğrulama kümesinde F1'i maksimize edecek şekilde** seçilir ve test kümesine olduğu gibi uygulanır. Test etiketleri eşik seçiminde hiç kullanılmaz. Tablolardaki "Oracle F1" yalnızca **teşhis** amaçlıdır: eşik test kümesinde seçilseydi ulaşılabilecek üst sınırdır ve sıralama kalitesini eşik transferinden ayırmak için verilir.

### 4.5 Senaryolar

| Senaryo | Tanım |
|---|---|
| Orijinal | Test verisi olduğu gibi |
| Gürültü | Standartlaştırılmış özellik uzayına `N(0, σ²)` Gaussian gürültü (σ = 0.1; eğri için σ ∈ {0, 0.1, 0.25, 0.5, 1.0}). Aynı gürültülü veri DL'ye doğrudan, otomataya PCA üzerinden verilir. Modeller **yeniden eğitilmez**. |
| Unseen | Train SAX sözlüğünde bulunmayan test pattern'ları. Otomata bunları Levenshtein ile en yakın bilinen state'e eşler. Tüm modeller bu pattern'ların kapsadığı satırlar üzerinde ayrıca değerlendirilir. |

---

## 5. Modeller

### 5.1 Derin öğrenme

Girdi: son `sequence_length = 32` zaman adımının tüm standartlaştırılmış özellikleri (`[t-31 … t]`); etiket: `t` anındaki `anomaly`.

| Model | Mimari |
|---|---|
| LSTM | LSTM(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1, sigmoid) |
| GRU | GRU(64) → Dropout(0.2) → Dense(32, ReLU) → Dense(1, sigmoid) |
| 1D-CNN | Conv1D(64, k=3) → MaxPool(2) → Conv1D(32, k=3) → GlobalAvgPool → Dropout(0.2) → Dense(32, ReLU) → Dense(1, sigmoid) |

Kayıp: binary cross-entropy.

### 5.2 Olasılıksal otomata

```
X (çok değişkenli) ──StandardScaler──PCA──► PC1 ──z-norm──► PAA (2 ölçüm → 1 değer)
   ──► SAX (alfabe a=3, kesim noktaları Φ⁻¹(i/a)) ──► sliding window (w=4, adım 1) ──► pattern'lar
   ──► her benzersiz pattern = state ──► geçiş sayıları (yalnızca normal train parçaları, dosya içi)
```

* **Geçiş olasılığı (Laplace smoothing)**: `P(Sj | Si) = (c(Si→Sj) + α) / (N(Si) + α·|S|)`, α = 1. Yönergedeki frekans formülünün sıfır-olasılık sorununu gideren standart hâlidir. α → 0 için yönerge formülüne eşittir.
* **Path probability**: son `L = 2` geçişin çarpımı, `P(seq) = Π P(S_k | S_{k-1})`. Taşmayı önlemek için log-uzayda hesaplanır.
* **Unseen pattern**: train sözlüğünde olmayan pattern Levenshtein mesafesiyle en yakın bilinen pattern'a eşlenir. Eşitlikte önce daha sık görülen, sonra alfabetik olarak önce gelen pattern seçilir (deterministik). Sistem bu state üzerinden devam eder. Eşlenen geçişin olasılığı `0.5^mesafe` benzerlik ağırlığıyla çarpılır.
* **Karar**: `P(seq) ≤ eşik` → anomali. Eşik doğrulamada F1'e göre seçilir.
* **Güven skoru**: kararı veren path probability'nin kendisi. Seviye: `P ≤ eşik` → Low, `eşik < P ≤ √eşik` → Medium, `P > √eşik` → High. Yönergedeki örnekle aynı tanım (`Confidence Score: 0.108 (Low)`).
* **Satır hizalaması**: her pattern `paa_segment_size · window_size` ham satırı kapsar. Her satırın skoru, o satırın SAX sembolünde **biten** pattern'dan alınır, yani yalnızca geçmiş ve o anki veriyi kullanır (nedensel). Böylece tahmin vektörü etiket vektörüyle birebir aynı uzunluktadır (eski sürümdeki kayma hatası giderildi).

---

## 6. Sonuçlar ve analiz

Tüm tablolar `results/summary_tables.md` dosyasından alınmıştır. "F1" her yerde **anomali sınıfının** (pozitif sınıf = 1) ikili F1 skorudur. Hepsine "anomali" diyen önemsiz (trivial) sınıflandırıcının F1 değeri her tabloda referans olarak verilir: SKAB'da **0.517**, BATADAL'da **0.175**. Bu değerin altında kalan bir model, hiçbir şey öğrenmemiş bir sınıflandırıcıdan daha kötüdür.

### 6.0 Rapor şablonu tabloları (Tablo 1–5)

Bu bölüm, ders kapsamında verilen rapor şablonundaki (`yazlab2-EK`) beş tabloyu aynı düzende verir. Şablondaki SWaT/WADI sütunları bu projede kullanılan **SKAB** ve **BATADAL** ile değiştirilmiştir. Ayrıntılı yorumlar §6.1–6.11'dedir.

**Tablo 1: Model Performansı ve Stabilitesi** (anomali sınıfı F1, ortalama ± standart sapma; SKAB 5 seed × 5 fold, BATADAL 5 seed)

| Model | SKAB | BATADAL |
|---|---|---|
| LSTM | 0.852 ± 0.067 | 0.160 ± 0.213 |
| GRU | 0.835 ± 0.092 | 0.163 ± 0.247 |
| 1D-CNN | 0.842 ± 0.080 | 0.000 ± 0.000 |
| Automata | 0.516 ± 0.032 | 0.164 ± 0.000 |
| *Hepsi "anomali" (taban)* | *0.517* | *0.175* |

**Tablo 2: Gürültü Etkisi ve Unseen Senaryo Analizi** (Gürültülü: σ = 0.1; Det. Rate = unseen satırlarda recall; Map. Acc. = Levenshtein eşlemesi sonrası unseen satırlarda karar doğruluğu)

| Model | SKAB Orijinal | SKAB Gürültülü | SKAB Det. Rate | SKAB Map. Acc. | BATADAL Orijinal | BATADAL Gürültülü | BATADAL Det. Rate | BATADAL Map. Acc. |
|---|---|---|---|---|---|---|---|---|
| LSTM | 0.852 | 0.852 | 0.844 | 0.977 | 0.160 | 0.165 | –¹ | 1.000 |
| GRU | 0.835 | 0.833 | 0.755 | 0.966 | 0.163 | 0.159 | –¹ | 1.000 |
| 1D-CNN | 0.842 | 0.840 | 0.813 | 0.972 | 0.000 | 0.000 | –¹ | 1.000 |
| Automata | 0.516 | 0.517 | 1.000 | 0.212 | 0.164 | 0.168 | –¹ | 0.375 |

¹ BATADAL test kümesindeki 16 unseen satırın hiçbiri saldırı olmadığı için recall tanımsızdır.

**Tablo 3: Cross-Dataset Performans Karşılaştırması**: aşağıda §6.11'de, F1 ve ROC-AUC matrisi olarak.

**Tablo 4: Automata Parametre Duyarlılık Analizi** (F1; değişmeyen parametre sabit değerinde: window = 4, alphabet = 3)

| Veri seti | Parametre | Değer = 3 | Değer = 4 | Değer = 5 | Değer = 6 |
|---|---|---|---|---|---|
| SKAB | Window Size | 0.521 | 0.516 | 0.524 | 0.517 |
| SKAB | Alphabet Size | 0.516 | 0.526 | 0.518 | 0.508 |
| BATADAL | Window Size | 0.103 | 0.164 | 0.203 | 0.157 |
| BATADAL | Alphabet Size | 0.164 | 0.260 | 0.000 | 0.183 |

**Tablo 5: Modellerin Çalışma Süresi (Runtime) Karşılaştırması** (saniye, CPU; bir fold / bir seed için ortalama)

| Model | SKAB Training Time | SKAB Inference Time | BATADAL Training Time | BATADAL Inference Time |
|---|---|---|---|---|
| LSTM | 13.79 | 0.155 | 3.51 | 0.126 |
| GRU | 14.69 | 0.115 | 3.97 | 0.126 |
| 1D-CNN | 7.02 | 0.050 | 2.05 | 0.061 |
| Automata | < 0.01 | 0.002 | < 0.01 | 0.004 |

### 6.1 SKAB: model karşılaştırması (5 seed × 5 fold = 25 koşu)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1 |
|---|---|---|---|---|---|---|---|
| Automata | 0.398 ± 0.055 | 0.360 ± 0.022 | 0.927 ± 0.110 | **0.516 ± 0.032** | 0.451 ± 0.059 | 0.341 ± 0.032 | 0.533 ± 0.025 |
| LSTM | 0.905 ± 0.040 | 0.927 ± 0.079 | 0.802 ± 0.110 | **0.852 ± 0.067** | 0.910 ± 0.063 | 0.911 ± 0.055 | 0.877 ± 0.060 |
| GRU | 0.894 ± 0.053 | 0.909 ± 0.104 | 0.798 ± 0.146 | **0.835 ± 0.092** | 0.925 ± 0.050 | 0.922 ± 0.046 | 0.883 ± 0.059 |
| 1D-CNN | 0.891 ± 0.063 | 0.898 ± 0.134 | 0.816 ± 0.112 | **0.842 ± 0.080** | 0.927 ± 0.046 | 0.924 ± 0.042 | 0.891 ± 0.054 |

![SKAB model karşılaştırması](results/SKAB_model_comparison.png)

**Yorum.**

* Üç DL modeli birbirine çok yakındır (F1 0.835–0.852, AUC 0.91–0.93). Aralarındaki farklar istatistiksel olarak anlamlı değildir (§6.7). Bu sonuç literatürle uyumludur. Chung vd. (2014) LSTM ile GRU arasında tutarlı bir üstünlük bulamamıştır. Bai vd. (2018) ise konvolüsyonel ağların dizi modellemede tekrarlayan ağlarla en az eşit performans gösterdiğini raporlar. Kısa pencerelerde (32 adım) belirleyici olan mimari değil, girdi temsilidir.
* Otomata SKAB'da **önemsiz sınıflandırıcı düzeyindedir**: F1 0.516, taban değer 0.517. ROC-AUC = 0.45 < 0.5, yani path probability bu veri setinde anomaliyi ayırt etmiyor. Doğrulamada F1'i maksimize eden eşik neredeyse her satırı anomali sayar (recall 0.93, accuracy 0.40). Nedeni §6.9'da ablasyonla gösterilmiştir. Kısaca: SKAB'da anomaliyi taşıyan sinyal **Volume Flow RateRMS**'dir, ancak global PCA'nın PC1'i deneyler arasında kayan **Temperature/Thermocouple** eksenine oturur.
* Fold bazında DL F1 0.60–0.95 arasında değişir. `valve1/0.csv` dosyasını içeren fold'lar her seed'de zordur (F1 0.69–0.80). En düşük değerler seed 2026 fold 2 (0.64–0.71) ve seed 7 fold 3'teki GRU'dur (0.60). Değişkenliğin kaynağı seed değil, **hangi deney dosyalarının test edildiğidir**. Dosya bazlı bölmenin (StratifiedGroupKFold) neden zorunlu olduğu da buradan görülür: satır bazlı rastgele bölme aynı deneyin komşu satırlarını train ve test'e dağıtır ve bu zorluk görünmez olurdu.

<details>
<summary>SKAB fold bazlı sonuçlar (F1, orijinal senaryo, 25 satır)</summary>

| Seed | Fold | Test dosyaları | Automata | LSTM | GRU | 1D-CNN |
|---|---|---|---|---|---|---|
| 7 | 1 | valve1/15, valve1/2, valve1/8, valve2/2 | 0.495 | 0.831 | 0.799 | 0.798 |
| 7 | 2 | valve1/10, valve1/13, valve1/3, valve2/1 | 0.537 | 0.934 | 0.936 | 0.942 |
| 7 | 3 | valve1/12, valve1/4, valve1/6, valve2/0 | 0.489 | 0.894 | 0.598 | 0.751 |
| 7 | 4 | valve1/1, valve1/11, valve1/5, valve2/3 | 0.577 | 0.858 | 0.847 | 0.788 |
| 7 | 5 | valve1/0, valve1/14, valve1/7, valve1/9 | 0.525 | 0.771 | 0.768 | 0.790 |
| 42 | 1 | valve1/10, valve1/12, valve1/2, valve2/2 | 0.511 | 0.832 | 0.859 | 0.760 |
| 42 | 2 | valve1/13, valve1/3, valve1/9, valve2/1 | 0.500 | 0.917 | 0.945 | 0.934 |
| 42 | 3 | valve1/15, valve1/4, valve1/6, valve2/0 | 0.514 | 0.904 | 0.931 | 0.920 |
| 42 | 4 | valve1/11, valve1/14, valve1/5, valve1/7 | 0.524 | 0.897 | 0.897 | 0.893 |
| 42 | 5 | valve1/0, valve1/1, valve1/8, valve2/3 | 0.543 | 0.778 | 0.775 | 0.776 |
| 123 | 1 | valve1/12, valve1/2, valve1/6, valve2/2 | 0.511 | 0.872 | 0.782 | 0.886 |
| 123 | 2 | valve1/13, valve1/3, valve1/8, valve2/1 | 0.507 | 0.924 | 0.946 | 0.938 |
| 123 | 3 | valve1/15, valve1/4, valve1/9, valve2/0 | 0.462 | 0.903 | 0.856 | 0.877 |
| 123 | 4 | valve1/11, valve1/14, valve1/5, valve1/7 | 0.541 | 0.889 | 0.900 | 0.899 |
| 123 | 5 | valve1/0, valve1/1, valve1/10, valve2/3 | 0.569 | 0.763 | 0.742 | 0.782 |
| 999 | 1 | valve1/12, valve1/2, valve1/6, valve2/2 | 0.494 | 0.779 | 0.767 | 0.759 |
| 999 | 2 | valve1/10, valve1/13, valve1/4, valve2/0 | 0.522 | 0.920 | 0.950 | 0.942 |
| 999 | 3 | valve1/15, valve1/3, valve1/9, valve2/1 | 0.512 | 0.893 | 0.906 | 0.910 |
| 999 | 4 | valve1/1, valve1/11, valve1/5, valve2/3 | 0.577 | 0.839 | 0.826 | 0.862 |
| 999 | 5 | valve1/0, valve1/14, valve1/7, valve1/8 | 0.483 | 0.773 | 0.795 | 0.788 |
| 2026 | 1 | valve1/13, valve1/2, valve1/3, valve1/8 | 0.439 | 0.900 | 0.881 | 0.873 |
| 2026 | 2 | valve1/10, valve1/12, valve1/4, valve2/0 | 0.497 | 0.710 | 0.644 | 0.676 |
| 2026 | 3 | valve1/15, valve1/9, valve2/1, valve2/2 | 0.509 | 0.913 | 0.902 | 0.911 |
| 2026 | 4 | valve1/11, valve1/14, valve1/5, valve1/7 | 0.529 | 0.893 | 0.901 | 0.902 |
| 2026 | 5 | valve1/0, valve1/1, valve1/6, valve2/3 | 0.533 | 0.717 | 0.733 | 0.687 |

</details>

### 6.2 BATADAL: model karşılaştırması (zaman sıralı test kümesi, 5 seed)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1 |
|---|---|---|---|---|---|---|---|
| Automata | 0.866 ± 0.000 | 0.204 ± 0.000 | 0.138 ± 0.000 | **0.164 ± 0.000** | 0.617 ± 0.000 | 0.145 ± 0.000 | 0.230 ± 0.000 |
| LSTM | 0.891 ± 0.015 | 0.251 ± 0.155 | 0.225 ± 0.388 | **0.160 ± 0.213** | 0.963 ± 0.023 | 0.587 ± 0.116 | 0.787 ± 0.080 |
| GRU | 0.904 ± 0.019 | 0.208 ± 0.290 | 0.138 ± 0.218 | **0.163 ± 0.247** | 0.961 ± 0.010 | 0.536 ± 0.066 | 0.763 ± 0.040 |
| 1D-CNN | 0.884 ± 0.008 | 0.000 ± 0.000 | 0.000 ± 0.000 | **0.000 ± 0.000** | 0.056 ± 0.026 | 0.051 ± 0.001 | 0.175 ± 0.000 |

Seed bazlı test sonuçları (F1 / Recall / Precision):

| Seed | Automata | LSTM | GRU | 1D-CNN |
|---|---|---|---|---|
| 42 | 0.164 / 0.138 / 0.204 | 0.580 / 1.000 / 0.408 | 0.638 / 0.562 / 0.738 | 0.000 / 0.000 / 0.000 |
| 123 | 0.164 / 0.138 / 0.204 | 0.109 / 0.062 / 0.417 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| 2026 | 0.164 / 0.138 / 0.204 | 0.044 / 0.025 / 0.182 | 0.177 / 0.125 / 0.303 | 0.000 / 0.000 / 0.000 |
| 7 | 0.164 / 0.138 / 0.204 | 0.065 / 0.037 / 0.250 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| 999 | 0.164 / 0.138 / 0.204 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

![BATADAL model karşılaştırması](results/BATADAL_model_comparison.png)

**Yorum: sıralama iyi, eşik transferi kötü.** BATADAL tablosu ilk bakışta "tüm modeller başarısız" gibi görünür. ROC-AUC ve Oracle F1 sütunları ise farklı bir hikâye anlatır:

* LSTM ve GRU saldırı satırlarını normal satırlardan **çok iyi sıralar**: 5 seed'in hepsinde AUC 0.92–0.98, oracle F1 ≈ 0.76–0.79. Kalibre F1'in 0 ile 0.64 arasında oynamasının nedeni sıralama değil, **eşiğin** doğrulamadan teste taşınamamasıdır.
* Eşik, doğrulama dilimindeki **tek** saldırı olayına (37 satır) göre seçilir. Test dilimindeki iki saldırı farklı bir alt sistemi hedefler. Ortalama |z| sapması en büyük değişkenler, normal train satırlarına göre:

  | Bölüm | En çok sapan değişkenler (mutlak z) |
  |---|---|
  | Train saldırıları | `F_PU11` (4.8), `S_PU11` (4.7) |
  | Doğrulama saldırısı | `P_J302` (1.1), `P_J307` (1.1) |
  | Test saldırıları | **`F_PU6` (38.6)**, `S_PU6` (25.6), `F_PU7` (2.1) |

  Test'teki asıl saldırı (73 satır) sırasında **PU6 pompası satırların %81'inde çalışır**. Bu pompa train boyunca satırların yalnızca %0.08'inde açıktır. Test saldırısı, modellerin hiç görmediği bir çalışma rejimidir. Doğrulamadaki küçük basınç sapmasına göre ayarlanan eşik bu rejimde rastgele bir yere düşer. Seed 42'de LSTM recall = 1.0 iken diğer seed'lerde recall ≈ 0 olmasının nedeni budur.
* **1D-CNN sistematik olarak ters sıralar** (AUC 0.03–0.09, beş seed'de de). Saldırı satırlarına normal satırlardan daha düşük anomali olasılığı verir. Kuvvetli bir sinyal ters yönde öğrenilmiştir. Gözlem: saldırı bölgesi dağılım dışıdır (PU6, z ≈ 38). ReLU tabanlı konvolüsyon + global ortalama havuzlama, eğitimde görülmemiş büyüklükteki girdilere monoton tepki vermek zorunda değildir. LSTM/GRU'nun tanh/sigmoid kapıları ise doyuma girerek sınırlı kalır. Bu bir **hipotezdir**; doğrulamak için PU6 sütunu çıkarılarak veya kırpılarak deney tekrarlanmalıdır (§7).
* Otomata deterministiktir (std = 0): eğitimde rastgelelik yoktur. AUC 0.62 ile şansın üzerindedir, F1 0.164 ile taban değere (0.175) yakındır. PC1, 43 değişkenin tek bir doğrusal birleşimidir. Test saldırısını ayıran PU6 bilgisi PC1'e çok küçük bir ağırlıkla girer.
* **Accuracy yanıltıcıdır**: hiç saldırı yakalamayan 1D-CNN'in accuracy'si 0.884'tür (test %90.4 normal). Bu yüzden karşılaştırmalar F1, PR-AUC ve oracle F1 üzerinden yapılmıştır (Saito & Rehmsmeier, 2015).

![BATADAL zaman çizelgesi](results/BATADAL_timeline.png)

Zaman çizelgesi (seed 42) bu yorumu görsel olarak doğrular. LSTM ve GRU olasılıkları 400–473 aralığındaki saldırı boyunca belirgin şekilde yükselir (LSTM ≈ 0.4, GRU ≈ 0.15–0.25), normal bölgelerde ise ≈ 0.05'te kalır. Sıralama bu yüzden iyidir. Mutlak seviye düşük olduğu için, sonucu doğrulamada seçilen eşiğin bu bandın altına mı üstüne mi düştüğü belirler. 1D-CNN'in tepeleri ise saldırı dışındaki bölgelerdedir. Otomatanın path probability'si saldırının başında ve sonunda eşiğin altına iner, ama aynı düşüşler normal bölgelerde de görülür.

### 6.3 Veri setleri arası karşılaştırma

| | SKAB | BATADAL |
|---|---|---|
| Anomali türü | Vana deneylerinde **uzun, sürekli** anomali blokları (%35) | **Kısa, seyrek** siber saldırılar (%5; test %9.6) |
| Değerlendirme | 20 bağımsız deney dosyası, 5-fold | Tek zaman serisi, tek test dilimi |
| Taban F1 (hepsi anomali) | 0.517 | 0.175 |
| En iyi DL F1 / AUC | LSTM 0.852 / 1D-CNN 0.927 | LSTM 0.160 / LSTM 0.963 |
| DL arası fark | Yok (anlamsız) | Var: 1D-CNN ters sıralar |
| Otomata F1 / AUC | 0.516 / 0.451 (şans altı) | 0.164 / 0.617 (şans üstü) |
| Seed hassasiyeti | Düşük (std 0.07–0.09, çoğu fold kaynaklı) | **Çok yüksek** (LSTM F1 0.00–0.58) |

* **Performans veri setine güçlü biçimde bağlıdır.** SKAB'da DL modelleri anomaliyi hem sıralıyor hem de doğru eşikliyor. Train ve test aynı fiziksel düzenekten gelir ve anomali türleri (vana kapanması vb.) dosyalar arasında tekrarlanır. BATADAL'da her saldırı başka bir alt sistemi hedefler. Train'de görülen 2 saldırı, test'tekileri temsil etmez. Bu, supervised anomali tespitinin temel sınırıdır: model yalnızca gördüğü saldırı türünü öğrenir (Taormina vd., 2018).
* **Otomata iki veri setinde zıt yönde hata yapar.** SKAB'da ROC-AUC < 0.5'tir: deneyler arası sıcaklık kayması PC1'i taşır ve test dosyası train dağılımının dışına düşer (§6.9). BATADAL'da sinyal zayıf ama doğru yöndedir (AUC 0.62): tek bir sürekli sistemde PC1 dağılımı train ve test arasında daha kararlıdır.
* **DL ile otomata arasındaki fark mimariden çok girdi boyutundan kaynaklanır.** DL 8 (SKAB) / 36 (BATADAL) değişkenin tamamını görür. Otomata yönerge gereği yalnızca PC1'i görür; SKAB'da PC1 varyansın %29.5'ini açıklar. Ablasyonda PC1 anomaliyi taşıyan sensöre yönlendirildiğinde otomata AUC'si 0.45'ten 0.66'ya çıkar (§6.9). Tersine, DL modelleri yalnızca PC1 ile eğitildiğinde SKAB F1'leri 0.85'ten ≈ 0.51'e düşer (§6.11).

### 6.4 Gürültü etkisi

Gürültü, standartlaştırılmış özellik uzayına eklenir (σ = 1, bir standart sapma demektir). Modeller yeniden eğitilmez.

| Model | SKAB σ=0 | σ=0.1 | σ=0.25 | σ=0.5 | σ=1.0 | Toplam düşüş |
|---|---|---|---|---|---|---|
| Automata | 0.516 | 0.517 | 0.520 | 0.522 | 0.522 | +0.006 |
| LSTM | 0.852 | 0.852 | 0.846 | 0.822 | 0.742 | −0.110 |
| GRU | 0.835 | 0.833 | 0.822 | 0.779 | 0.688 | −0.147 |
| 1D-CNN | 0.842 | 0.840 | 0.833 | 0.801 | 0.708 | −0.134 |

| Model | BATADAL σ=0 | σ=0.1 | σ=0.25 | σ=0.5 | σ=1.0 |
|---|---|---|---|---|---|
| Automata | 0.164 | 0.168 | 0.158 | 0.155 | 0.124 |
| LSTM | 0.160 | 0.165 | 0.164 | 0.167 | 0.141 |
| GRU | 0.163 | 0.159 | 0.169 | 0.191 | 0.153 |
| 1D-CNN | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

![SKAB gürültü dayanıklılığı](results/SKAB_noise_robustness.png)

* **Küçük gürültü (σ = 0.1) hiçbir modeli anlamlı şekilde etkilemez.** SKAB'da ΔF1 ≤ 0.003. Eşleştirilmiş Wilcoxon testinde yalnızca GRU'nun düşüşü (0.0027) anlamlıdır (p = 0.003). Bu düşüş istatistiksel olarak anlamlı olsa da pratikte ihmal edilebilir.
* **Büyük gürültüde (σ ≥ 0.5) DL modelleri belirgin şekilde bozulur.** GRU en hassastır (−0.147), LSTM en dayanıklıdır (−0.110). Eğitim dağılımı dışına çıkan girdiler, öğrenilmiş karar sınırlarını kaydırır.
* **Otomatanın "dayanıklılığı" görünüştedir.** F1 sabit kalır, çünkü model zaten neredeyse her satırı anomali olarak işaretlemektedir. Gürültünün bozacağı bir ayrım yoktur. Yapısal bir neden de vardır: PCA gürültüyü 8 boyuttan tek boyuta ortalar (PC1 yükleri birim normlu), PAA ise iki ölçümü ortalayarak varyansı yarıya indirir. SAX, sürekli değeri yalnızca 3 sembolden birine eşlediği için küçük sapmalar sembolü değiştirmez. Bu, Lin vd. (2007)'nin SAX'ın gürültüye karşı düşük hassasiyet beklentisiyle uyumludur, ama burada performansı korumaz.
* BATADAL'da eğriler seed'ler arası büyük varyansın içinde kalır. Gürültüyle F1'in hafif yükselmesi (GRU σ=0.5: 0.191) eşik transferindeki rastlantısallığın yan etkisidir, gerçek bir iyileşme değildir.

### 6.5 Unseen veri davranışı

Unseen senaryosu yönergedeki tanımla birebir uygulanmıştır: train SAX sözlüğünde olmayan test pattern'ları unseen sayılır, Levenshtein ile en yakın bilinen state'e eşlenir ve sistem o state üzerinden devam eder.

| | SKAB | BATADAL |
|---|---|---|
| Test pattern'larının unseen oranı | %1.1 ± %2.6 | %1.9 |
| Unseen pattern içeren fold sayısı | 12 / 25 | 1 / 1 |
| Kapsanan satır (ortalama) | 49 ± 116 | 16 |
| Ortalama Levenshtein mesafesi | 1.00 | 1.00 |
| Unseen satırlardaki gerçek anomali oranı | %21 ± %28 | **%0** |

Unseen satırlar üzerinde modellerin başarısı (ortalama ± std, yalnızca unseen satırı olan koşular):

| Model | SKAB Unseen F1 | SKAB Recall (Det. Rate) | SKAB Accuracy | BATADAL Accuracy |
|---|---|---|---|---|
| Automata | 0.558 ± 0.208 | 1.000 | 0.212 ± 0.283 | 0.375 |
| LSTM | 0.904 ± 0.087 | 0.844 ± 0.144 | 0.977 ± 0.036 | 1.000 |
| GRU | 0.825 ± 0.211 | 0.755 ± 0.272 | 0.966 ± 0.062 | 1.000 |
| 1D-CNN | 0.880 ± 0.104 | 0.813 ± 0.176 | 0.972 ± 0.042 | 1.000 |

> `summary_tables.md` içindeki "Det. Rate" = unseen satırlarda recall, "Map. Acc." = unseen satırlarda accuracy. BATADAL'da unseen satırların hiçbiri saldırı olmadığı için recall/F1 tanımsızdır ("–").

* **Unseen pattern'lar nadirdir ve hepsi 1 düzenleme uzaklığındadır.** w = 4, a = 3 için teorik 81 pattern'ın SKAB'da ortalama 35'i, BATADAL'da 64'ü train'de görülür. Testte karşılaşılan unseen pattern'ların hepsi train sözlüğüne tek sembol uzaklıktadır (ortalama mesafe 1.00). Levenshtein eşlemesi her durumda tek düzenlemelik bir komşu bulmuştur.
* **Unseen ≠ anomali.** BATADAL'daki 16 unseen satırın hiçbiri saldırı değildir; SKAB'da ortalama yalnızca %21'i anomalidir (veri setinin genel oranı %35). Görülmemiş bir pattern, yeni ama zararsız bir rejim de olabilir.
* Otomata SKAB'da unseen satırların tamamını anomali olarak işaretler (recall 1.0, accuracy 0.21). İki neden vardır: SKAB eşiği zaten neredeyse her satırı anomali sayacak kadar yüksektir (§6.1), ve eşlenen geçişin olasılığı `0.5^mesafe` ile ayrıca cezalandırılır. Yani **"görülmemiş" bilgisini doğrudan "anomali" kararına çevirir**. BATADAL'da bu, 16 normal satırın 10'unu yanlış alarm yapar (accuracy 0.375). DL modelleri aynı satırlarda %97–100 accuracy verir: tek bir PC1 penceresinde "yeni" görünen davranış, 36 değişkenin tamamında tanıdıktır.
* Bu bulgu, unseen pattern cezasının (`unseen_distance_penalty`) bir **tasarım tercihi** olduğunu gösterir. Daha yüksek ceza daha yüksek recall ama daha fazla yanlış alarm demektir; değer config'den değiştirilebilir.

### 6.6 Parametre etkileri (window size, alphabet size)

Yönergedeki iki aşamalı tasarım: sabit (w = 4, a = 3) karşılaştırma + w ∈ {3,4,5,6} (a = 3) ve a ∈ {3,4,5,6} (w = 4) varyasyonu. SKAB değerleri 25 bölmenin ortalamasıdır.

| | SKAB F1 | SKAB durum | SKAB yoğunluk | BATADAL F1 | BATADAL durum | BATADAL yoğunluk | Teorik üst sınır (aʷ) |
|---|---|---|---|---|---|---|---|
| w=3, a=3 | 0.521 | 16.6 | 0.127 | 0.103 | 25 | 0.102 | 27 |
| **w=4, a=3** | **0.516** | **34.7** | **0.058** | **0.164** | **64** | **0.035** | **81** |
| w=5, a=3 | 0.524 | 68.5 | 0.028 | 0.203 | 143 | 0.013 | 243 |
| w=6, a=3 | 0.517 | 130.7 | 0.014 | 0.157 | 274 | 0.006 | 729 |
| w=4, a=4 | 0.526 | 68.5 | 0.030 | 0.260 | 165 | 0.013 | 256 |
| w=4, a=5 | 0.518 | 120.3 | 0.017 | 0.000 | 300 | 0.007 | 625 |
| w=4, a=6 | 0.508 | 178.3 | 0.012 | 0.183 | 469 | 0.004 | 1296 |

Geçiş yoğunluğu = gözlenen farklı geçiş sayısı / |S|².

![Parametre duyarlılığı](results/param_sensitivity.png)

* **Durum sayısı üstel büyür, ama teorik üst sınırın (aʷ) çok altında kalır.** SKAB'da w = 6'da 729 olası pattern'ın yalnızca 131'i görülür (%18). Zaman serisi düzgündür; ardışık SAX sembolleri bağımsız değildir ve sözlük seyrek kalır.
* **Geçiş yoğunluğu her iki parametreyle de hızla düşer** (SKAB'da w = 3 → 6: 0.127 → 0.014). Sliding window adımı 1 olduğu için bir state'ten ancak a farklı state'e geçilebilir (son sembol değişir). Bu yüzden yoğunluk en fazla a/|S| olabilir, |S| büyüdükçe matris seyrekleşir. Seyrek matriste Laplace smoothing'in payı artar ve olasılıklar düzleşir.
* **Unseen oranı büyüyen sözlükle artar** (BATADAL a = 6'da test satırlarının %18.7'si). Daha ince temsil, train'de hiç görülmemiş pattern sayısını artırır. Bu da Levenshtein eşlemesine ve cezaya bağımlılığı artırır.
* **SKAB'da F1 parametreden bağımsızdır** (0.508–0.526, hepsi taban değer 0.517 civarında). Sorun temsil çözünürlüğü değil, PC1'in içeriğidir (§6.9). Parametre ayarı yanlış sinyali düzeltemez.
* **BATADAL'da F1 kararsızdır** (0.000–0.260). Tek bir test dilimi ve tek bir doğrulama saldırısı olduğu için küçük temsil değişiklikleri eşiği bir rejimden diğerine atar. a = 5'te F1 = 0, a = 4'te ise 0.260'tır. Bu ızgaradaki en iyi değer (w=4, a=4) bilgi amaçlıdır. Test kümesine bakılarak seçilmediği için ana protokolde sabit (w=4, a=3) kullanılmıştır.
* Literatürle karşılaştırma: Lin vd. (2007) genellikle 5–8 sembollük alfabeleri önerir. Burada küçük alfabe (3–4) daha kararlıdır, çünkü eğitim kümesi küçüktür (BATADAL'da ≈ 1 200 normal PAA sembolü). Büyük alfabe |S|'yi veriye göre fazla büyütür.

### 6.7 İstatistiksel testler

**SKAB, Wilcoxon işaretli sıra testi** (eşleştirilmiş 25 seed × fold F1, Holm düzeltmesi, α = 0.05):

| Karşılaştırma | Ort. F1 | Medyan fark | p (Holm) | Anlamlı |
|---|---|---|---|---|
| Automata – LSTM | 0.516 – 0.852 | −0.361 | 3.6e−07 | evet |
| Automata – GRU | 0.516 – 0.835 | −0.348 | 3.6e−07 | evet |
| Automata – 1D-CNN | 0.516 – 0.842 | −0.358 | 3.6e−07 | evet |
| LSTM – GRU | 0.852 – 0.835 | +0.003 | 1.00 | hayır |
| LSTM – 1D-CNN | 0.852 – 0.842 | −0.008 | 1.00 | hayır |
| GRU – 1D-CNN | 0.835 – 0.842 | +0.001 | 1.00 | hayır |

**BATADAL, McNemar testi** (aynı 836 test satırı üzerinde doğru/yanlış tahmin tablosu, her seed ayrı, Holm düzeltmesi). b: yalnız model 1 doğru, c: yalnız model 2 doğru.

| Karşılaştırma | Anlamlı seed | Medyan p (Holm) | Ort. b | Ort. c |
|---|---|---|---|---|
| Automata – LSTM | 4/5 | 8.9e−03 | 36.6 | 57.8 |
| Automata – GRU | 3/5 | 6.4e−04 | 21.0 | 52.6 |
| Automata – 1D-CNN | 1/5 | 0.35 | 27.0 | 42.0 |
| LSTM – GRU | 1/5 | 0.63 | 13.6 | 24.0 |
| LSTM – 1D-CNN | 3/5 | 1.0e−02 | 28.2 | 22.0 |
| GRU – 1D-CNN | 2/5 | 0.34 | 23.8 | 7.2 |

* **Test seçimi.** SKAB'da her model aynı 25 bölmede ölçüldüğü için eşleştirilmiş, dağılımdan bağımsız Wilcoxon testi uygundur (Demšar, 2006). BATADAL'da tek bir test kümesi vardır. İki sınıflandırıcıyı aynı örnekler üzerinde karşılaştırmak için McNemar testi önerilir (Dietterich, 1998); b + c < 25 ise kesin (binom) sürüm kullanılmıştır. Çoklu karşılaştırma için Holm düzeltmesi uygulanmıştır.
* **SKAB.** DL ile otomata arasındaki fark çok güçlü ve anlamlıdır: 25 eşleşmenin 25'inde DL daha iyidir. DL modelleri arasındaki farklar anlamlı değildir. Bu veri setinde LSTM, GRU ve 1D-CNN arasında istatistiksel bir üstünlük yoktur.
* **BATADAL.** McNemar satır bazlı **doğruluğu** test eder, F1'i değil. Automata–LSTM farkının anlamlı çıkması (c > b) LSTM'in daha fazla satırı doğru sınıflandırmasından gelir (accuracy 0.891 vs 0.866). Bunun nedeni LSTM'in daha az yanlış alarm vermesidir; saldırıları daha iyi yakalaması değil. F1'ler neredeyse aynıdır (0.160 vs 0.164). Sonuçların seed'e göre değişmesi (örneğin LSTM–GRU yalnızca 1/5 seed'de anlamlı), BATADAL'da **tek bir test diliminden genelleme yapmanın riskli** olduğunu gösterir.

### 6.8 Olasılıksal açıklanabilirlik

Her karar için açıklama, modelin iç hesaplamalarından doğrudan üretilir (`ProbabilisticAutomata.explain`). Aynı girdi her zaman aynı çıktıyı verir; bu, birim testle doğrulanmıştır. Örnekler `results/BATADAL_explanations.json` ve `results/SKAB_explanations.json` dosyalarındadır.

**Örnek 1: unseen pattern, Levenshtein eşlemesi** (BATADAL, test satırları 314–315)

```json
{
  "time_step": 154,
  "state": "aacc",
  "pattern": "acca",
  "status": "unseen",
  "mapped_to": "accc",
  "edit_distance": 1,
  "transitions": [
    {"from": "aaac", "to": "aacc", "probability": 0.255102, "similarity_weight": 1.0},
    {"from": "aacc", "to": "accc", "probability": 0.294118, "similarity_weight": 0.5}
  ],
  "probability": 0.03751501,
  "path_probability": 0.03751501,
  "threshold": 0.00158382,
  "decision": "normal",
  "confidence_score": 0.03751501,
  "confidence_level": "Medium",
  "counterfactual": [
    {"alternative_pattern": "accc", "transition_probability": 0.294118, "path_probability": 0.07503001, "decision": "normal"},
    {"alternative_pattern": "accb", "transition_probability": 0.098039, "path_probability": 0.02501, "decision": "normal"}
  ]
}
```

`acca` train sözlüğünde yoktur. Ona 1 düzenleme uzaklıktaki en olası komşu `accc`'dir ve sistem bu state üzerinden devam eder. Path probability: `0.255102 × 0.294118 × 0.5 = 0.0375`. Eşik (0.00158) üzerinde olduğu için karar **normal**dir. Karşıt durum analizi: pattern gerçekten `accc` olsaydı benzerlik cezası olmazdı ve olasılık iki katına (0.075) çıkardı.

**Örnek 2: düşük olasılıklı yol, ANOMALY** (BATADAL, test satırları 610–611)

```json
{
  "time_step": 302,
  "state": "bcab",
  "state_mapped_to": "bccb",
  "pattern": "cabc",
  "status": "unseen",
  "mapped_to": "aabc",
  "edit_distance": 1,
  "transitions": [
    {"from": "cbca", "to": "bccb", "probability": 0.014925, "similarity_weight": 0.5},
    {"from": "bccb", "to": "aabc", "probability": 0.010204, "similarity_weight": 0.5}
  ],
  "path_probability": 3.807e-05,
  "threshold": 0.00158382,
  "decision": "anomaly",
  "confidence_score": 3.807e-05,
  "confidence_level": "Low"
}
```

Ardışık iki pattern da unseen'dir (`bcab → bccb`, `cabc → aabc`) ve iki geçiş de train'de çok nadirdir. `0.014925 × 0.5 × 0.010204 × 0.5 = 3.8·10⁻⁵`, eşiğin ≈ 40 kat altındadır. Karar: **anomali**.

**Örnek 3: yüksek olasılıklı (normal) yol** (BATADAL): `aaab → aabb → abbb`, `0.185 × 0.140 = 0.026`, seen, karar normal, güven Medium.

**Düşük / yüksek olasılığın yorumu.**

* Path probability, modelin "bu sembol dizisini train'deki normal davranıştan ne kadar beklerdim?" sorusuna verdiği cevaptır. Düşük olasılık anomali **adayı** demektir, kesin anomali değil. Eşik bu adaylardan hangilerinin alarm olacağını belirler.
* `confidence_score`, yönergedeki örnekle aynı şekilde path probability'nin kendisidir. `confidence_level` eşiğe göre üç kademedir: `P ≤ eşik` → Low (anomali), `eşik < P ≤ √eşik` → Medium (sınırda normal), `P > √eşik` → High (açıkça normal). Bu, kararın değil **davranışın** güvenidir: "Low" seviyesi, gözlenen yolun normal davranış altında düşük olasılıklı olduğunu ve bu yüzden anomali kararı verildiğini söyler.
* **Açıklama, modelin neden yanıldığını da gösterir.** SKAB'ın temsilci fold'unda (seed 42, fold 1) test dosyasının PC1'i baştan sona z ≈ 2–2.5 düzeyindedir. Her pattern `cccc`'dir, tek geçiş `cccc → cccc` (P = 0.960) ve path probability her satırda 0.922'dir. Doğrulamada seçilen eşik de 0.922'dir; sonuçta 2 234 pencerenin 2 228'i anomali olarak işaretlenir (`SKAB_explanations.json`). Black-box bir modelde bu teşhisi koymak için ek araç gerekirdi. Burada açıklama, sorunun model değil **temsil** (PC1 kayması) olduğunu doğrudan gösterir.

![SKAB zaman çizelgesi](results/SKAB_timeline.png)

**Otomata görselleri.**

| SKAB durum diyagramı | BATADAL durum diyagramı |
|---|---|
| ![](results/SKAB_automata_state_diagram.png) | ![](results/BATADAL_automata_state_diagram.png) |

| SKAB geçiş ısı haritası | BATADAL geçiş ısı haritası |
|---|---|
| ![](results/SKAB_automata_heatmap.png) | ![](results/BATADAL_automata_heatmap.png) |

SKAB otomatası birkaç **kendine dönüşü baskın (yapışkan) duruma** sahiptir: `cccc → cccc` 0.99, `aaaa → aaaa` 0.96, `bbbb → bbbb` 0.82. Isı haritasında köşegen baskındır. PC1 bir seviyeye oturduğunda uzun süre orada kalır. Bu seviyelerin her biri normal train verisinde görüldüğü için, test dosyası tümüyle bir seviyeye kaydığında yol olasılığı yüksek kalır. Anomali "olağandışı geçiş" olarak değil, "olağandışı seviye" olarak ortaya çıkar ve birinci dereceden geçiş modeli bunu göremez. BATADAL otomatası daha dağınıktır: tank doldurma/boşaltma döngüsü `bbbc → bbcc → bccc → cccb` (0.86, 0.50, 0.75) gibi düzenli zincirler oluşturur. Saldırılar bu zinciri bozduğunda (örnek 2) olasılık belirgin şekilde düşer.

### 6.9 Ablasyon: otomata SKAB'da neden başarısız?

Yönerge, otomatanın çok değişkenli veriden **global PCA'nın PC1'ini** almasını zorunlu kılar. Ana sonuçlar bu kurala uyar. Ek olarak, PC1'in ne taşıdığını anlamak için yalnızca otomata üzerinde bir ablasyon yapılmıştır (`--mode ablation`, 5 seed × 5 fold):

| Varyant | Deney başı kalibrasyon¹ | Global ölçekleme | Durum önseli² | F1 | ROC-AUC | PC1 varyansı | En büyük PC1 yükleri |
|---|---|---|---|---|---|---|---|
| A (ana protokol) | hayır | evet | hayır | 0.516 ± 0.032 | 0.451 ± 0.059 | 0.295 | Temperature 0.58, Thermocouple 0.58, Accelerometer1RMS 0.51 |
| B | evet | evet | hayır | 0.513 ± 0.040 | 0.492 ± 0.072 | 0.189 | Accelerometer2RMS 0.58, Accelerometer1RMS 0.56, Temperature 0.46 |
| C | evet | hayır | hayır | 0.570 ± 0.131 | 0.630 ± 0.113 | 0.475 | **Volume Flow RateRMS 0.78**, Temperature 0.47 |
| D | evet | hayır | evet | 0.561 ± 0.136 | **0.658 ± 0.122** | 0.475 | **Volume Flow RateRMS 0.78**, Temperature 0.47 |

¹ Her deney dosyası, kendi ilk 300 satırının (her SKAB deneyinin başı normal çalışmadır) ortalama/std'si ile z-skorlanır. Bu, etiket kullanmaz. ² `P(seq) = π(S₀) · Π P(Sₖ|Sₖ₋₁)`, yani durumun kendisinin nadirliği de hesaba katılır.

* **Ana protokolde PC1 yanlış sinyale oturur.** Temperature ve Thermocouple deneyler arasında birkaç standart sapma kayar (ortam sıcaklığı, deney sırası), dolayısıyla global varyansın en büyük kaynağıdır. Anomaliyi taşıyan Volume Flow RateRMS (vana kapanınca debi düşer) PC1'e yalnızca ≈ 0.18 ağırlıkla girer.
* **Deney başı kalibrasyon + ölçeksiz PCA (C)**, PC1'i debiye yönlendirir (yük 0.78) ve AUC 0.45'ten 0.63'e çıkar. Durum önseli eklemek (D) AUC'yi 0.66'ya taşır. "Bu seviyede hiç bulunmamalıydım" bilgisi, geçiş olasılığının göremediği seviye anomalilerini kısmen yakalar.
* **Ablasyon bile DL'nin gerisindedir** (AUC 0.66 vs 0.93). Tek boyuta indirgeme, 3 sembollük ayrıklaştırma ve birinci dereceden Markov varsayımı bilgi kaybettirir. Yorumlanabilirliğin bedeli budur (Rudin, 2019, bu bedelin her zaman ödenmesi gerekmediğini savunur; burada ödenmiştir).
* Bu varyantlar yönergenin dışında kaldığı için **ana sonuç tablolarında kullanılmamıştır**; yalnızca teşhis amaçlıdır.

### 6.10 Çalışma süreleri ve model yapısı

| Model | SKAB eğitim (s) | SKAB çıkarım (s) | BATADAL eğitim (s) | BATADAL çıkarım (s) | Epoch / durum |
|---|---|---|---|---|---|
| Automata | < 0.01 | 0.002 | < 0.01 | 0.004 | 34.7 durum (SKAB), 64 durum (BATADAL) |
| LSTM | 13.8 ± 2.2 | 0.155 | 3.5 ± 0.3 | 0.126 | 6.8 epoch |
| GRU | 14.7 ± 1.9 | 0.115 | 4.0 ± 0.2 | 0.126 | 6.8–7.4 epoch |
| 1D-CNN | 7.0 ± 1.3 | 0.050 | 2.1 ± 0.2 | 0.061 | 6.4–6.8 epoch |

CPU (TensorFlow 2.21, Windows; GPU yok). Otomata eğitimi bir sayım işlemidir ve DL'den 3–4 büyüklük mertebesi hızlıdır. Early stopping tüm DL modellerini 50 epoch sınırının çok altında (≈ 7 epoch) durdurmuştur: doğrulama kaybı 1–2 epoch sonra artmaya başlar. Küçük veri setlerinde hızlı aşırı öğrenme beklenen bir durumdur.

Diğer görseller:

| | SKAB | BATADAL |
|---|---|---|
| Confusion matrix | ![](results/SKAB_confusion_matrices.png) | ![](results/BATADAL_confusion_matrices.png) |
| ROC / PR | ![](results/SKAB_roc_pr_curves.png) | ![](results/BATADAL_roc_pr_curves.png) |
| Gürültü eğrisi | ![](results/SKAB_noise_robustness.png) | ![](results/BATADAL_noise_robustness.png) |

### 6.11 Çapraz veri seti genellenebilirliği (Tablo 3)

SKAB (8 sensör) ve BATADAL (36 sensör) aynı özellik uzayını paylaşmaz. Bu yüzden bir veri setinde eğitilen modelin diğerinde test edilebilmesi için **tüm modeller ortak tek boyutlu temsil olan z-normalize PC1 dizisini** kullanır (`--mode cross`, [`cross_dataset_pipeline.py`](src/pipelines/cross_dataset_pipeline.py)):

* Her veri setinin PC1'i, o veri setinin **kendi train bölümünde** fit edilen scaler + PCA ile üretilir. Bu adım etiket kullanmaz, yalnızca ölçek uyumu sağlar.
* Model kaynak veri setinin train bölümünde eğitilir. Early stopping ve eşik **kaynak** doğrulama kümesinde seçilir. Test, hedef veri setinin test bölümündedir; hedef etiketleri yalnızca metrik hesabında kullanılır.
* SKAB için her seed'de farklı bir dosya bölmesi (StratifiedGroupKFold'un bir fold'u) kullanılır, BATADAL için zaman sıralı 60/20/20. 5 seed.
* Köşegen hücreler (train = test), aynı PC1 temsiliyle **veri seti içi referanstır**. Ana tablolardan farklıdır, çünkü orada DL tüm sensörleri görür.

**Tablo 3: Cross-Dataset Performans Karşılaştırması (F1, ortalama ± std)**

| Model | Train / Test | SKAB | BATADAL |
|---|---|---|---|
| LSTM | Train: SKAB | *0.514 ± 0.017* | 0.173 ± 0.010 |
| LSTM | Train: BATADAL | 0.301 ± 0.056 | *0.004 ± 0.007* |
| GRU | Train: SKAB | *0.506 ± 0.021* | 0.138 ± 0.069 |
| GRU | Train: BATADAL | 0.173 ± 0.152 | *0.072 ± 0.045* |
| 1D-CNN | Train: SKAB | *0.507 ± 0.023* | 0.182 ± 0.040 |
| 1D-CNN | Train: BATADAL | 0.329 ± 0.091 | *0.017 ± 0.033* |
| Automata | Train: SKAB | *0.490 ± 0.026* | 0.175 ± 0.000 |
| Automata | Train: BATADAL | 0.293 ± 0.057 | *0.164 ± 0.000* |
| *Hepsi "anomali" (taban)* | | *0.517* | *0.175* |

**ROC-AUC (aynı deney)**

| Model | Train / Test | SKAB | BATADAL |
|---|---|---|---|
| LSTM | Train: SKAB | *0.636 ± 0.072* | 0.575 ± 0.081 |
| LSTM | Train: BATADAL | 0.462 ± 0.095 | *0.436 ± 0.085* |
| GRU | Train: SKAB | *0.634 ± 0.070* | 0.535 ± 0.076 |
| GRU | Train: BATADAL | 0.358 ± 0.057 | *0.396 ± 0.014* |
| 1D-CNN | Train: SKAB | *0.650 ± 0.079* | 0.637 ± 0.073 |
| 1D-CNN | Train: BATADAL | 0.374 ± 0.066 | *0.241 ± 0.013* |
| Automata | Train: SKAB | *0.449 ± 0.065* | 0.407 ± 0.015 |
| Automata | Train: BATADAL | 0.358 ± 0.044 | *0.617 ± 0.000* |

İtalik hücreler köşegendir (veri seti içi).

**Yorum.**

* **Veri setleri arasında anlamlı bir aktarım yoktur.** SKAB → BATADAL yönünde tüm modellerin F1'i taban değere eşittir (0.14–0.18 vs 0.175). Modeller ya her şeye anomali der ya da rastgele karar verir. BATADAL → SKAB yönünde F1 (0.17–0.33) tabanın (0.517) çok altındadır ve AUC < 0.5'tir. BATADAL'da öğrenilen "anomali yönü" SKAB'da ters çalışır. Tek istisna SKAB'da eğitilen 1D-CNN'in BATADAL'daki zayıf sıralama sinyalidir (AUC 0.64), ama eşik aktarılamadığı için F1'e yansımaz.
* **Nedeni fizikseldir, model değildir.** İki sistemin PC1'i farklı fiziksel büyüklükleri temsil eder: SKAB'da sıcaklık/titreşim, BATADAL'da tank seviyeleri ve pompa debileri. Ayrıca PCA bileşeninin işareti her veri setinde ayrı belirlenir, yani "yüksek PC1" iki sistemde aynı anlama gelmez. Bir vana deneyindeki anomali kalıbının su şebekesine yapılan siber saldırıya benzemesi için bir neden yoktur. Bu sonuç, anomali tespitinin alan (domain) bilgisine ne kadar bağlı olduğunu gösterir.
* **Köşegen, DL'nin üstünlüğünün kaynağını ortaya koyar.** Aynı PC1 girdisiyle DL'nin SKAB F1'i **0.85'ten ≈ 0.51'e** düşer ve otomata (0.49) ile aynı düzeye gelir. Ana sonuçlardaki büyük fark (§6.1) mimariden değil, DL'nin **8 sensörün tamamını** görmesinden kaynaklanır. Bu, §6.9'daki ablasyonla tutarlıdır: SKAB'da anomali bilgisi PC1'de değil, debi sensöründedir.
* **Aynı 1-D girdiyle BATADAL'da otomata DL'den iyidir.** PC1-only DL modelleri BATADAL'da ters sıralar (AUC 0.24–0.44, F1 ≈ 0–0.07), otomata ise şansın üzerinde kalır (AUC 0.617, F1 0.164). Yalnızca ~1 200 normal PAA sembolüyle eğitilen bir Markov modeli, aynı bilgiyle eğitilen ve aşırı öğrenmeye açık DL modellerinden daha kararlı genelleme yapar. Bu, "eşit girdi koşulunda" yapılan tek adil karşılaştırmadır ve otomatanın küçük veri rejimindeki avantajını gösterir.

---

## 7. Tartışma ve sınırlılıklar

**Araştırma sorusuna cevap.** Farklı modelleme yaklaşımları farklı veri koşullarında belirgin biçimde farklı davranır ve bu farkların bir kısmı istatistiksel olarak anlamlıdır:

Hipotezler, proje öncesinde [model rehberinde](docs/Model_Rehberi_ve_Literatur_Karsilastirmasi.pdf) (§6.1) literatüre dayanarak yazılmıştı:

1. **H1, performans (DL > otomata):** SKAB'da güçlü ve anlamlı biçimde **doğrulandı** (Wilcoxon, Holm p = 3.6·10⁻⁷). BATADAL'da sıralama kalitesinde doğrulandı (AUC 0.96 vs 0.62); kalibre F1'de eşik transferi sorunu yüzünden fark kayboldu. Hipotezin gerekçesi de doğrulandı: PCA, SKAB'da anomali sinyalini taşıyan bileşeni (debi) PC1'e almadı (§6.9).
2. **H2, veri seti bağımlılığı:** **Doğrulandı.** SKAB'da F1 yüksek (≈ 0.85), BATADAL'da düşük ve seed'e göre dalgalı (0–0.64). Nedeni beklenenden farklıdır: test saldırısı gizlenmiş (concealment) bir saldırı değil, train'de hiç görülmemiş bir pompa rejimidir (PU6). Model mimarileri bu dağılım kaymasına farklı tepki verdi; 1D-CNN ters sıraladı.
3. **H3, gürültü:** **Kısmen doğrulandı.** Küçük gürültü (σ = 0.1) hiçbir modeli pratikte etkilemedi. σ ≥ 0.5'te DL modelleri belirgin şekilde bozuldu (−0.11 ile −0.15 F1). Otomatanın F1'i değişmedi, ama bunun nedeni modelin zaten ayrım yapmamasıdır; dayanıklılık kanıtı değildir.
4. **H4, unseen:** **Reddedildi.** Unseen pencerelerdeki anomali oranı veri setinin genel oranının altındadır (SKAB %21 vs %35, BATADAL %0 vs %9.6). Görülmemiş pattern, anomali değil yeni bir rejim de olabilir. Otomatanın unseen pattern'ları anomali saymaya yatkın olması bu yüzden yanlış alarm üretir.
5. **H5, parametre:** **Kısmen doğrulandı.** Durum ve geçiş sayısı w ve a ile üstel büyüdü. Geçiş **yoğunluğu** ise beklenenin tersine **azaldı** (matris seyrekleşti), unseen oranı arttı. "Orta değerler en iyisidir" beklentisi doğrulanamadı: SKAB'da F1 parametreden bağımsız, BATADAL'da kararsızdır.

**Açıklanabilirlik.** Otomatanın her kararı durum, pattern, geçiş olasılıkları ve path probability ile matematiksel olarak gerekçelendirilir. Açıklamalar, modelin SKAB'daki başarısızlığının nedenini (PC1 seviye kayması ve tek bir `cccc` durumu) doğrudan gösterdi. Bu, yorumlanabilir bir modelin düşük performansta bile değerli olduğunu gösterir: neyin yanlış gittiği görülebilir.

**Sınırlılıklar.**

* **BATADAL'da tek test dilimi** (2 saldırı olayı) vardır. Seed'ler yalnızca model başlatmayı değiştirir, veriyi değil. Sonuçların genellenebilirliği sınırlıdır. Yönerge %60/%20/%20 oranını sabit tuttuğu için kayan pencere (rolling-origin) değerlendirmesi yapılmamıştır.
* **Eşik kalibrasyonu** doğrulama setindeki birkaç saldırıya bağlıdır. Oracle F1 sütunu, eşik sorunu çözülse ulaşılabilecek performansı gösterir (LSTM 0.79), ama gerçekçi bir sonuç değildir.
* **1D-CNN ters sıralama hipotezi** doğrulanmamıştır. Sonraki adım: PU6 sütunlarını çıkararak veya girdileri train aralığına kırparak deneyi tekrarlamak.
* **Otomata yönerge gereği PC1 ile sınırlıdır.** Çok değişkenli SAX (her sensör için ayrı alfabe) veya yüksek dereceden Markov modeli performansı artırabilir. Bu genişletmeler proje kapsamı dışında bırakılmıştır.
* Rapor şablonundaki SWaT/WADI sütunları, yönergenin zorunlu kıldığı SKAB ve BATADAL ile değiştirilmiştir. Çapraz veri seti deneyi (§6.11) özellik uzayları farklı olduğu için yalnızca PC1 temsiliyle yapılabilmiştir. PCA işaretinin veri setleri arasında hizalanmaması bu deneyin bilinen bir sınırlılığıdır.

---

## 8. Önceki sürümde düzeltilen hatalar

Bu sürüm, depodaki önceki kodun (`Oguzhan` ve `main` dallarındaki sürümler) yerine geçer. Önceki sonuçlar aşağıdaki hatalardan etkilendiği için geçersizdir: tutarsız F1 değerleri, BATADAL'da otomatanın "üstün" görünmesi, unseen senaryosunda kopya metrikler. Bu yüzden önceki sonuç dosyaları silinmiş, tüm tablolar düzeltilmiş kodla yeniden üretilmiştir. Başlıca hatalar ve düzeltmeleri:

| # | Hata | Etkisi | Düzeltme |
|---|---|---|---|
| 1 | `StratifiedGroupKFold(shuffle=False, random_state=42)` | `ValueError`: bölme ya çöküyor ya da yedek yola düşüp seed'den bağımsız tek bir bölme üretiyordu | `shuffle=True, random_state=seed` |
| 2 | `ModelFactory.create` sınıf üzerinden çağrılıyordu; DL sınıfları `super().__init__` çağırmıyor, soyut `_save_impl/_load_impl` metodları yoktu; `1D-CNN` anahtarı eşleşmiyordu | `TypeError`: `Oguzhan` dalında model oluşturulamıyordu | `KerasSequenceModel` ortak taban sınıfı, isim normalizasyonu |
| 3 | `source_file` yalnızca dosya adıydı (`0.csv`) | valve1/0.csv ile valve2/0.csv aynı grup sayılıyordu | `valve1/0.csv` biçimi |
| 4 | F1/Precision/Recall `average="weighted"` | Ağırlıklı recall = accuracy; anomali sınıfının başarısı gizleniyordu | İkili metrik, `pos_label=1` |
| 5 | Otomata tahmini örtüşmeyen pencere başına üretilip `y_test[:len]` ile karşılaştırılıyordu | Tahminler yanlış satırlarla eşleşiyordu (kayma) | Satır başına nedensel skor, tam hizalama |
| 6 | PAA segment sayısı pencere boyuna eşitti | PAA birim dönüşümdü (hiçbir şey yapmıyordu) | `paa_segment_size` ile gerçek boyut indirgeme |
| 7 | PC1 SAX öncesi z-normalize edilmiyordu | SAX kesim noktaları (N(0,1)) yanlış ölçekteydi, semboller dengesizdi | Train istatistikleriyle z-normalizasyon |
| 8 | Otomata anomali içeren train verisinde, dosya sınırlarını aşan sahte geçişlerle, smoothing'siz eğitiliyordu; path probability yoktu; eşik sabit 0.1 idi | Görülmemiş geçiş olasılığı 0, kararlar keyfi | Normal parçalar, dosya içi geçiş, Laplace smoothing, path probability, doğrulamada eşik |
| 9 | Ön işlemede `[-1, 2]` kırpma, **test medyanı** ile doldurma | Veri sızıntısı + bilgi kaybı | Train medyanı, kırpma yok |
| 10 | DL modelleri yalnızca PC1 alıyordu; sequence etiketi bir adım kaymıştı ve dosya sınırını geçiyordu; sınıf ağırlığı yoktu; gürültü senaryosunda model yeniden eğitiliyordu | DL'nin çok değişkenli avantajı yok, etiket sızıntısı | Tüm özellikler, `[t-L+1..t]` → `y_t`, segment içi, `class_weight`, tek eğitim |
| 11 | "Unseen" senaryosu orijinal metriklerin kopyasıydı | Senaryo fiilen yoktu | Sözlükte olmayan pattern'lar üzerinde gerçek değerlendirme |
| 12 | Log'da `"original"` etiketli kayıtlar gürültü metriklerini içeriyordu | Tablolar tutarsızdı | Senaryo başına ayrı kayıt |
| 13 | Parametre analizi yalnızca ilk fold'da, sabit değerlerle yapılıyordu | Genellenemez sonuç | Tüm seed×fold bölmeleri, config'den okunan ızgara |

---

## 9. Kaynaklar

1. Hochreiter, S., Schmidhuber, J. (1997). Long Short-Term Memory. *Neural Computation*, 9(8), 1735–1780.
2. Cho, K. et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP*.
3. Chung, J., Gulcehre, C., Cho, K., Bengio, Y. (2014). Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling. *arXiv:1412.3555*.
4. Bai, S., Kolter, J. Z., Koltun, V. (2018). An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. *arXiv:1803.01271*.
5. Kiranyaz, S. et al. (2021). 1D Convolutional Neural Networks and Applications: A Survey. *Mechanical Systems and Signal Processing*, 151.
6. Keogh, E., Chakrabarti, K., Pazzani, M., Mehrotra, S. (2001). Dimensionality Reduction for Fast Similarity Search in Large Time Series Databases. *Knowledge and Information Systems*, 3(3).
7. Lin, J., Keogh, E., Lonardi, S., Chiu, B. (2003). A Symbolic Representation of Time Series, with Implications for Streaming Algorithms. *DMKD Workshop*.
8. Lin, J., Keogh, E., Wei, L., Lonardi, S. (2007). Experiencing SAX: A Novel Symbolic Representation of Time Series. *Data Mining and Knowledge Discovery*, 15(2).
9. Keogh, E., Lin, J., Fu, A. (2005). HOT SAX: Efficiently Finding the Most Unusual Time Series Subsequence. *ICDM*.
10. Rabin, M. O. (1963). Probabilistic Automata. *Information and Control*, 6(3).
11. Vidal, E. et al. (2005). Probabilistic Finite-State Machines – Part I/II. *IEEE TPAMI*, 27(7).
12. Levenshtein, V. I. (1966). Binary Codes Capable of Correcting Deletions, Insertions, and Reversals. *Soviet Physics Doklady*, 10(8).
13. Chen, S. F., Goodman, J. (1999). An Empirical Study of Smoothing Techniques for Language Modeling. *Computer Speech & Language*, 13(4).
14. Rudin, C. (2019). Stop Explaining Black Box Machine Learning Models for High Stakes Decisions and Use Interpretable Models Instead. *Nature Machine Intelligence*, 1.
15. Demšar, J. (2006). Statistical Comparisons of Classifiers over Multiple Data Sets. *JMLR*, 7.
16. Dietterich, T. G. (1998). Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms. *Neural Computation*, 10(7).
17. Holm, S. (1979). A Simple Sequentially Rejective Multiple Test Procedure. *Scandinavian Journal of Statistics*, 6(2).
18. Katser, I. D., Kozitsin, V. O. (2020). Skoltech Anomaly Benchmark (SKAB). *Kaggle / GitHub*.
19. Taormina, R. et al. (2018). Battle of the Attack Detection Algorithms: Disclosing Cyber Attacks on Water Distribution Networks. *Journal of Water Resources Planning and Management*, 144(8).
20. Kaufman, S., Rosset, S., Perlich, C., Stitelman, O. (2012). Leakage in Data Mining: Formulation, Detection, and Avoidance. *ACM TKDD*, 6(4).
21. Saito, T., Rehmsmeier, M. (2015). The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets. *PLOS ONE*, 10(3).
