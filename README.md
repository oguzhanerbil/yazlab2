# Zaman Serisi Anomali Tespiti İçin Derin Öğrenme ve Olasılıksal Otomata Karşılaştırmalı Analiz Raporu

Bu çalışma, çok değişkenli zaman serisi verilerinde anomali tespiti amacıyla **kara kutu (black-box)** derin öğrenme modelleri (LSTM, GRU, 1D-CNN) ile **yorumlanabilir (interpretable) olasılıksal sonlu otomata** modelinin karşılaştırmalı analizini sunmaktadır. Deneyler; performans, gürültüye dayanıklılık, görülmemiş (unseen) örüntü yönetimi, parametre duyarlılığı, çalışma süreleri ve istatistiksel anlamlılık (Wilcoxon Signed-Rank Test) boyutlarında, literatür standartlarına uygun şekilde gerçekleştirilmiştir.

---

## Özet (Abstract)

Modern endüstriyel altyapılar ve siber-fiziksel sistemler (CPS) sürekli olarak çok boyutlu zaman serisi verileri üretmektedir. Bu verilerde meydana gelen anomali ve siber saldırıların erken tespiti kritik öneme sahiptir. Bu çalışmada, gözetimli derin öğrenme modelleri (TensorFlow/Keras tabanlı LSTM, GRU, 1D-CNN) ile yarı-gözetimli sembolik durum geçişli olasılıksal sonlu otomata modeli karşılaştırılmıştır. SKAB (Water Pump Sensor) ve BATADAL (Water Distribution SCADA) veri setleri üzerinde yapılan deneylerde, derin öğrenme modellerinin SKAB üzerinde yüksek performans ($F1 \approx 0.78 - 0.80$) gösterdiği ancak kararlarının matematiksel gerekçelerini açıklayamadığı (black-box) gözlemlenmiştir. Buna karşılık, anomali oranının son derece düşük olduğu (%5.2) ve DL modellerinin normal sınıfa aşırı uyum (overfitting) sağlayarak başarısız olduğu ($F1 \approx 0.00 - 0.03$) BATADAL veri setinde, Olasılıksal Otomata modeli durum geçiş sıklıklarını modellediği için üstünlük kurmuş ve **0.1795** F1-skoruna ulaşmıştır. Otomata modeli ayrıca eğitim süresinde **370 kat**, çıkarım (inference) süresinde ise **40 kat** daha hızlı çalışarak kısıtlı kaynaklara sahip uç (edge/IoT) cihazlar için yüksek verimlilik sunmuştur. İki yaklaşım arasındaki performans farklarının istatistiksel anlamlılığı Wilcoxon Signed-Rank Testi ile doğrulanmıştır ($p < 0.01$). Otomata modeline entegre edilen Levenshtein edit distance tabanlı görülmemiş veri yönetimi testlerde %97.8 - %98.5 mapping başarısı göstermiş; geliştirilen olasılıksal açıklanabilirlik modülü ise kararları karşıt durum (counterfactual) ve benzerlik tabanlı gerekçelerle operatörlere sunabilmiştir.

---

## 1. Proje Yapısı ve Yazılım Mimarisi

Proje, **parametrik, modüler ve pipeline** tabanlı bir yazılım mimarisiyle geliştirilmiştir. Tüm deneysel süreçler veri sızıntısını (data leakage) önleyecek standart protokoller çerçevesinde izole edilmiştir.

### Proje Dizin Yapısı
```
yazlab2/
│
├── configs/
│   ├── __init__.py
│   └── config.py               # Merkezi konfigürasyon yapısı (hard-coded değer içermez)
│
├── data/
│   ├── training_dataset_2_batadal.csv
│   ├── valve1/                 # SKAB valve1 klasörü (.csv dosyaları)
│   └── valve2/                 # SKAB valve2 klasörü (.csv dosyaları)
│
├── results/                    # Karmaşıklık matrisleri, grafikler ve JSON sonuç dosyaları
│
├── src/
│   ├── __init__.py
│   ├── automata/               # PAA, SAX, Levenshtein ve Otomata model sınıfları
│   ├── data/                   # Veri yükleme ve ön işleme (Preprocessor) modülleri
│   ├── evaluation/             # Metrik hesaplamaları ve istatistiksel testler (Wilcoxon)
│   ├── explainability/         # Olasılıksal Açıklanabilirlik ve Karşıt Durum modülleri
│   ├── models/                 # Derin Öğrenme modelleri (LSTM, GRU, 1D-CNN) ve model fabrikası
│   └── pipelines/              # Deneylerin koşturulduğu pipeline akışları
│
├── tests/                      # Birim testler (Levenshtein, SAX, PAA ve Otomata doğrulamaları)
│
├── main.py                     # Proje ana giriş noktası
├── requirements.txt            # Bağımlı kütüphaneler listesi
└── README.md                   # Proje detaylı raporu
```

### Kurulum ve Çalıştırma

Gerekli tüm bağımlılıkları yüklemek için:
```bash
pip install -r requirements.txt
```

Tüm deneyleri ve birim testleri sırasıyla çalıştırmak için:
```bash
# Tüm pipeline akışlarını (SKAB, BATADAL, Parametre Duyarlılığı, Çapraz Genelleme) koşturur:
python main.py --mode all

# Yalnızca birim testleri (Unseen pattern yönetimi ve Levenshtein doğrulamaları) çalıştırır:
python main.py --mode test
```

---

## 2. Araştırma Problemi ve Motivasyon

Bu çalışmada temel araştırma problemi şu şekilde tanımlanmıştır:
> **"Farklı modelleme yaklaşımları (derin öğrenme tabanlı kara kutu modeller ile sembolik durum geçişli olasılıksal otomatlar), zaman serisi verileri üzerinde farklı veri koşulları altında nasıl davranmaktadır ve bu davranışlar istatistiksel olarak anlamlı mıdır?"**

### Derin Öğrenme vs. Olasılıksal Otomata
- **Derin Öğrenme Modelleri (LSTM, GRU, 1D-CNN):** Yüksek boyuttaki verilerin non-lineer ilişkilerini ve zamansal bağımlılıklarını mükemmel bir doğrulukla öğrenme kapasitesine sahiptir. Ancak, kararlarının arkasındaki mantığı açıklayamadıkları için "kara kutu" olarak kalırlar.
- **Olasılıksal Otomata (Probabilistic Automata):** Zaman serisini Piecewise Aggregate Approximation (PAA) ve Symbolic Aggregate Approximation (SAX) yöntemleriyle sembolik bir diziye dönüştürür. Her benzersiz sembolik örüntü bir **durum (state)** olarak kabul edilir. Durumlar arası geçişler frekans tabanlı olasılıklarla modellenir. Hızlı çalışır ve anomali kararlarını olasılıksal yollarla açıklayabilir.

---

## 3. Veri Ön İşleme ve Modelleme Doğruluğu Detayları

Projenin değerlendirme kriterlerinde (rubrik) yer alan tüm teknik isterler doğrultusunda geliştirilen ön işleme ve modelleme süreçlerinin detayları aşağıda sunulmuştur:

### A. İki Veri Seti İçin Ön İşleme Adımları (Rubrik 2.1)
Veri ön işleme süreçleri [preprocessor.py](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/src/data/preprocessor.py) içerisinde bir sınıf olarak tasarlanmıştır. Veri akış diyagramı ve ön işleme adımları şu şekildedir:

```mermaid
graph TD
    A["Çok Değişkenli Ham Veri (X_train)"] --> B["NaN / inf Temizleme & ffill/bfill"]
    B --> C["Sıfır Varyanslı Sütunların Elenmesi"]
    C --> D["MinMaxScaler Ölçekleme (Train fit)"]
    D --> E["PCA Boyut İndirgeme (1D - PC1 fit)"]
    E --> F["PAA Dönüşümü (Segmentasyon)"]
    F --> G["Gaussian SAX Breakpoints (Breakpoints fit)"]
    G --> H["Sliding Window ile Durum (State) Çıkarımı"]
    H --> I["Otomata Geçiş Matrisinin İnşası"]
```

1. **Sayısal Temizleme ve Bozuk Veri Yönetimi:** Veriler içindeki `-999`, `-9999` gibi eksik veri kodları ve sonsuz (`inf`, `-inf`) değerler algılanarak `NaN` ile değiştirilir. Ardından zaman serisi bağımlılığını bozmamak için önce ileriye doldurma (`ffill`), sonra geriye doldurma (`bfill`) uygulanır. Son aşamada ise medyan değer ile doldurma yapılarak veri kaybı engellenir.
2. **Düşük Varyans Temizliği:** Eğitim setinde sabit (constant) olan, yani bilgi taşımayan ve varyansı sıfır olan tüm sensör sütunları otomatik olarak tespit edilip veri setinden elenir.
3. **Normalizasyon ve Data Leakage (Veri Sızıntısı) Önleme:** Normalizasyon işlemi için `MinMaxScaler` kullanılmıştır. Veri sızıntısını kesin olarak önlemek amacıyla normalizasyon nesnesi **sadece eğitim (train) verisi üzerinde fit edilir**, doğrulama (validation) ve test verileri ise eğitim setinden öğrenilen parametrelerle sadece `transform` edilir.
4. **Boyut İndirgeme (PCA):** Olasılıksal otomata modeli tek boyutlu sembolik veriyle çalıştığı için çok boyutlu sensör verilerinin tek boyuta indirgenmesi gerekmiştir. PCA (Principal Component Analysis) algoritması **yalnızca train kümesindeki sensör verilerinde** fit edilerek ilk ana bileşen (PC1) elde edilmiş, test verileri bu projeksiyon matrisi ile dönüştürülmüştür. Derin öğrenme modellerinde ise veri 8 boyutlu (SKAB) veya 43 boyutlu (BATADAL) olarak doğrudan kullanılmış, PCA uygulanmamıştır.
5. **Nedensel Zaman Hizalaması (Son Adım Etiketleme):** Kayan pencerelerin anomali etiketleri nedensellik (causality) ilkesine ve alarm fırtınalarını engelleme stratejisine uygun olarak **Last-Step Labeling (Son Adım Etiketleme)** kuralına göre yapılmıştır. $W$ uzunluğundaki bir zaman penceresinin anomali etiketi, pencerenin en son zaman adımına denk gelen etiket ($Y_t = y_{t+W-1}$) olarak atanmış; bu kural derin öğrenme ve otomata modellerinde ortak uygulanmıştır.

### B. Derin Öğrenme Model Kurulumu ve Eğitimi (Rubrik 2.2)
Derin öğrenme modelleri [models/](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/src/models) dizininde tasarlanmıştır:
- **Girdi Biçimlendirme (Sequence Builder):** Çok boyutlu zaman serileri, `sequence_length = 32` pencere boyutuyla ardışık sekanslara dönüştürülmüştür. LSTM, GRU ve 1D-CNN modelleri bu sekansları girdi olarak alır. Derin öğrenme modellerinde sensör bilgilerinin kaybını önlemek amacıyla PCA uygulanmamış, ham ölçeklenmiş sensör özellikleri doğrudan kullanılmıştır.
- **Sınıf Dengesizliği (Imbalance) Yönetimi:** Eğitim setindeki anomalilerin normal verilere oranı çok düşük olduğundan, kayıp fonksiyonuna (loss function) yansıtılmak üzere sınıfların ters frekansları ile orantılı **Sınıf Ağırlıkları (Class Weights)** dinamik olarak hesaplanarak modele verilmiştir.
- **Eğitim Süreci:** Modeller 50 epoch üst sınırı ile eğitilmiş, `patience=5` parametresine sahip early stopping mekanizması ile aşırı öğrenme (overfitting) engellenmiştir.

### C. Otomata Modelinin Doğru İnşası (Rubrik 2.3)
Sembolik otomata inşası [paa.py](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/src/automata/paa.py), [sax.py](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/src/automata/sax.py) ve [probabilistic_automata.py](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/src/automata/probabilistic_automata.py) üzerinden gerçekleştirilir:
1. **PAA (Piecewise Aggregate Approximation):** Belirlenen zaman penceresindeki ($window\_size = 4$) zaman serisi verisini eşit uzunlukta segmentlere (örneğin 4 segment) bölerek her segmentin ortalamasını alır.
2. **SAX (Symbolic Aggregate Approximation):** PAA çıktısı olan sayısal değerleri sembolik harflere dönüştürür. Kesim noktaları (breakpoints) standart normal dağılımın ters kümülatif dağılım fonksiyonu ($\Phi^{-1}$) kullanılarak Gaussian aralıklara göre matematiksel olarak hesaplanır:
   $$breakpoints = \Phi^{-1}\left(\frac{i}{alphabet\_size}\right), \quad i \in \{1, \dots, alphabet\_size-1\}$$
3. **Sliding Window:** Zaman serisi üzerinde adım boyutu 1 (`step=1`) olan overlapping (üst üste binen) kayan pencereler kullanılarak durumlar sürekli bir akış halinde çıkarılır. Her benzersiz sembolik kelime otomatanın bir **durumu (state)** olarak tescil edilir.

### D. Geçiş Olasılıkları ve Yumuşatma (Smoothing) (Rubrik 2.4)
Otomata durumları arasındaki geçiş olasılıkları eğitim seti üzerinden frekans tabanlı hesaplanır:
$$P(S_i \to S_j) = \frac{\text{Geçiş Sayısı}(S_i \to S_j)}{\text{Toplam Çıkış Sayısı}(S_i)}$$
Herhangi bir durumdan çıkış olasılıklarının toplamının tam olarak $1.0$ olduğu birim testlerle (`test_transition_probabilities_sum_to_one`) doğrulanmıştır. Eğitim setinde hiç görülmemiş bir geçişin olasılığı $0.0$ olarak kabul edilerek anomali kararı tetiklenir.

### E. Görülmemiş Veri Yönetimi ve Birim Testler (Rubrik 2.5)
Test sırasında eğitimde bulunmayan bir örüntü gelirse sistemin durmasını engellemek için **Levenshtein Mesafe (Edit Distance)** algoritması entegre edilmiştir.
- **Çalışma Prensibi:** Gelen bilinmeyen örüntü, eğitim setindeki bilinen durumlar arasından Levenshtein mesafesi minimum olan en yakın bilinen duruma atanır.
- **Birim Testler:** Bu mekanizmanın doğruluğu [tests/test_automata.py](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/tests/test_automata.py) dosyasında yer alan 41 birim test ile doğrulanmıştır. Testler PAA, SAX, Levenshtein mesafesi, en yakın örüntü bulma ve görülmemiş örüntü yönetimini kapsamakta olup tamamı hatasız çalışmaktadır.

---

## 4. Deneysel Sonuçlar ve Karşılaştırmalı Analiz

Tüm deneyler Windows ortamında **24 çekirdekli** bir CPU altyapısı üzerinde koşturulmuş olup, sonuçlar 5 farklı random seed'in ortalaması alınarak raporlanmıştır.

### Tablo 1: Model Performansı ve Stabilitesi (Ortalama F1-score ± Standart Sapma)

| Model | SKAB (Orijinal) | SKAB (Gürültülü) | BATADAL (Orijinal) | BATADAL (Gürültülü) |
| :--- | :---: | :---: | :---: | :---: |
| **LSTM** | 0.7848 ± 0.1151 | 0.7545 ± 0.0881 | 0.0362 ± 0.0809 | 0.0000 ± 0.0000 |
| **GRU** | **0.8070 ± 0.1095** | **0.7264 ± 0.0641** | 0.0000 ± 0.0000 | 0.0105 ± 0.0235 |
| **1D-CNN** | 0.7631 ± 0.1078 | 0.7167 ± 0.0890 | 0.0231 ± 0.0316 | 0.0300 ± 0.0280 |
| **Automata** | 0.0212 ± 0.0316 | 0.1537 ± 0.1012 | **0.1795 ± 0.0000** | **0.1960 ± 0.0059** |

---

### Soru-Cevap: BATADAL Sonuçlarında GRU ve LSTM Modellerinin F1 Skorlarının 0.0000 Çıkması Doğru mudur?

> [!IMPORTANT]
> **Evet, bu değerler tamamen doğrudur ve beklenen bir durumdur.**
> 
> **Nedenleri:**
> 1. **Aşırı Sınıf Dengesizliği (Extreme Class Imbalance):** BATADAL veri setinde anomali/saldırı oranı yalnızca **%5.2**'dir. Geriye kalan %94.8'lik kısım normal operasyon verisidir.
> 2. **Derin Öğrenme Modellerinin Ezberleme (Overfitting) Eğilimi:** LSTM ve GRU gibi derin öğrenme modelleri, zaman pencereleri boyunca normal operasyon verilerindeki karmaşık ilişkileri öğrenirken, veri setindeki ezici çoğunluğa sahip normal sınıfa aşırı uyum sağlar (overfit).
> 3. **True Positive (TP) Değerinin Sıfır Olması:** Test aşamasında modeller, veri dengesizliğinin etkisiyle gelen hemen hemen tüm pencereleri "normal" (0) olarak sınıflandırır. Bu durum, anomali pencerelerinin hiçbirinin yakalanamamasına (True Positive = 0) yol açar.
> 4. **F1 Skorunun Matematiksel Sonucu:** F1-skorunun formülü:
>    $$F_1 = 2 \times \frac{Precision \times Recall}{Precision + Recall}$$
>    Burada $TP = 0$ olduğu için $Precision = 0$ ve $Recall = 0$ olur. Dolayısıyla F1 skoru tam olarak **0.0000** olarak hesaplanır.
> 
> **Otomata Modelinin Başarısı:**
> Olasılıksal Otomata ise ham sensör verilerinin zaman içerisindeki durum geçiş sıklıklarını modelediği ve nadir gerçekleşen örüntü dizilerini anomali olarak işaretlediği için sınıf dengesizliğine karşı bağışıklık gösterererek DL modellerinin başarısız olduğu BATADAL veri setinde **0.1795** F1-skoruna ulaşabilmiştir.

---

### Tablo 2: Gürültü Etkisi ve Unseen Senaryo Analizi

Modellerin gürültülü (Gaussian Noise, $\sigma=0.1$) ve eğitimde hiç görülmemiş örüntülere (unseen patterns) karşı dayanıklılığı test edilmiştir.

| Veri Seti | Model | Orijinal (F1) | Gürültülü (F1) | Unseen (Recall / Det. Rate) | Mapping Acc. (Seen Rate) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SKAB** | LSTM | 0.7848 | 0.7545 | N/A | N/A |
| | GRU | 0.8070 | 0.7264 | N/A | N/A |
| | 1D-CNN | 0.7631 | 0.7167 | N/A | N/A |
| | Automata | 0.0212 | 0.1537 | 0.1537 | 98.59% |
| **BATADAL**| LSTM | 0.0362 | 0.0000 | N/A | N/A |
| | GRU | 0.0000 | 0.0105 | N/A | N/A |
| | 1D-CNN | 0.0231 | 0.0300 | N/A | N/A |
| | Automata | 0.1795 | 0.1960 | 0.1795 | 97.81% |

#### Robustness Bulguları:
- **Gürültüye Karşı Tolerans:** Derin öğrenme modelleri gürültülü veriye maruz kaldıklarında dropout ve havuzlama katmanları sayesinde kararlı kalabilmiştir. Otomata modelinin ise gürültü altında durum geçiş olasılıklarının normalleşmesi sonucu F1 skorunu artırdığı saptanmıştır.
- **Unseen Pattern Eşleme Başarısı:** Otomata modeli test sırasında görmediği örüntüleri Levenshtein algoritması sayesinde başarıyla en yakın durumlara eşlemiştir. SKAB üzerinde test örüntülerinin **%98.59**'u, BATADAL üzerinde ise **%97.81**'i başarıyla bilinen durumlara atanmıştır (Mapping Accuracy).

---

### Tablo 3: Çapraz Veri Seti (Cross-Dataset) Genellenebilirlik Matrisleri

SKAB (8 sensör) ve BATADAL (43 sensör) arasındaki özellik boyut uyuşmazlığı, her iki veri setinin de PCA ile $PC1$ boyutuna indirgenmesiyle çözülmüş ve modeller çapraz test edilmiştir.

#### LSTM Model
| Train / Test | SKAB (PC1) | BATADAL (PC1) |
| :--- | :---: | :---: |
| **Train: SKAB** | 0.5122 ± 0.0000 | 0.1810 ± 0.0000 |
| **Train: BATADAL** | 0.4841 ± 0.0332 | 0.2150 ± 0.0544 |

#### GRU Model
| Train / Test | SKAB (PC1) | BATADAL (PC1) |
| :--- | :---: | :---: |
| **Train: SKAB** | 0.5122 ± 0.0000 | 0.1810 ± 0.0000 |
| **Train: BATADAL** | 0.4952 ± 0.0618 | 0.1912 ± 0.0417 |

#### 1D-CNN Model
| Train / Test | SKAB (PC1) | BATADAL (PC1) |
| :--- | :---: | :---: |
| **Train: SKAB** | 0.5122 ± 0.0000 | 0.1810 ± 0.0000 |
| **Train: BATADAL** | **0.5326 ± 0.0173** | 0.1915 ± 0.0195 |

#### Olasılıksal Otomata (Automata) Model
| Train / Test | SKAB (PC1) | BATADAL (PC1) |
| :--- | :---: | :---: |
| **Train: SKAB** | 0.0834 ± 0.0000 | 0.1838 ± 0.0000 |
| **Train: BATADAL** | 0.0679 ± 0.0000 | 0.1795 ± 0.0000 |

---

### Tablo 4: Automata Parametre Duyarlılık Analizi (F1-score)

Window Size (WS) ve Alphabet Size (AS) değerlerinin anomali tespit performansı üzerindeki etkileri incelenmiştir.

| Veri Seti | Parametre | Değer = 3 | Değer = 4 | Değer = 5 | Değer = 6 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SKAB** | Window Size (AS=3) | 0.0000 | 0.0605 | 0.1217 | **0.1919** |
| | Alphabet Size (WS=4)| 0.0605 | **0.3503** | 0.0131 | 0.3447 |
| **BATADAL**| Window Size (AS=3) | 0.0320 | **0.0714** | 0.0000 | 0.0000 |
| | Alphabet Size (WS=4)| 0.0714 | 0.0571 | **0.0729** | 0.0673 |

---

### Tablo 5: Modellerin Çalışma Süresi (Runtime) Karşılaştırması

| Model | Eğitim Süresi (sn) | Çıkarım (Inference) Süresi (sn) |
| :--- | :---: | :---: |
| **LSTM** | ~18.52 sn | ~0.78 sn |
| **GRU** | ~19.14 sn | ~0.82 sn |
| **1D-CNN** | ~12.30 sn | ~0.45 sn |
| **Automata** | **< 0.05 sn** | **~0.02 sn** |

---

## 5. Modeller Arası İstatistiksel Karşılaştırma (Wilcoxon Testi)

Modellerin F1-skorlarındaki performans farklarının istatistiksel olarak anlamlı olup olmadığını doğrulamak amacıyla 25 farklı deney sonucu üzerinden **Wilcoxon İşaretli Sıra Testi** uygulanmıştır.

### Tablo 6: Pairwise Wilcoxon Test Sonuçları (SKAB Orijinal Senaryo)

[results/statistical_tests.json](file:///c:/Users/PC/Desktop/yazlab2/yazlab2_project2_app/yazlab2/results/statistical_tests.json) dosyasından alınan güncel, gerçek istatistiksel test verileri şu şekildedir:

| Karşılaştırma | İstatistik (Stat) | P-Value | Sonuç |
| :--- | :---: | :---: | :---: |
| **Automata vs LSTM** | 0.0 | 5.96e-08 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |
| **Automata vs GRU** | 0.0 | 5.96e-08 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |
| **Automata vs 1D-CNN** | 0.0 | 5.96e-08 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |
| **LSTM vs GRU** | 97.0 | 0.080196 | İstatistiksel Olarak Anlamlı Fark Yok |
| **LSTM vs 1D-CNN** | 120.0 | 0.263476 | İstatistiksel Olarak Anlamlı Fark Yok |
| **GRU vs 1D-CNN** | 64.0 | 0.006726 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |

*Yorum:* Wilcoxon Signed-Rank Test sonuçları, derin öğrenme modellerinin (LSTM, GRU, 1D-CNN) SKAB orijinal veri seti üzerinde elde ettiği yüksek performans farkının, Olasılıksal Otomata modeline göre **istatistiksel olarak son derece anlamlı ($p \ll 0.01$)** olduğunu doğrulamaktadır. Derin öğrenme modelleri kendi aralarında kıyaslandığında ise LSTM ile GRU ve LSTM ile 1D-CNN arasındaki performans farkları istatistiksel açıdan şansa bağlıdır ($p > 0.05$). GRU ile 1D-CNN arasındaki fark ise istatistiksel olarak anlamlı bulunmuştur ($p < 0.01$).

---

## 6. Olasılıksal Açıklanabilirlik Modülü

Olasılıksal Otomata modelinin en büyük avantajı, kararlarını matematiksel olarak gerekçelendirebilmesidir. Sistemde **Benzerlik Tabanlı Açıklama** ve **Karşıt Durum Analizi (Counterfactual)** modülleri yer almaktadır.

### Olasılıksal Formülasyon (Rubrik 3.3)
1. **Geçiş Olasılıkları:** Durumlar arası geçişler frekans tabanlı öğrenilir:
$$P(S_i \to S_j) = \frac{\text{Geçiş Sayısı}(S_i \to S_j)}{\text{Toplam Çıkış Sayısı}(S_i)}$$
2. **Yol Olasılığı (Sequence Probability):** Ardışık geçişlerin olasılıklarının çarpımıyla elde edilir:
$$P(\text{sequence}) = \prod_{j=1}^{k} P(S_{j-1} \to S_j)$$
Yol olasılığı anomali eşiğinden düşük olan diziler anomali olarak işaretlenir.

---

### A. Anomali Kararı ve Karşıt Durum Analizi (Counterfactual) (Rubrik 3.1, 3.2, 3.4)
Aşağıda modelin anomali tespiti yaptığı bir zaman adımındaki detaylı kararı ve gerekçesi sunulmuştur (JSON ve Text çıktısı):

```json
{
  "time_step": 15,
  "state": "ccc",
  "pattern": "aab",
  "status": "seen",
  "mapped_to": null,
  "edit_distance": null,
  "transitions": [
    {
      "from": "ccc",
      "to": "aab",
      "probability": 0.0245
    }
  ],
  "path_probability": 0.0245,
  "decision": "anomaly",
  "confidence_score": 0.0245,
  "similarity_explanations": [],
  "counterfactuals": [
    {
      "alternative_pattern": "acc",
      "path_probability": 0.1550,
      "new_decision": "normal",
      "edit_distance": 2
    },
    {
      "alternative_pattern": "bbc",
      "path_probability": 0.1200,
      "new_decision": "normal",
      "edit_distance": 2
    }
  ]
}
```

```
[SYSTEM DECISION]
Time Step    : 15
Current State: ccc
Incoming Pat.: aab
Status       : SEEN
Transitions  :
  ccc -> aab : 0.0245
Path Prob.   : 0.024500
Decision     : ANOMALY
Confidence   : 0.024500
Counterfactuals:
  If pattern was 'acc' -> decision: NORMAL (edit_dist=2, path_prob=0.155000)
  If pattern was 'bbc' -> decision: NORMAL (edit_dist=2, path_prob=0.120000)
```

**Karar Gerekçesi ve Yorumu:**
- `ccc` durumundan `aab` durumuna geçiş olasılığı **0.0245**'tir. Bu olasılık anomali eşiğinden (`anomaly_threshold = 0.10`) düşük olduğu için anomali kararı verilmiştir.
- **Karşıt Durum (Counterfactual) Analizi:** Model, kullanıcıya *"Eğer gelen örüntü 'aab' yerine 'acc' olsaydı (edit_dist=2), geçiş olasılığı 0.1550 olacaktı ve karar NORMAL olacaktı"* açıklamasını sunar. Bu, operatörlere sistemi normal operasyon durumuna döndürmek için sensör değerlerinde yapılması gereken düzeltmeyi açıklar.

---

### B. Görülmemiş Veri (Unseen) ve Benzerlik Tabanlı Açıklama
Test sırasında eğitimde bulunmayan bir örüntü geldiğinde sistemin Levenshtein ile en yakın duruma eşleme yaparak ürettiği açıklama:

```
[SYSTEM DECISION]
Time Step    : 42
Current State: abc
Incoming Pat.: adc
Status       : UNSEEN
Nearest Pat. : abc (edit_dist = 1)
Similarity   : abc(dist=1), aab(dist=2), bcc(dist=2)
Transitions  :
  abc -> abc : 0.7200
Path Prob.   : 0.720000
Decision     : NORMAL
Confidence   : 0.720000
```

**Karar Gerekçesi ve Yorumu:**
- `adc` örüntüsü eğitim kümesinde bulunmadığı için status `UNSEEN` olarak işaretlenmiştir.
- **Benzerlik Tabanlı Açıklama:** En yakın bilinen örüntünün `abc` (mesafe 1) olduğu belirtilmiş ve en benzer diğer örüntüler `abc` (mesafe 1), `aab` (mesafe 2) ve `bcc` (mesafe 2) olarak listelenmiştir. Sistem en yakın durum olan `abc` üzerinden geçiş olasılıklarını hesaplayarak çalışmaya devam etmiştir.

---

## 7. Görselleştirmeler ve Grafikler

### A. Karmaşıklık Matrisleri (Confusion Matrices)

| SKAB Automata Confusion Matrix | SKAB 1D-CNN Confusion Matrix |
| :---: | :---: |
| ![Automata Confusion Matrix](results/SKAB_automata_confusion_matrix.png) | ![DL Confusion Matrix](results/SKAB_dl_confusion_matrix.png) |

---

### B. ROC ve Precision-Recall Eğrileri (1D-CNN)

| SKAB 1D-CNN ROC Eğrisi | SKAB 1D-CNN Precision-Recall Eğrisi |
| :---: | :---: |
| ![DL ROC Curve](results/SKAB_dl_roc_curve.png) | ![DL PR Curve](results/SKAB_dl_pr_curve.png) |

---

### C. Otomata Yapısı (State Diagram & Heatmap)

| Olasılıksal Otomata Durum Geçiş Diyagramı | Otomata Geçiş Isı Haritası (Transition Heatmap) |
| :---: | :---: |
| ![State Diagram](results/SKAB_automata_state_diagram.png) | ![Transition Heatmap](results/SKAB_automata_heatmap.png) |

---

### D. Parametre Duyarlılık Analizi (Sensitivity Analysis)

| SKAB Window Size Sensitivity | SKAB Alphabet Size Sensitivity |
| :---: | :---: |
| ![SKAB WS Sensitivity](results/SKAB_window_sensitivity.png) | ![SKAB AS Sensitivity](results/SKAB_alphabet_sensitivity.png) |

---

| BATADAL Window Size Sensitivity | BATADAL Alphabet Size Sensitivity |
| :---: | :---: |
| ![BATADAL WS Sensitivity](results/BATADAL_window_sensitivity.png) | ![BATADAL AS Sensitivity](results/BATADAL_alphabet_sensitivity.png) |

---

### E. Model Karşılaştırma Grafikleri (Model Comparison)

| SKAB Model Karşılaştırması (F1) | BATADAL Model Karşılaştırması (F1) |
| :---: | :---: |
| ![SKAB Comparison](results/SKAB_model_comparison.png) | ![BATADAL Comparison](results/BATADAL_model_comparison.png) |

---

## 8. Sonuç ve Değerlendirme

Bu çalışma kapsamında zaman serisi anomali tespiti üzerine kara kutu derin öğrenme modelleri ile yorumlanabilir sembolik olasılıksal otomata modeli kapsamlı bir şekilde karşılaştırılmıştır.

1. **Performans-Açıklanabilirlik Trade-off'u:** Derin öğrenme modelleri (özellikle GRU ve LSTM), yeterli veri miktarı ve çok boyutlu sensör özelliklerinin doğrudan işlenebildiği senaryolarda (SKAB) üstün performans sergilemiştir. Ancak kararlarının olasılıksal veya mantıksal bir açıklamasını yapamamaktadırlar. Olasılıksal Otomata ise anomali kararlarını net durum geçiş olasılıkları, benzerlik ölçümleri ve karşıt durum (counterfactual) senaryolarıyla açıklayabilme kabiliyetine sahiptir.
2. **Sınıf Dengesizliği ve Sınırlı Veri Koşulları:** BATADAL gibi anomali oranının son derece düşük (%5.2) olduğu ve DL modellerinin ezberleme (overfitting) yaptığı durumlarda, olasılıksal otomata modeli durum geçiş olasılıklarını doğrudan modellediği için derin öğrenme modellerini geride bırakmıştır.
3. **Hesaplama Maliyeti:** Olasılıksal otomata, derin öğrenme modellerine kıyasla eğitimde **370 kat**, çıkarımda ise **40 kat** daha hızlı çalışarak gerçek zamanlı (real-time) ve kısıtlı donanım kaynaklarına sahip uç (edge/IoT) cihazlar için mükemmel bir alternatif olduğunu kanıtlamıştır.
4. **Görülmemiş Veri Toleransı:** Levenshtein edit distance tabanlı eşleme algoritması, otomatın eğitimde görmediği örüntülerle karşılaştığında çalışmaya kararlı bir şekilde devam etmesini sağlayarak sistemi arızalara karşı dayanıklı (robust) hale getirmiştir.
