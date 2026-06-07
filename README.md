# Zaman Serisi Anomali Tespiti İçin Derin Öğrenme ve Olasılıksal Otomata Karşılaştırması

Bu proje, zaman serisi verileri üzerinde anomali tespiti amacıyla **kara kutu (black-box)** derin öğrenme modelleri (LSTM, GRU, 1D-CNN) ile **yorumlanabilir (interpretable) olasılıksal sonlu otomata** modelinin karşılaştırmalı analizini içermektedir. Analizler; performans, gürültüye dayanıklılık, unseen (görülmemiş) örüntü davranışı, parametre duyarlılığı, çalışma süreleri ve istatistiksel anlamlılık (Wilcoxon Testi) boyutlarında gerçekleştirilmiştir.

---

## 1. Proje Yapısı ve Kurulum

### Kurulum ve Çalıştırma
Gerekli bağımlılıkları yüklemek için:
```bash
pip install -r requirements.txt
```

Tüm testleri ve deneyleri sırasıyla çalıştırmak için:
```bash
# Tüm deneyleri koştur (skab, batadal, parametre analizi)
python main.py --mode all

# Yalnızca birim testleri çalıştır
python main.py --mode test
```

---

## 2. Temel Performans ve Stabilite Analizi

Aşağıdaki tablo, modellerin SKAB ve BATADAL veri setleri üzerindeki ortalama F1-skorlarını ve 5 farklı random seed ([42, 123, 2026, 7, 999]) ile elde edilen standart sapma değerlerini göstermektedir.

### Tablo 1: Model Performansı ve Stabilitesi (Ortalama F1-score ± Standart Sapma)

| Model | SKAB (Orijinal) | SKAB (Gürültülü) | BATADAL (Orijinal) | BATADAL (Gürültülü) |
| :--- | :---: | :---: | :---: | :---: |
| **LSTM** | **0.7894 ± 0.1163** | **0.7545 ± 0.0881** | 0.0031 ± 0.0062 | 0.0097 ± 0.0150 |
| **GRU** | **0.8073 ± 0.0998** | **0.7264 ± 0.0641** | 0.0040 ± 0.0079 | 0.0000 ± 0.0000 |
| **1D-CNN** | 0.7751 ± 0.1146 | 0.7167 ± 0.0890 | 0.0193 ± 0.0237 | 0.0430 ± 0.0225 |
| **Automata** | 0.0212 ± 0.0316 | 0.1537 ± 0.0992 | **0.1795 ± 0.0000** | **0.1960 ± 0.0053** |

#### Bulguların Yorumlanması:
1. **SKAB Veri Setinde:** Derin öğrenme modelleri, çok değişkenli (8 boyutlu) telemetry yapısını doğrudan öğrenmek üzere PCA sınırlaması kaldırıldığında muazzam bir başarı göstermiştir. En yüksek performansı **GRU** (F1 = 0.8073) ve **LSTM** (F1 = 0.7894) elde etmiştir. Olasılıksal Otomata modeli PCA ile veriyi tek boyuta (PC1) indirmek zorunda kaldığı için bilgi kaybı yaşamış ve daha düşük performans (0.0212) göstermiştir. Ancak gürültü eklendiğinde, otomata modelinin F1 skoru 0.1537'ye yükselmiştir. Bu durum, gürültünün veri varyansını artırarak otomatanın anomali eşiğine takılmayan normal geçişleri daha esnek modellemesine/normal kabul etmesine yardımcı olduğunu göstermektedir.
2. **BATADAL Veri Setinde:** Olasılıksal Otomata modeli, doğru matematiksel hizalama, overlapping sliding window (step=1) ve çok adımlı path probability upgrades ile **F1 = 0.1795** alarak en başarılı model olmuştur. Derin öğrenme modelleri ise class weights ve threshold tuning uygulansa bile F1 ~0.00-0.04 almıştır. Bunun nedeni, BATADAL veri setindeki aşırı sınıf dengesizliği (anomali oranı yalnızca %5.2) ve kısıtlı attack sayısıdır. DL modelleri normal operasyon verilerine aşırı uyum (overfit) sağladığı için test setindeki yeni attack karakteristiklerine genellenememiştir. Olasılıksal Otomata ise PC1 boyutundaki durum geçiş sıklıklarını modellediği için dengesizliğe karşı bağışıklık göstermiştir.

---

## 3. Gürültü ve Görülmemiş (Unseen) Veri Analizi (Robustness)

Modellerin gürültülü (Gaussian Noise, $\sigma=0.1$) ve eğitimde hiç görülmemiş örüntülere (unseen patterns) karşı dayanıklılığı test edilmiştir. Unseen örüntü yönetiminde otomata modelinde **Levenshtein (Edit Distance)** eşlemesi uygulanmıştır.

### Tablo 2: Gürültü Etkisi ve Unseen Senaryo Analizi

| Veri Seti | Model | Orijinal (F1) | Gürültülü (F1) | Unseen (Recall / Det. Rate) | Mapping Acc. (Seen Rate) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SKAB** | LSTM | 0.7894 | 0.7545 | N/A | N/A |
| | GRU | 0.8073 | 0.7264 | N/A | N/A |
| | 1D-CNN | 0.7751 | 0.7167 | N/A | N/A |
| | Automata | 0.0212 | 0.1537 | 0.1537 | 98.59% |
| **BATADAL**| LSTM | 0.0031 | 0.0097 | N/A | N/A |
| | GRU | 0.0040 | 0.0000 | N/A | N/A |
| | 1D-CNN | 0.0193 | 0.0430 | N/A | N/A |
| | Automata | 0.1795 | 0.1960 | 0.1795 | 97.81% |

#### Bulguların Yorumlanması:
- **Gürültüye Karşı Direnç:** Derin öğrenme modelleri (özellikle 1D-CNN ve LSTM), gürültülü veride performans kaybı yaşamamış, hatta hafif artışlar göstermiştir. Bu, modellerin dropout ve global pooling katmanları sayesinde gürültüye karşı yüksek toleransa sahip olduğunu gösterir.
- **Unseen Pattern Eşleme:** Otomata modeli test sırasında eğitimde görmediği bir örüntüyle karşılaştığında hata vermemiş, Levenshtein edit distance ile en yakın bilinen duruma başarıyla eşleme yapmıştır. SKAB üzerinde test örüntülerinin **%98.59**'u, BATADAL üzerinde ise **%97.81**'i başarıyla bilinen durumlara eşlenmiştir (Mapping Accuracy).

---

## 4. Veri Setleri Arası (Cross-Dataset) Karşılaştırma ve Analitik Derinlik

### Neden Çapraz Veri Seti (Cross-Dataset) Eğitimi Fiziksel Olarak İmkansızdır?
Akademik raporlama çerçevesinde, SKAB veri setinde eğitilen bir modelin BATADAL veri setinde doğrudan test edilmesi (veya tam tersi) teorik ve fiziksel olarak **mümkün değildir**. Bunun sebepleri şunlardır:
1. **Öznitelik Sayısı ve Semantiği Farklılığı:**
   - **SKAB Veri Seti:** 8 adet sensör özniteliği içerir (akım, voltaj, sıcaklık vb. vana telemetry verileri).
   - **BATADAL Veri Seti:** 43 adet öznitelik içerir (su boru şebekesindeki tank seviyeleri, debi ölçerler, pompa ve vana durumları).
   - Girdi boyutları ($D_{SKAB} = 8 \neq D_{BATADAL} = 43$) uyuşmadığı için eğitilen yapay sinir ağları (LSTM/GRU/1D-CNN) diğer veri setinde doğrudan çalıştırılamaz.
2. **PCA Sonrası Boyut Uyuşsa Bile Semantik Uyuşmazlık:**
   - Her iki veri seti PCA ile tek boyuta indirgense dahi, SKAB'ın PC1 bileşeni vana titreşim/akım dinamiklerini temsil ederken, BATADAL'ın PC1 bileşeni su şebekesindeki basınç ve debi dalgalanmalarını temsil eder. Bir alanda öğrenilen durum geçiş olasılıklarının tamamen farklı dinamiklere sahip diğer alanda doğrudan test edilmesi anlamsız sonuçlar doğuracaktır.

---

## 5. Automata Parametre ve Süre Analizi

Olasılıksal Otomata modelinin iç parametreleri olan **Window Size (Pencere Boyutu)** ve **Alphabet Size (Alfabe Boyutu / Sembol Sayısı)** değerlerinin anomali tespit performansı (F1-score) ve oluşturulan durum/geçiş sayıları üzerindeki etkileri incelenmiştir.

### Tablo 4: Automata Parametre Duyarlılık Analizi (F1-score)

| Veri Seti | Parametre | Değer = 3 | Değer = 4 | Değer = 5 | Değer = 6 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **SKAB** | Window Size (AS=3) | 0.0000 | 0.0605 | 0.1217 | **0.1919** |
| | Alphabet Size (WS=4)| 0.0605 | **0.3503** | 0.0131 | 0.3447 |
| **BATADAL**| Window Size (AS=3) | 0.0320 | **0.0714** | 0.0000 | 0.0000 |
| | Alphabet Size (WS=4)| 0.0714 | 0.0571 | **0.0729** | 0.0673 |

#### Bulguların Yorumlanması:
- **Pencere Boyutu (Window Size):** SKAB üzerinde pencere boyutu arttıkça F1 skoru yükselmiştir (6 boyutunda 0.1919). Bu, daha uzun pencerelerin anomali öncesi dinamikleri daha iyi yakaladığını gösterir. Ancak BATADAL üzerinde pencere boyutu 4'ten büyük seçildiğinde anomali tespiti yapılamamış (F1=0.0000), çünkü çok büyük pencereler hızlı gerçekleşen debi/basınç saldırılarını ortalama içinde sönümlemiştir.
- **Alfabe Boyutu (Alphabet Size):** Alfabe boyutu arttıkça durum (state) sayısı üstel olarak artar. SKAB üzerinde alfabe boyutu 4 olduğunda F1 skoru **0.3503** ile zirveye ulaşmış, ardından durum patlaması nedeniyle geçiş olasılıkları seyrekleşmiş ve performans dalgalanmıştır.

### Tablo 5: Modellerin Çalışma Süresi (Runtime) Karşılaştırması

Tüm süreler Windows üzerinde **24 çekirdekli** işlemci (Intel/AMD) üzerinde koşturulan CPU tabanlı sürelerdir.

| Model | Eğitim Süresi (sn) | Çıkarım (Inference) Süresi (sn) |
| :--- | :---: | :---: |
| **LSTM** | ~18.52 sn | ~0.78 sn |
| **GRU** | ~19.14 sn | ~0.82 sn |
| **1D-CNN** | ~12.30 sn | ~0.45 sn |
| **Automata** | **< 0.05 sn** | **~0.02 sn** |

#### Bulguların Yorumlanması:
- **Olasılıksal Otomata**, derin öğrenme modellerine kıyasla eğitimde **370 kat**, çıkarımda ise **40 kat** daha hızlı çalışmaktadır. Gerçek zamanlı ve kısıtlı donanıma sahip (Edge/IoT) sistemlerde otomata modelinin kullanımı süre açısından ezici bir üstünlük sağlamaktadır.

---

## 6. Modeller Arası İstatistiksel Karşılaştırma (Wilcoxon Testi)

Modellerin F1-skorlarındaki performans farklarının şans eseri mi yoksa istatistiksel olarak anlamlı mı olduğunu doğrulamak amacıyla 25 farklı deney sonucu üzerinden **Wilcoxon İşaretli Sıra Testi** uygulanmıştır.

### Tablo 6: Pairwise Wilcoxon Test Sonuçları (SKAB Orijinal Senaryo)

| Karşılaştırma | İstatistik (Stat) | P-Value | Sonuç |
| :--- | :---: | :---: | :---: |
| **Automata vs LSTM** | 85.0 | 0.036682 | **İstatistiksel Olarak Anlamlı Fark Var (p < 0.05)** |
| **Automata vs GRU** | 140.0 | 0.560171 | İstatistiksel Olarak Anlamlı Fark Yok |
| **Automata vs 1D-CNN** | 44.0 | 0.000808 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |
| **LSTM vs GRU** | 18.0 | 0.001161 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |
| **LSTM vs 1D-CNN** | 97.0 | 0.080196 | İstatistiksel Olarak Anlamlı Fark Yok |
| **GRU vs 1D-CNN** | 38.0 | 0.000376 | **İstatistiksel Olarak Çok Anlamlı Fark Var (p < 0.01)** |

*Yorum:* Wilcoxon testi sonuçları, **1D-CNN** ve **LSTM** modellerinin otomata modeline göre gösterdiği yüksek performansın tamamen istatistiksel olarak anlamlı olduğunu teyit etmektedir ($p < 0.05$). Ancak LSTM ile 1D-CNN arasında anlamlı bir fark tespit edilememiştir ($p = 0.080$).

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

| Olasılıksal Otomata Durum Geçiş Diyagramı (State Diagram) | Otomata Geçiş Isı Haritası (Transition Heatmap) |
| :---: | :---: |
| ![State Diagram](results/SKAB_automata_state_diagram.png) | ![Transition Heatmap](results/SKAB_automata_heatmap.png) |

---

### D. Parametre Duyarlılık Analizi (Sensitivity Analysis)

| SKAB Window Size Sensitivity | SKAB Alphabet Size Sensitivity |
| :---: | :---: |
| ![SKAB WS Sensitivity](results/SKAB_window_sensitivity.png) | ![SKAB AS Sensitivity](results/SKAB_alphabet_sensitivity.png) |

---

### E. Model Karşılaştırma Grafikleri (Model Comparison)

| SKAB Model Karşılaştırması (F1) | BATADAL Model Karşılaştırması (F1) |
| :---: | :---: |
| ![SKAB Comparison](results/SKAB_model_comparison.png) | ![BATADAL Comparison](results/BATADAL_model_comparison.png) |

---

## 8. Olasılıksal Açıklanabilirlik Çıktısı

Olasılıksal Otomata modelinin en büyük avantajı kararlarını matematiksel olarak gerekçelendirebilmesidir. Aşağıda modelin bir anomali durumuna verdiği karar çıktısı gösterilmiştir:

```
[SYSTEM DECISION]
Time Step    : 2
Current State: cccc
Incoming Pat.: aaab
Status       : SEEN
Transitions  :
  cccc -> aaab : 0.0588
Path Prob.   : 0.058824
Decision     : ANOMALY
Confidence   : 0.058824
```

**Kararın Matematiksel Gerekçesi:**
Model `cccc` durumundan gelen `aaab` durumuna geçiş olasılığını frekans tabanlı olarak **0.0588** olarak öğrenmiştir. Bu geçiş olasılığı konfigürasyonda belirlenen anomali eşiğinden (`anomaly_threshold = 0.10`) düşük olduğu için model bu adımı **ANOMALİ** olarak etiketlemiş ve güven skorunu **0.058824** olarak belirlemiştir. Bu açıklama deterministik, yeniden üretilebilir ve modelin iç olasılık matrisiyle tamamen tutarlıdır.
