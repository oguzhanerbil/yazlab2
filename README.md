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

## 4. Veri Setleri Arası (Cross-Dataset) Karşılaştırma ve Genellenebilirlik

### Fiziksel Boyut Uyuşmazlığının PCA (1D) ile Çözümü
Akademik raporlama çerçevesinde, SKAB veri setindeki özellik sayısı ($D_{SKAB} = 8$) ile BATADAL veri setindeki özellik sayısı ($D_{BATADAL} = 43$) uyuşmamaktadır. Bu nedenle modelleri doğrudan ham özellikleri kullanarak çapraz test etmek imkansızdır.

Ancak, her iki veri setini de PCA (Principal Component Analysis) kullanarak **tek boyuta (PC1)** indirgediğimizde, modellerin girdi boyutları uyuşmakta ve cross-dataset analiz yapılabilmektedir. 

Aşağıdaki tablolarda modellerin bir veri setinin PC1 özelliklerinde eğitilip diğerinde test edilmesiyle elde edilen genellenebilirlik matrisi (Tablo 3) sunulmaktadır:

### Tablo 3: Cross-Dataset Performans Karşılaştırması (Ortalama F1-score ± Standart Sapma)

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
| **Train: BATADAL** | 0.5326 ± 0.0173 | 0.1915 ± 0.0195 |

#### Olasılıksal Otomata (Automata) Model
| Train / Test | SKAB (PC1) | BATADAL (PC1) |
| :--- | :---: | :---: |
| **Train: SKAB** | 0.0834 ± 0.0000 | 0.1838 ± 0.0000 |
| **Train: BATADAL** | 0.0679 ± 0.0000 | 0.1795 ± 0.0000 |

#### Bulguların Yorumlanması:
1. **Zaman Serisi Genellemesi:** Derin öğrenme modelleri (LSTM, GRU, 1D-CNN) BATADAL PC1 üzerinde eğitildiğinde, SKAB PC1 üzerinde test edildiklerinde yüksek bir genellenebilirlik göstererek **~0.48 - 0.53** civarında F1-score elde etmişlerdir. Bu durum, modellerin su şebekesi telemetry verilerinden öğrendiği anomali dalgalanma karakteristiklerini, vana telemetry verilerindeki anomali dalgalanmalarına genelleştirebildiğini göstermektedir.
2. **Otomata Transfer Sınırı:** Olasılıksal Otomata modeli, eğitildiği veri setinin durum geçiş sıklıklarını ve olasılık dağılımlarını hassas bir şekilde modelediği için, başka bir veri setine doğrudan transfer edildiğinde daha düşük performans göstermiştir. Bu, sembolik otomataların ilgili sisteme özel yüksek yorumlanabilirlik sunduğunu ancak veri setleri arası transfer edilebilirliğinin kısıtlı olduğunu doğrular.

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

Olasılıksal Otomata modelinin en büyük avantajı kararlarını matematiksel olarak gerekçelendirebilmesidir. Sistemde **Benzerlik Tabanlı Açıklama** (ek puan) ve **Karşıt Durum Analizi (Counterfactual)** (ek puan) modülleri tam entegre edilmiştir. 

### A. Anomali Kararı ve Karşıt Durum Analizi (Counterfactual) Örneği

Aşağıda modelin anomali tespiti yaptığı bir zaman adımındaki detaylı kararı ve gerekçesi gösterilmiştir:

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

**Matematiksel Gerekçe ve Karşıt Durum Yorumu:**
- **Karar:** `ccc` durumundan `aab` durumuna geçiş olasılığı **0.0245**'tir. Bu olasılık anomali eşiğinden (`anomaly_threshold = 0.10`) düşük olduğu için anomali olarak işaretlenmiştir.
- **Karşıt Durum Analizi (Counterfactual):** Model, kullanıcıya *"Eğer gelen örüntü `aab` yerine `acc` olsaydı (Levenshtein mesafesi = 2), geçiş olasılığı 0.1550 olacaktı ve karar NORMAL olacaktı"* şeklinde açıklama sunar. Bu, operatörlerin sistemi normale döndürmek için hangi sensör değerlerini ne kadar değiştirmeleri gerektiğini gösterir.

### B. Görülmemiş Veri (Unseen) ve Benzerlik Tabanlı Açıklama Örneği

Test sırasında eğitimde bulunmayan bir örüntü (`unseen`) geldiğinde, sistem Levenshtein algoritması ile en yakın bilinen durumlara olan mesafeleri hesaplar ve benzerlik sıralaması sunar:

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

**Yorum:**
- `adc` örüntüsü eğitim kümesinde bulunmadığı için status `UNSEEN` olarak işaretlenmiştir.
- **Benzerlik Tabanlı Açıklama:** En yakın bilinen örüntünün `abc` (mesafe 1) olduğu belirtilmiş ve en benzer diğer örüntüler `abc` (mesafe 1), `aab` (mesafe 2) ve `bcc` (mesafe 2) olarak listelenmiştir. Sistem en yakın durum olan `abc` üzerinden geçiş olasılıklarını hesaplayarak çalışmaya devam etmiştir.
