# Otomatik üretilmiş sonuç tabloları

## SKAB

### SKAB: temel performans (orijinal test, ortalama ± std)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* |
|---|---|---|---|---|---|---|---|
| Automata | 0.3976 ± 0.0548 | 0.3598 ± 0.0221 | 0.9268 ± 0.1097 | 0.5161 ± 0.0316 | 0.4512 ± 0.0586 | 0.3406 ± 0.0318 | 0.5333 ± 0.0245 |
| LSTM | 0.9046 ± 0.0402 | 0.9266 ± 0.0788 | 0.8024 ± 0.1101 | 0.8521 ± 0.0670 | 0.9103 ± 0.0633 | 0.9113 ± 0.0545 | 0.8766 ± 0.0599 |
| GRU | 0.8937 ± 0.0533 | 0.9090 ± 0.1044 | 0.7980 ± 0.1455 | 0.8354 ± 0.0922 | 0.9249 ± 0.0504 | 0.9218 ± 0.0464 | 0.8828 ± 0.0591 |
| 1D-CNN | 0.8909 ± 0.0632 | 0.8982 ± 0.1336 | 0.8162 ± 0.1120 | 0.8417 ± 0.0797 | 0.9267 ± 0.0458 | 0.9240 ± 0.0417 | 0.8912 ± 0.0541 |

*Hepsine 'anomali' diyen taban çizginin F1'i: 0.5166. Oracle F1: eşik test kümesinde seçilseydi ulaşılabilecek üst sınır (yalnızca sıralama kalitesi ile eşik kalibrasyonunu ayırmak için; model seçiminde kullanılmaz).*

### SKAB: gürültü ve unseen analizi

| Model | Orijinal F1 | Gürültülü F1 (σ=0.10) | ΔF1 | Unseen F1 | Det. Rate | Map. Acc. | Unseen satır |
|---|---|---|---|---|---|---|---|
| Automata | 0.5161 ± 0.0316 | 0.5172 ± 0.0292 | -0.0011 ± 0.0044 | 0.5575 ± 0.2082 | 1.0000 ± 0.0000 | 0.2122 ± 0.2826 | 49.1 ± 115.9 |
| LSTM | 0.8521 ± 0.0670 | 0.8520 ± 0.0657 | 0.0001 ± 0.0045 | 0.9038 ± 0.0867 | 0.8435 ± 0.1443 | 0.9772 ± 0.0355 | 49.1 ± 115.9 |
| GRU | 0.8354 ± 0.0922 | 0.8327 ± 0.0928 | 0.0027 ± 0.0054 | 0.8246 ± 0.2107 | 0.7547 ± 0.2718 | 0.9657 ± 0.0623 | 49.1 ± 115.9 |
| 1D-CNN | 0.8417 ± 0.0797 | 0.8404 ± 0.0808 | 0.0013 ± 0.0049 | 0.8795 ± 0.1035 | 0.8127 ± 0.1761 | 0.9724 ± 0.0422 | 49.1 ± 115.9 |

*Otomata: test pattern'larının unseen oranı 0.0109 ± 0.0256, unseen satırlardaki gerçek anomali oranı 0.2122 ± 0.2826, ortalama Levenshtein mesafesi 1.00 ± 0.00.*

### SKAB: çalışma süreleri ve model yapısı

| Model | Eğitim süresi (s) | Çıkarım süresi (s) | Seçilen eşik | Epoch / Durum sayısı |
|---|---|---|---|---|
| Automata | 0.00 ± 0.00 | 0.002 ± 0.003 | 0.8789 ± 0.0604 | 34.7 ± 4.4 |
| LSTM | 13.79 ± 2.15 | 0.155 ± 0.017 | 0.5804 ± 0.2531 | 6.8 ± 0.9 |
| GRU | 14.69 ± 1.85 | 0.115 ± 0.017 | 0.5254 ± 0.2593 | 6.8 ± 1.0 |
| 1D-CNN | 7.02 ± 1.29 | 0.050 ± 0.005 | 0.5710 ± 0.2527 | 6.4 ± 0.9 |

### SKAB: fold bazlı sonuçlar (F1, orijinal; her hücre bir seed × fold)

| Seed | Fold | Test dosyaları | Automata | LSTM | GRU | 1D-CNN |
|---|---|---|---|---|---|---|
| 7 | 1 | valve1/15.csv, valve1/2.csv, valve1/8.csv, valve2/2.csv | 0.495 | 0.831 | 0.799 | 0.798 |
| 7 | 2 | valve1/10.csv, valve1/13.csv, valve1/3.csv, valve2/1.csv | 0.537 | 0.934 | 0.936 | 0.942 |
| 7 | 3 | valve1/12.csv, valve1/4.csv, valve1/6.csv, valve2/0.csv | 0.489 | 0.894 | 0.598 | 0.751 |
| 7 | 4 | valve1/1.csv, valve1/11.csv, valve1/5.csv, valve2/3.csv | 0.577 | 0.858 | 0.847 | 0.788 |
| 7 | 5 | valve1/0.csv, valve1/14.csv, valve1/7.csv, valve1/9.csv | 0.525 | 0.771 | 0.768 | 0.790 |
| 42 | 1 | valve1/10.csv, valve1/12.csv, valve1/2.csv, valve2/2.csv | 0.511 | 0.832 | 0.859 | 0.760 |
| 42 | 2 | valve1/13.csv, valve1/3.csv, valve1/9.csv, valve2/1.csv | 0.500 | 0.917 | 0.945 | 0.934 |
| 42 | 3 | valve1/15.csv, valve1/4.csv, valve1/6.csv, valve2/0.csv | 0.514 | 0.904 | 0.931 | 0.920 |
| 42 | 4 | valve1/11.csv, valve1/14.csv, valve1/5.csv, valve1/7.csv | 0.524 | 0.897 | 0.897 | 0.893 |
| 42 | 5 | valve1/0.csv, valve1/1.csv, valve1/8.csv, valve2/3.csv | 0.543 | 0.778 | 0.775 | 0.776 |
| 123 | 1 | valve1/12.csv, valve1/2.csv, valve1/6.csv, valve2/2.csv | 0.511 | 0.872 | 0.782 | 0.886 |
| 123 | 2 | valve1/13.csv, valve1/3.csv, valve1/8.csv, valve2/1.csv | 0.507 | 0.924 | 0.946 | 0.938 |
| 123 | 3 | valve1/15.csv, valve1/4.csv, valve1/9.csv, valve2/0.csv | 0.462 | 0.903 | 0.856 | 0.877 |
| 123 | 4 | valve1/11.csv, valve1/14.csv, valve1/5.csv, valve1/7.csv | 0.541 | 0.889 | 0.900 | 0.899 |
| 123 | 5 | valve1/0.csv, valve1/1.csv, valve1/10.csv, valve2/3.csv | 0.569 | 0.763 | 0.742 | 0.782 |
| 999 | 1 | valve1/12.csv, valve1/2.csv, valve1/6.csv, valve2/2.csv | 0.494 | 0.779 | 0.767 | 0.759 |
| 999 | 2 | valve1/10.csv, valve1/13.csv, valve1/4.csv, valve2/0.csv | 0.522 | 0.920 | 0.950 | 0.942 |
| 999 | 3 | valve1/15.csv, valve1/3.csv, valve1/9.csv, valve2/1.csv | 0.512 | 0.893 | 0.906 | 0.910 |
| 999 | 4 | valve1/1.csv, valve1/11.csv, valve1/5.csv, valve2/3.csv | 0.577 | 0.839 | 0.826 | 0.862 |
| 999 | 5 | valve1/0.csv, valve1/14.csv, valve1/7.csv, valve1/8.csv | 0.483 | 0.773 | 0.795 | 0.788 |
| 2026 | 1 | valve1/13.csv, valve1/2.csv, valve1/3.csv, valve1/8.csv | 0.439 | 0.900 | 0.881 | 0.873 |
| 2026 | 2 | valve1/10.csv, valve1/12.csv, valve1/4.csv, valve2/0.csv | 0.497 | 0.710 | 0.644 | 0.676 |
| 2026 | 3 | valve1/15.csv, valve1/9.csv, valve2/1.csv, valve2/2.csv | 0.509 | 0.913 | 0.902 | 0.911 |
| 2026 | 4 | valve1/11.csv, valve1/14.csv, valve1/5.csv, valve1/7.csv | 0.529 | 0.893 | 0.901 | 0.902 |
| 2026 | 5 | valve1/0.csv, valve1/1.csv, valve1/6.csv, valve2/3.csv | 0.533 | 0.717 | 0.733 | 0.687 |

### SKAB: istatistiksel testler

Wilcoxon işaretli sıra testi (eşleştirilmiş seed × fold F1, n=25), Holm düzeltmeli:

| Model 1 | Model 2 | Ort. F1 (1) | Ort. F1 (2) | Medyan fark | p | p (Holm) | Anlamlı |
|---|---|---|---|---|---|---|---|
| Automata | LSTM | 0.5161 | 0.8521 | -0.3611 | 5.96e-08 | 3.58e-07 | evet |
| Automata | GRU | 0.5161 | 0.8354 | -0.3476 | 5.96e-08 | 3.58e-07 | evet |
| Automata | 1D-CNN | 0.5161 | 0.8417 | -0.3577 | 5.96e-08 | 3.58e-07 | evet |
| LSTM | GRU | 0.8521 | 0.8354 | +0.0029 | 5.96e-01 | 1.00e+00 | hayır |
| LSTM | 1D-CNN | 0.8521 | 0.8417 | -0.0082 | 4.26e-01 | 1.00e+00 | hayır |
| GRU | 1D-CNN | 0.8354 | 0.8417 | +0.0007 | 9.16e-01 | 1.00e+00 | hayır |

Gürültü etkisi (orijinal vs gürültülü F1, eşleştirilmiş Wilcoxon):

| Model | Orijinal | Gürültülü | Ort. düşüş | p | Anlamlı |
|---|---|---|---|---|---|
| Automata | 0.5161 | 0.5172 | -0.0011 | 4.35e-01 | hayır |
| LSTM | 0.8521 | 0.8520 | +0.0001 | 8.53e-01 | hayır |
| GRU | 0.8354 | 0.8327 | +0.0027 | 3.09e-03 | evet |
| 1D-CNN | 0.8417 | 0.8404 | +0.0013 | 2.30e-01 | hayır |

## BATADAL

### BATADAL: temel performans (orijinal test, ortalama ± std)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Oracle F1* |
|---|---|---|---|---|---|---|---|
| Automata | 0.8660 ± 0.0000 | 0.2037 ± 0.0000 | 0.1375 ± 0.0000 | 0.1642 ± 0.0000 | 0.6166 ± 0.0000 | 0.1450 ± 0.0000 | 0.2296 ± 0.0000 |
| LSTM | 0.8914 ± 0.0152 | 0.2513 ± 0.1549 | 0.2250 ± 0.3880 | 0.1595 ± 0.2130 | 0.9629 ± 0.0225 | 0.5869 ± 0.1164 | 0.7871 ± 0.0797 |
| GRU | 0.9038 ± 0.0188 | 0.2081 ± 0.2896 | 0.1375 ± 0.2179 | 0.1631 ± 0.2473 | 0.9606 ± 0.0101 | 0.5364 ± 0.0660 | 0.7634 ± 0.0398 |
| 1D-CNN | 0.8840 ± 0.0081 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0560 ± 0.0256 | 0.0509 ± 0.0005 | 0.1747 ± 0.0000 |

*Hepsine 'anomali' diyen taban çizginin F1'i: 0.1747. Oracle F1: eşik test kümesinde seçilseydi ulaşılabilecek üst sınır (yalnızca sıralama kalitesi ile eşik kalibrasyonunu ayırmak için; model seçiminde kullanılmaz).*

### BATADAL: gürültü ve unseen analizi

| Model | Orijinal F1 | Gürültülü F1 (σ=0.10) | ΔF1 | Unseen F1 | Det. Rate | Map. Acc. | Unseen satır |
|---|---|---|---|---|---|---|---|
| Automata | 0.1642 ± 0.0000 | 0.1676 ± 0.0083 | -0.0034 ± 0.0083 | – | – | 0.3750 ± 0.0000 | 16.0 ± 0.0 |
| LSTM | 0.1595 ± 0.2130 | 0.1646 ± 0.2097 | -0.0051 ± 0.0086 | – | – | 1.0000 ± 0.0000 | 16.0 ± 0.0 |
| GRU | 0.1631 ± 0.2473 | 0.1588 ± 0.2457 | 0.0043 ± 0.0069 | – | – | 1.0000 ± 0.0000 | 16.0 ± 0.0 |
| 1D-CNN | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | – | – | 1.0000 ± 0.0000 | 16.0 ± 0.0 |

*Otomata: test pattern'larının unseen oranı 0.0193 ± 0.0000, unseen satırlardaki gerçek anomali oranı 0.0000 ± 0.0000, ortalama Levenshtein mesafesi 1.00 ± 0.00.*

### BATADAL: çalışma süreleri ve model yapısı

| Model | Eğitim süresi (s) | Çıkarım süresi (s) | Seçilen eşik | Epoch / Durum sayısı |
|---|---|---|---|---|
| Automata | 0.00 ± 0.00 | 0.002 ± 0.002 | 0.0016 ± 0.0000 | 64.0 ± 0.0 |
| LSTM | 3.51 ± 0.27 | 0.122 ± 0.005 | 0.2850 ± 0.1328 | 6.8 ± 0.7 |
| GRU | 3.98 ± 0.20 | 0.123 ± 0.003 | 0.6360 ± 0.3322 | 7.4 ± 0.5 |
| 1D-CNN | 2.19 ± 0.38 | 0.065 ± 0.002 | 0.4230 ± 0.1482 | 6.8 ± 1.2 |

### BATADAL: zaman sıralı test kümesi, seed bazlı sonuçlar (F1 / Recall / Precision)

| Seed | Automata | LSTM | GRU | 1D-CNN |
|---|---|---|---|---|
| 42 | 0.164 / 0.138 / 0.204 | 0.580 / 1.000 / 0.408 | 0.638 / 0.562 / 0.738 | 0.000 / 0.000 / 0.000 |
| 123 | 0.164 / 0.138 / 0.204 | 0.109 / 0.062 / 0.417 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| 2026 | 0.164 / 0.138 / 0.204 | 0.044 / 0.025 / 0.182 | 0.177 / 0.125 / 0.303 | 0.000 / 0.000 / 0.000 |
| 7 | 0.164 / 0.138 / 0.204 | 0.065 / 0.037 / 0.250 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |
| 999 | 0.164 / 0.138 / 0.204 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 | 0.000 / 0.000 / 0.000 |

### BATADAL: istatistiksel testler

McNemar testi (aynı zaman sıralı test satırları), Holm düzeltmeli p-değerleri; her hücre: 5 seed içinde anlamlı çıkan seed sayısı ve medyan p (Holm):

| Model 1 | Model 2 | Anlamlı seed | Medyan p (Holm) | Ort. b (1 doğru, 2 yanlış) | Ort. c (1 yanlış, 2 doğru) |
|---|---|---|---|---|---|
| Automata | LSTM | 4/5 | 8.89e-03 | 36.6 | 57.8 |
| Automata | GRU | 3/5 | 6.39e-04 | 21.0 | 52.6 |
| Automata | 1D-CNN | 1/5 | 3.49e-01 | 27.0 | 42.0 |
| LSTM | GRU | 1/5 | 6.25e-01 | 13.6 | 24.0 |
| LSTM | 1D-CNN | 3/5 | 1.03e-02 | 28.2 | 22.0 |
| GRU | 1D-CNN | 2/5 | 3.40e-01 | 23.8 | 7.2 |

### Otomata parametre duyarlılığı

**SKAB — window_size değişiyor (alphabet_size = 3)**

| window_size | F1 | Durum sayısı | Teorik üst sınır | Gözlenen geçiş | Geçiş yoğunluğu | Unseen satır oranı |
|---|---|---|---|---|---|---|
| 3 | 0.5214 ± 0.0344 | 16.6 | 27 | 34.7 | 0.1272 | 0.0047 |
| 4 | 0.5161 ± 0.0316 | 34.7 | 81 | 68.5 | 0.0575 | 0.0108 |
| 5 | 0.5240 ± 0.0407 | 68.5 | 243 | 130.7 | 0.0283 | 0.0164 |
| 6 | 0.5168 ± 0.0349 | 130.7 | 729 | 238.8 | 0.0144 | 0.0235 |

**SKAB — alphabet_size değişiyor (window_size = 4)**

| alphabet_size | F1 | Durum sayısı | Teorik üst sınır | Gözlenen geçiş | Geçiş yoğunluğu | Unseen satır oranı |
|---|---|---|---|---|---|---|
| 3 | 0.5161 ± 0.0316 | 34.7 | 81 | 68.5 | 0.0575 | 0.0108 |
| 4 | 0.5263 ± 0.0336 | 68.5 | 256 | 138.4 | 0.0299 | 0.0028 |
| 5 | 0.5175 ± 0.0260 | 120.3 | 625 | 246.6 | 0.0172 | 0.0124 |
| 6 | 0.5082 ± 0.0218 | 178.3 | 1296 | 379.5 | 0.0121 | 0.0260 |

**BATADAL — window_size değişiyor (alphabet_size = 3)**

| window_size | F1 | Durum sayısı | Teorik üst sınır | Gözlenen geçiş | Geçiş yoğunluğu | Unseen satır oranı |
|---|---|---|---|---|---|---|
| 3 | 0.1034 ± 0.0000 | 25.0 | 27 | 64.0 | 0.1024 | 0.0072 |
| 4 | 0.1642 ± 0.0000 | 64.0 | 81 | 143.0 | 0.0349 | 0.0191 |
| 5 | 0.2027 ± 0.0000 | 143.0 | 243 | 274.0 | 0.0134 | 0.0407 |
| 6 | 0.1571 ± 0.0000 | 274.0 | 729 | 450.0 | 0.0060 | 0.1029 |

**BATADAL — alphabet_size değişiyor (window_size = 4)**

| alphabet_size | F1 | Durum sayısı | Teorik üst sınır | Gözlenen geçiş | Geçiş yoğunluğu | Unseen satır oranı |
|---|---|---|---|---|---|---|
| 3 | 0.1642 ± 0.0000 | 64.0 | 81 | 143.0 | 0.0349 | 0.0191 |
| 4 | 0.2597 ± 0.0000 | 165.0 | 256 | 364.0 | 0.0134 | 0.0407 |
| 5 | 0.0000 ± 0.0000 | 300.0 | 625 | 608.0 | 0.0068 | 0.1220 |
| 6 | 0.1827 ± 0.0000 | 469.0 | 1296 | 838.0 | 0.0038 | 0.1866 |

### Çapraz veri seti genellenebilirliği (Tablo 3)

Tüm modeller ortak temsil olan z-normalize PC1 ile çalışır; satır = eğitim veri seti, sütun = test veri seti. Köşegen, aynı PC1 temsiliyle veri seti içi referanstır.

**F1**

| Model | Train / Test | SKAB | BATADAL |
|---|---|---|---|
| Automata | Train: SKAB | 0.490 ± 0.026 | 0.175 ± 0.000 |
| Automata | Train: BATADAL | 0.293 ± 0.057 | 0.164 ± 0.000 |
| LSTM | Train: SKAB | 0.514 ± 0.017 | 0.173 ± 0.010 |
| LSTM | Train: BATADAL | 0.301 ± 0.056 | 0.004 ± 0.007 |
| GRU | Train: SKAB | 0.506 ± 0.021 | 0.138 ± 0.069 |
| GRU | Train: BATADAL | 0.173 ± 0.152 | 0.072 ± 0.045 |
| 1D-CNN | Train: SKAB | 0.507 ± 0.023 | 0.182 ± 0.040 |
| 1D-CNN | Train: BATADAL | 0.329 ± 0.091 | 0.017 ± 0.033 |

**ROC-AUC**

| Model | Train / Test | SKAB | BATADAL |
|---|---|---|---|
| Automata | Train: SKAB | 0.449 ± 0.065 | 0.407 ± 0.015 |
| Automata | Train: BATADAL | 0.358 ± 0.044 | 0.617 ± 0.000 |
| LSTM | Train: SKAB | 0.636 ± 0.072 | 0.575 ± 0.081 |
| LSTM | Train: BATADAL | 0.462 ± 0.095 | 0.436 ± 0.085 |
| GRU | Train: SKAB | 0.634 ± 0.070 | 0.535 ± 0.076 |
| GRU | Train: BATADAL | 0.358 ± 0.057 | 0.396 ± 0.014 |
| 1D-CNN | Train: SKAB | 0.650 ± 0.079 | 0.637 ± 0.073 |
| 1D-CNN | Train: BATADAL | 0.374 ± 0.066 | 0.241 ± 0.013 |

### SKAB otomata ablasyonu (5 seed × 5 fold)

| Varyant | Deney başı kalibrasyon | Global ölçekleme | Durum önseli | F1 | ROC-AUC | PC1 açıklanan varyans | En büyük PC1 yükleri |
|---|---|---|---|---|---|---|---|
| A_strict | hayır | evet | hayır | 0.5161 ± 0.0316 | 0.451 ± 0.059 | 0.295 | Temperature (0.58), Thermocouple (0.58), Accelerometer1RMS (0.51) |
| B_baseline | evet | evet | hayır | 0.5127 ± 0.0399 | 0.492 ± 0.072 | 0.189 | Accelerometer2RMS (0.58), Accelerometer1RMS (0.56), Temperature (0.46) |
| C_baseline_noscale | evet | hayır | hayır | 0.5698 ± 0.1305 | 0.630 ± 0.113 | 0.475 | Volume Flow RateRMS (0.78), Temperature (0.47), Thermocouple (0.06) |
| D_C_plus_prior | evet | hayır | evet | 0.5605 ± 0.1364 | 0.658 ± 0.122 | 0.475 | Volume Flow RateRMS (0.78), Temperature (0.47), Thermocouple (0.06) |
