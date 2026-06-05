# From Black-Box to Explainability: Probabilistic Automata for Time Series Analysis

## Proje Tanımı

Bu proje, zaman serisi verileri üzerinde anomali tespiti amacıyla **kara kutu (black-box)** derin öğrenme modelleri ile **yorumlanabilir (interpretable) olasılıksal otomata** modellerini karşılaştırmaktadır. Yalnızca performans değil; genellenebilirlik, gürültüye dayanıklılık ve açıklanabilirlik kriterleri de analiz edilmektedir.

---

## Veri Setleri

### SKAB (valve1 + valve2)

- `data/valve1/` ve `data/valve2/` altındaki tüm `.csv` dosyaları birleştirilir.
- Hedef değişken: `anomaly`
- Eklenen sütunlar (model girdisi değil): `source_group`, `source_file`
- Model girdisi dışı sütunlar: `datetime`, `changepoint`, `source_group`, `source_file`
- Değerlendirme: **dosya bazlı StratifiedGroupKFold (5-fold)**

### BATADAL (Training Dataset 2)

- Dosya: `data/training_dataset_2_batadal.csv`
- Hedef değişken: `ATT_FLAG` *(veri dosyasında kontrol ediniz)*
- Zaman sütunu: `DATETIME` (model girdisi değil)
- Bölme: **%60 train / %20 val / %20 test** (zaman sırasına göre)

---

## Kurulum

```bash
pip install -r requirements.txt
```

---

## Kullanım

```bash
# Tüm deneyleri çalıştır (test + skab + batadal + parametre analizi)
python main.py --mode all

# Yalnızca unit testler
python main.py --mode test

# Yalnızca SKAB
python main.py --mode skab

# Yalnızca BATADAL
python main.py --mode batadal

# Parametre duyarlılık analizi
python main.py --mode params --dataset BATADAL
```

---

## Proje Yapısı

```
yazlab2/
├── configs/
│   └── config.py          # Merkezi konfigürasyon (hard-coded değer yok)
├── src/
│   ├── data/
│   │   ├── skab_loader.py     # SKAB veri yükleyici
│   │   ├── batadal_loader.py  # BATADAL veri yükleyici
│   │   └── preprocessor.py    # Normalizasyon + PCA (leakage önleme)
│   ├── automata/
│   │   ├── paa.py             # PAA dönüşümü
│   │   ├── sax.py             # SAX sembolik temsil
│   │   ├── levenshtein.py     # Edit distance & unseen eşleme
│   │   └── probabilistic_automata.py  # Ana otomata modeli
│   ├── models/
│   │   ├── base_model.py      # Soyut model arayüzü
│   │   ├── lstm_model.py      # LSTM
│   │   ├── gru_model.py       # GRU
│   │   ├── cnn_model.py       # 1D-CNN
│   │   ├── model_factory.py   # Model fabrikası
│   │   └── sequence_builder.py # Sliding window sekans oluşturucu
│   ├── explainability/
│   │   └── explainability_engine.py  # Açıklanabilirlik modülü
│   ├── evaluation/
│   │   ├── metrics.py         # Accuracy, Precision, Recall, F1, Wilcoxon, McNemar
│   │   └── cross_validation.py # GroupKFold & temporal split
│   ├── utils/
│   │   ├── logger.py          # Loglama & deney takibi
│   │   └── visualizer.py      # Grafikler (confusion matrix, ROC, heatmap vs.)
│   └── pipelines/
│       ├── skab_pipeline.py
│       ├── batadal_pipeline.py
│       └── param_sensitivity_pipeline.py
├── tests/
│   ├── test_automata.py       # Levenshtein + otomata birim testleri
│   ├── test_preprocessing.py  # Ön işleme birim testleri
│   └── test_metrics.py        # Metrik birim testleri
├── results/                   # Otomatik oluşturulur
├── main.py                    # Ana giriş noktası
└── requirements.txt
```

---

## Modeller

### Derin Öğrenme (Black-Box)

| Model  | Açıklama |
|--------|----------|
| LSTM   | Long Short-Term Memory |
| GRU    | Gated Recurrent Unit |
| 1D-CNN | 1 Boyutlu Konvolüsyonel Ağ |

**Ortak Hiperparametreler:**
- Epoch üst sınırı: 50
- Batch size: 32
- Early stopping: validation loss (patience = 5)
- Random seeds: [42, 123, 2026, 7, 999]

### Olasılıksal Otomata (Interpretable)

```
Zaman Serisi → PAA → SAX → Sliding Window → Durum Grafiği
                                               ↓
                            P(Si → Sj) = count(Si→Sj) / count(Si)
                                               ↓
                     Path Prob = Π P(Si → Si+1)
                                               ↓
                     Düşük olasılık → ANOMALİ
```

---

## Unseen Pattern Yönetimi

Test aşamasında eğitimde görülmemiş pattern'larla karşılaşıldığında:

1. Levenshtein (Edit Distance) algoritması uygulanır
2. En yakın bilinen pattern tespit edilir
3. Sistem bu durum üzerinden devam eder

```python
# Örnek: "adc" → unseen, nearest = "abc" (dist = 1)
nearest, dist = find_nearest_pattern("adc", known_patterns)
```

---

## Olasılıksal Açıklanabilirlik Çıktısı

Her karar için üretilen açıklama:

```
[SYSTEM DECISION]
Time Step    : 5
Current State: aab
Incoming Pat.: adc
Status       : UNSEEN
Nearest Pat. : abc (edit_dist = 1)
Transitions  :
  aab -> abc : 0.7200
Path Prob.   : 0.720000
Decision     : NORMAL
Confidence   : 0.720000
```

JSON formatı:
```json
{
  "time_step": 5,
  "state": "aab",
  "pattern": "adc",
  "status": "unseen",
  "mapped_to": "abc",
  "edit_distance": 1,
  "transitions": [{"from": "aab", "to": "abc", "probability": 0.72}],
  "path_probability": 0.72,
  "decision": "normal",
  "confidence_score": 0.72
}
```

---

## Deneysel Tasarım

### Senaryolar

| Senaryo | Açıklama |
|---------|----------|
| Orijinal | Ham veri |
| Gürültülü | Gaussian noise (σ=0.1) |
| Unseen | SAX sözlüğünde bulunmayan pattern'lar |

### Parametre Analizi

| Parametre | Test Değerleri |
|-----------|----------------|
| window_size | 3, 4, 5, 6 |
| alphabet_size | 3, 4, 5, 6 |

---

## Geçiş Olasılığı Formülü

$$P(S_i \to S_j) = \frac{\text{Geçiş Sayısı}(S_i \to S_j)}{\text{Toplam Çıkış Sayısı}(S_i)}$$

$$P(\text{sequence}) = \prod P(S_i \to S_{i+1})$$

---

## Değerlendirme Metrikleri

- **Accuracy**, **Precision**, **Recall**, **F1-score**
- İstatistiksel testler: **Wilcoxon** ve **McNemar** (modeller arası farkların anlamlılığı)
- Sonuçlar: **ortalama ± standart sapma** (5 seed üzerinden)

---

## Görselleştirmeler

`results/` klasöründe üretilen grafikler:

- Confusion Matrix
- ROC Eğrisi
- Precision-Recall Eğrisi
- Automata State Diagram
- Transition Probability Heatmap
- Parametre Duyarlılık Grafikleri
- Model Karşılaştırma Bar Grafiği

---

## Önemli Notlar

- Normalizasyon ve PCA yalnızca **train** verisi üzerinde `fit` edilir.
- SAX sözlüğü ve otomata geçiş olasılıkları yalnızca **train** verisiyle oluşturulur.
- BATADAL için satır bazlı rastgele bölme **kesinlikle yapılmaz**.
- Hard-coded parametre kullanılmaz; tüm değerler `configs/config.py` üzerinden yönetilir.

---

## Son Teslim Tarihi

**7 Haziran 2026, Pazar 23:59**

Sunum: 8–12 Haziran 2026
