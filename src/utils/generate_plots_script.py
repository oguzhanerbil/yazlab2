"""
Tüm Zorunlu Görselleştirmeleri (Confusion Matrix, ROC/PR, State Diagram, Heatmap vb.) Oluşturan Script.
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from configs import config
from src.data import SKABLoader, BATADALLoader, Preprocessor
from src.automata import ProbabilisticAutomata
from src.models import ModelFactory, build_sequences
from src.utils import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_precision_recall_curve,
    plot_automata_state_diagram,
    plot_transition_heatmap,
    plot_model_comparison,
)
from src.evaluation import skab_kfold_splits, batadal_temporal_split

def main():
    print("=== GÖRSELLEŞTİRME GRAFİKLERİ OLUŞTURULUYOR ===")
    os.makedirs(config.experiment.results_dir, exist_ok=True)

    # 1. SKAB VERİ SETİNİ YÜKLE VE İLK FOLD'U AL
    loader = SKABLoader(config.data)
    df = loader.load()
    X_raw, y_raw = loader.get_features_and_target(df)
    groups = loader.get_groups(df)

    splits = list(skab_kfold_splits(X_raw.values, y_raw.values, groups, n_splits=5))
    train_idx, test_idx = splits[0]

    X_tr, y_tr = X_raw.values[train_idx], y_raw.values[train_idx]
    X_te, y_te = X_raw.values[test_idx], y_raw.values[test_idx]

    # Preprocessor
    prep = Preprocessor(config.preprocessing)
    X_tr_p = prep.fit_transform(pd.DataFrame(X_tr))
    X_te_p = prep.transform(pd.DataFrame(X_te))

    # 2. AUTOMATA MODELİNİ EĞİT VE TAHMİN AL
    print("Automata modeli eğitiliyor...")
    automata = ProbabilisticAutomata(config.automata)
    automata.fit(X_tr_p.flatten())
    predictions, explanations = automata.predict(X_te_p.flatten())

    min_len = min(len(predictions), len(y_te))
    y_te_trunc = y_te[:min_len]
    y_pred_trunc = predictions[:min_len]
    y_proba_trunc = np.array([e["path_probability"] for e in explanations[:min_len]])
    # probability normalize et: düşük olasılık anomaliye karşılık geldiği için 1 - proba yapalım (ROC için uygun)
    if y_proba_trunc.max() > 0:
        y_proba_norm = 1.0 - (y_proba_trunc / y_proba_trunc.max())
    else:
        y_proba_norm = 1.0 - y_proba_trunc

    # Grafik 1: Automata Confusion Matrix
    print("Automata Confusion Matrix çiziliyor...")
    plot_confusion_matrix(
        y_te_trunc, y_pred_trunc,
        title="SKAB Automata - Confusion Matrix",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_automata_confusion_matrix.png")
    )

    # Grafik 2: Automata Durum Geçiş Diyagramı (State Diagram)
    print("Automata Durum Diyagramı çiziliyor...")
    plot_automata_state_diagram(
        automata.get_transition_matrix(),
        title="SKAB Automata - State Diagram",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_automata_state_diagram.png"),
        min_prob=0.02
    )

    # Grafik 3: Automata Geçiş Olasılığı Heatmap (Transition Heatmap)
    print("Automata Geçiş Isı Haritası çiziliyor...")
    plot_transition_heatmap(
        automata.get_transition_matrix(),
        title="SKAB Automata - Transition Heatmap",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_automata_heatmap.png")
    )

    # 3. DERİN ÖĞRENME MODELİNİ (1D-CNN) KISMEN EĞİT VE GRAFİKLERİ ÇİZ
    print("1D-CNN modeli hızlıca eğitiliyor (Grafikler için)...")
    seq_len = config.deep_learning.sequence_length
    X_tr_seq, y_tr_seq = build_sequences(X_tr_p, y_tr, seq_len)
    X_te_seq, y_te_seq = build_sequences(X_te_p, y_te, seq_len)

    # Hızlı eğitim için epoch sayısını düşürelim
    dl_cfg = config.deep_learning
    dl_cfg.epochs = 5  # sadece grafikleri çizmek için 5 epoch yeterli
    model = ModelFactory.create("1D-CNN", dl_cfg)
    input_shape = (X_tr_seq.shape[1], X_tr_seq.shape[2])
    model.build(input_shape, seed=42)
    model.fit(X_tr_seq, y_tr_seq)

    y_pred_dl = model.predict(X_te_seq)
    y_proba_dl = model.predict_proba(X_te_seq)

    # Grafik 4: DL Confusion Matrix
    print("DL Confusion Matrix çiziliyor...")
    plot_confusion_matrix(
        y_te_seq, y_pred_dl,
        title="SKAB 1D-CNN - Confusion Matrix",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_dl_confusion_matrix.png")
    )

    # Grafik 5: DL ROC Eğrisi
    print("DL ROC Eğrisi çiziliyor...")
    plot_roc_curve(
        y_te_seq, y_proba_dl,
        model_name="1D-CNN",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_dl_roc_curve.png")
    )

    # Grafik 6: DL Precision-Recall Eğrisi
    print("DL Precision-Recall Eğrisi çiziliyor...")
    plot_precision_recall_curve(
        y_te_seq, y_proba_dl,
        model_name="1D-CNN",
        save_path=os.path.join(config.experiment.results_dir, "SKAB_dl_pr_curve.png")
    )

    # 4. MODEL KARŞILAŞTIRMA BAR GRAFİĞİNİ ÇİZ
    # JSON sonuçlarından F1-score'ları okuyalım
    print("Model Karşılaştırma grafikleri çiziliyor...")
    import json
    skab_results_path = os.path.join(config.experiment.results_dir, "skab_results.json")
    batadal_results_path = os.path.join(config.experiment.results_dir, "batadal_results.json")

    # SKAB için
    if os.path.exists(skab_results_path):
        with open(skab_results_path, "r") as f:
            skab_data = json.load(f)
        
        # Model ve orijinal senaryo bazlı F1'leri çekelim
        skab_f1 = {}
        for entry in skab_data:
            model_name = entry["model"]
            scenario = entry.get("scenario", "original")
            if scenario == "original":
                f1 = entry["metrics"].get("f1", 0)
                if model_name not in skab_f1:
                    skab_f1[model_name] = []
                skab_f1[model_name].append(f1)
        
        skab_agg = {}
        for k, v in skab_f1.items():
            skab_agg[k] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
        
        plot_model_comparison(
            skab_agg,
            metric="f1",
            title="SKAB Model Karşılaştırması (F1-score)",
            save_path=os.path.join(config.experiment.results_dir, "SKAB_model_comparison.png")
        )

    # BATADAL için
    if os.path.exists(batadal_results_path):
        with open(batadal_results_path, "r") as f:
            batadal_data = json.load(f)
        
        batadal_f1 = {}
        for entry in batadal_data:
            model_name = entry["model"]
            scenario = entry.get("scenario", "original")
            if scenario == "original":
                f1 = entry["metrics"].get("f1", 0)
                if model_name not in batadal_f1:
                    batadal_f1[model_name] = []
                batadal_f1[model_name].append(f1)
        
        batadal_agg = {}
        for k, v in batadal_f1.items():
            batadal_agg[k] = {"mean": float(np.mean(v)), "std": float(np.std(v))}
        
        plot_model_comparison(
            batadal_agg,
            metric="f1",
            title="BATADAL Model Karşılaştırması (F1-score)",
            save_path=os.path.join(config.experiment.results_dir, "BATADAL_model_comparison.png")
        )

    print("Tüm grafikler başarıyla results/ dizinine kaydedildi.")

if __name__ == "__main__":
    main()
