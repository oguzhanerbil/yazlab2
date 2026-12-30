"""
Ortak deney çekirdeği.

Bir bölme (SKAB'da bir fold, BATADAL'da zaman sıralı split) için:
  1. Preprocessor yalnızca TRAIN üzerinde fit edilir (scaler + PCA + PC1 z-norm).
  2. Otomata: geçişler yalnızca normal train parçalarından öğrenilir, eşik doğrulamada seçilir.
  3. LSTM / GRU / 1D-CNN: tüm standartlaştırılmış sensörlerle eğitilir, early stopping ve
     eşik seçimi doğrulama kümesinde yapılır.
  4. Senaryolar (tüm modeller AYNI test satırlarında):
       original : temiz test verisi
       noise    : standartlaştırılmış test özelliklerine N(0, noise_std^2) Gauss gürültüsü
                  (aynı bozulmuş girdi hem DL'e hem PCA->otomata'ya gider; model yeniden eğitilmez)
       unseen   : train SAX sözlüğünde bulunmayan pattern'ların kapsadığı test satırları
"""

import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from configs import Config
from src.automata import ProbabilisticAutomata
from src.data import Preprocessor, add_gaussian_noise
from src.evaluation import compute_metrics
from src.models import build_sequences, create_model
from src.utils import get_logger

logger = get_logger("ExperimentCore")


@dataclass
class SplitData:
    X_train: pd.DataFrame
    y_train: np.ndarray
    seg_train: np.ndarray
    X_val: pd.DataFrame
    y_val: np.ndarray
    seg_val: np.ndarray
    X_test: pd.DataFrame
    y_test: np.ndarray
    seg_test: np.ndarray


# ---------------------------------------------------------------------- #
#  Yardımcılar                                                             #
# ---------------------------------------------------------------------- #
def segment_slices(seg_ids: np.ndarray) -> List[slice]:
    """Ardışık segment kimliklerinden slice listesi."""
    seg_ids = np.asarray(seg_ids)
    if len(seg_ids) == 0:
        return []
    cut = np.where(seg_ids[1:] != seg_ids[:-1])[0] + 1
    bounds = np.concatenate([[0], cut, [len(seg_ids)]])
    return [slice(int(a), int(b)) for a, b in zip(bounds[:-1], bounds[1:])]


def normal_runs(series: np.ndarray, y: np.ndarray, seg_ids: np.ndarray, min_len: int) -> List[np.ndarray]:
    """Her segment içindeki kesintisiz normal (y=0) parçalar."""
    runs = []
    for sl in segment_slices(seg_ids):
        s, lab = series[sl], y[sl]
        normal = lab == 0
        if not normal.any():
            continue
        edges = np.diff(np.concatenate([[0], normal.astype(int), [0]]))
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            if b - a >= min_len:
                runs.append(s[a:b])
    return runs


def fit_automata(cfg_automata, z_train, y_train, seg_train, z_val, y_val, seg_val) -> ProbabilisticAutomata:
    """Otomatayı (normal) train parçalarında eğitir ve eşiği doğrulamada kalibre eder."""
    automata = ProbabilisticAutomata(cfg_automata)
    min_len = cfg_automata.paa_segment_size * (cfg_automata.window_size + 1)
    if cfg_automata.train_on_normal_only:
        segments = normal_runs(z_train, y_train, seg_train, min_len)
    else:
        segments = [z_train[sl] for sl in segment_slices(seg_train)]
    automata.fit(segments)
    val_sl = segment_slices(seg_val)
    automata.calibrate_threshold([z_val[sl] for sl in val_sl], [y_val[sl] for sl in val_sl])
    return automata


def score_automata(automata: ProbabilisticAutomata, z: np.ndarray, seg: np.ndarray):
    """Segment bazlı skorlar; satır bazlı (prob, pred, unseen_mask) ve skor nesneleri."""
    probs, unseen, scores = [], [], []
    for sl in segment_slices(seg):
        sc = automata.score(z[sl])
        probs.append(sc.row_path_prob)
        st = np.array([s == "unseen" for s in sc.status], dtype=bool)
        unseen.append(st[sc.row_pattern_index] if len(st) else np.zeros(sc.n_rows, dtype=bool))
        scores.append(sc)
    prob = np.concatenate(probs)
    return prob, (prob <= automata.threshold).astype(int), np.concatenate(unseen), scores


# ---------------------------------------------------------------------- #
#  Ana fonksiyon                                                           #
# ---------------------------------------------------------------------- #
def run_split(
    split: SplitData,
    seed: int,
    cfg: Config,
    models: Optional[List[str]] = None,
    collect_artifacts: bool = False,
) -> Tuple[List[dict], Dict[str, np.ndarray], Optional[dict]]:
    """
    Returns:
        records     : her (model, senaryo) için metrik kaydı
        predictions : model -> orijinal test tahminleri (McNemar için)
        artifacts   : grafik/açıklama için ek nesneler (collect_artifacts=True ise)
    """
    exp = cfg.experiment
    models = models if models is not None else cfg.deep_learning.models
    records: List[dict] = []
    predictions: Dict[str, np.ndarray] = {}
    scores_out: Dict[str, np.ndarray] = {}
    y_te = split.y_test

    # ---------------- Ön işleme (yalnızca train'de fit) ----------------
    prep = Preprocessor(cfg.preprocessing).fit(split.X_train)
    S_tr, S_val, S_te = prep.transform(split.X_train), prep.transform(split.X_val), prep.transform(split.X_test)
    z_tr, z_val, z_te = prep.to_pc1(S_tr), prep.to_pc1(S_val), prep.to_pc1(S_te)
    S_te_noise = add_gaussian_noise(S_te, exp.noise_std, seed=seed)
    z_te_noise = prep.to_pc1(S_te_noise)
    pca_var = prep.explained_variance_ratio()
    pc1_var = float(pca_var[0]) if pca_var is not None else 1.0

    # ---------------- Otomata ----------------
    t0 = time.time()
    automata = fit_automata(cfg.automata, z_tr, split.y_train, split.seg_train, z_val, split.y_val, split.seg_val)
    train_time = time.time() - t0
    t1 = time.time()
    prob_o, pred_o, unseen_mask, sc_list = score_automata(automata, z_te, split.seg_test)
    infer_time = time.time() - t1
    prob_n, pred_n, unseen_mask_noise, _ = score_automata(automata, z_te_noise, split.seg_test)
    n_patterns = sum(len(sc.patterns) for sc in sc_list)
    n_unseen_patterns = sum(sum(1 for s in sc.status if s == "unseen") for sc in sc_list)
    mean_dist = (np.mean([d for sc in sc_list for d, s in zip(sc.distances, sc.status) if s == "unseen"])
                 if n_unseen_patterns else float("nan"))
    common = {
        "n_states": automata.get_state_count(),
        "n_transitions": automata.get_transition_count(),
        "transition_density": round(automata.get_transition_density(), 6),
        "threshold": automata.threshold,
        "train_time_s": round(train_time, 4),
        "infer_time_s": round(infer_time, 4),
        "pc1_explained_variance": round(pc1_var, 4),
    }
    a_score_o = automata.anomaly_score(prob_o)
    records.append({"model": "Automata", "scenario": "original",
                    **compute_metrics(y_te, pred_o, a_score_o), **common,
                    "unseen_pattern_rate": round(n_unseen_patterns / max(n_patterns, 1), 6)})
    records.append({"model": "Automata", "scenario": "noise",
                    **compute_metrics(y_te, pred_n, automata.anomaly_score(prob_n)), **common,
                    "unseen_pattern_rate": round(float(unseen_mask_noise.mean()), 6)})
    predictions["Automata"] = pred_o
    scores_out["Automata"] = a_score_o

    # gürültü seviyesi eğrisi (yalnızca çıkarım)
    noise_curve = {"Automata": []}
    for lvl in exp.noise_levels:
        z_l = prep.to_pc1(add_gaussian_noise(S_te, lvl, seed=seed))
        _, p_l, _, _ = score_automata(automata, z_l, split.seg_test)
        noise_curve["Automata"].append(compute_metrics(y_te, p_l)["f1"])

    # ---------------- Derin öğrenme ----------------
    seq_len = cfg.deep_learning.sequence_length
    dl_artifacts = {}
    if models:
        Xtr_seq, _ = build_sequences(S_tr, None, seq_len, split.seg_train)
        Xval_seq, _ = build_sequences(S_val, None, seq_len, split.seg_val)
        Xte_seq, _ = build_sequences(S_te, None, seq_len, split.seg_test)
        Xte_noise_seq, _ = build_sequences(S_te_noise, None, seq_len, split.seg_test)
    for name in models:
        model = create_model(name, cfg.deep_learning)
        model.build((seq_len, S_tr.shape[1]), seed=seed)
        t0 = time.time()
        model.fit(Xtr_seq, split.y_train, Xval_seq, split.y_val)
        train_time = time.time() - t0
        model.calibrate_threshold(Xval_seq, split.y_val)
        t1 = time.time()
        proba_o = model.predict_proba(Xte_seq)
        infer_time = time.time() - t1
        proba_n = model.predict_proba(Xte_noise_seq)
        p_o = (proba_o >= model.threshold).astype(int)
        p_n = (proba_n >= model.threshold).astype(int)
        info = {"threshold": model.threshold, "train_time_s": round(train_time, 2),
                "infer_time_s": round(infer_time, 4), "epochs_trained": getattr(model, "epochs_trained", None),
                "n_params": model.count_parameters()}
        records.append({"model": name, "scenario": "original", **compute_metrics(y_te, p_o, proba_o), **info})
        records.append({"model": name, "scenario": "noise", **compute_metrics(y_te, p_n, proba_n), **info})
        predictions[name] = p_o
        scores_out[name] = proba_o
        noise_curve[name] = []
        for lvl in exp.noise_levels:
            X_l, _ = build_sequences(add_gaussian_noise(S_te, lvl, seed=seed), None, seq_len, split.seg_test)
            noise_curve[name].append(compute_metrics(y_te, model.predict(X_l))["f1"])
        dl_artifacts[name] = {"proba": proba_o, "pred": p_o}
        logger.info(f"  {name:7s} F1={records[-2]['f1']:.4f} (noise {records[-1]['f1']:.4f}) "
                    f"epochs={info['epochs_trained']} thr={model.threshold:.3f} t={train_time:.1f}s")

    # ---------------- Unseen senaryosu (aynı satır alt kümesi) ----------------
    n_unseen_rows = int(unseen_mask.sum())
    for name, pred in predictions.items():
        rec = {"model": name, "scenario": "unseen", "unseen_rows": n_unseen_rows,
               "unseen_row_rate": round(n_unseen_rows / max(len(y_te), 1), 6)}
        if n_unseen_rows:
            yu = y_te[unseen_mask]
            score_u = scores_out[name][unseen_mask]
            rec.update(compute_metrics(yu, pred[unseen_mask], score_u))
            rec["anomaly_rate_in_unseen"] = round(float(yu.mean()), 6)
            rec["det_rate"] = rec["recall"]            # unseen bölgedeki anomalilerin yakalanma oranı
            rec["map_acc"] = rec["accuracy"]           # eşleme sonrası karar doğruluğu
        if name == "Automata":
            rec["unseen_pattern_rate"] = round(n_unseen_patterns / max(n_patterns, 1), 6)
            rec["mean_edit_distance"] = round(float(mean_dist), 4) if n_unseen_patterns else None
        records.append(rec)

    logger.info(f"  Automata F1={records[0]['f1']:.4f} (noise {records[1]['f1']:.4f}) states={common['n_states']} "
                f"thr={automata.threshold:.2e} unseen_rows={n_unseen_rows}")

    curve_rec = {"model": "_noise_curve", "scenario": "noise_curve", "levels": list(exp.noise_levels),
                 "f1": noise_curve}
    records.append(curve_rec)

    artifacts = None
    if collect_artifacts:
        artifacts = {
            "y_test": y_te, "automata": automata, "automata_scores": sc_list,
            "automata_prob": prob_o, "automata_pred": pred_o, "unseen_mask": unseen_mask,
            "seg_test": split.seg_test, "dl": dl_artifacts, "z_test": z_te,
        }
    return records, predictions, artifacts
