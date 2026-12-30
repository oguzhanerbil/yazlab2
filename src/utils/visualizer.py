"""
Görselleştirme modülü (statik PNG).
- Confusion matrix ızgarası (tüm modeller)
- ROC ve Precision-Recall eğrileri
- Otomata durum diyagramı ve geçiş olasılığı ısı haritası
- Parametre duyarlılık grafikleri (F1, durum sayısı, geçiş sayısı)
- Model karşılaştırma ve gürültü dayanıklılığı grafikleri
- Zaman çizelgesi (sinyal, etiket, model skorları)

Renkler: modeller sabit sırayla sabit renk alır (rank'e göre değil).
"""

import os
from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
from sklearn.metrics import (auc, confusion_matrix, precision_recall_curve,  # noqa: E402
                             roc_curve)

MODEL_COLORS = {"Automata": "#257de0", "LSTM": "#f47230", "GRU": "#00b894", "1D-CNN": "#f2a600"}
SCENARIO_HATCH = {"original": "", "noise": "//", "unseen": ".."}
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False,
})


def _color(model: str) -> str:
    return MODEL_COLORS.get(model, "#6a4ce2")


def _save(fig, save_path: Optional[str]) -> None:
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight", facecolor="white")
        plt.close(fig)


# ---------------------------------------------------------------------- #
def plot_confusion_matrix(y_true, y_pred, title="Confusion Matrix", save_path=None, ax=None):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}", ha="center", va="center",
                color="white" if v > cm.max() * 0.55 else TEXT, fontsize=10)
    ax.set_xticks([0, 1], ["Normal", "Anomali"])
    ax.set_yticks([0, 1], ["Normal", "Anomali"])
    ax.set_xlabel("Tahmin")
    ax.set_ylabel("Gerçek")
    ax.set_title(title)
    if own:
        _save(fig, save_path)


def plot_confusion_grid(y_true, preds: Dict[str, np.ndarray], title: str, save_path: str) -> None:
    n = len(preds)
    fig, axes = plt.subplots(1, n, figsize=(3.4 * n, 3.3))
    for ax, (name, p) in zip(np.atleast_1d(axes), preds.items()):
        plot_confusion_matrix(y_true, p, title=name, ax=ax)
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    _save(fig, save_path)


def plot_roc_pr(y_true, scores: Dict[str, np.ndarray], title: str, save_path: str) -> None:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    base = float(np.mean(y_true))
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        prec, rec, _ = precision_recall_curve(y_true, s)
        a1.plot(fpr, tpr, lw=2, color=_color(name), label=f"{name} (AUC={auc(fpr, tpr):.3f})")
        a2.plot(rec, prec, lw=2, color=_color(name), label=f"{name} (AP={auc(rec, prec):.3f})")
    a1.plot([0, 1], [0, 1], ls="--", lw=1, color=TEXT2)
    a2.axhline(base, ls="--", lw=1, color=TEXT2, label=f"Rastgele (={base:.2f})")
    a1.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="ROC eğrisi")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall eğrisi", ylim=(0, 1.02))
    # lejantlar eksenlerin altında: eğrilerin üstünü örtmez
    for a in (a1, a2):
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    fig.suptitle(title, color=TEXT)
    fig.tight_layout()
    _save(fig, save_path)


def plot_automata_state_diagram(transition_probs: Dict[str, Dict[str, float]], state_freq: Dict[str, int],
                                title: str, save_path: str, min_prob: float = 0.05) -> None:
    """Dairesel yerleşimli durum diyagramı. Düğüm boyutu ~ eğitim frekansı, ok kalınlığı ~ olasılık."""
    states = list(transition_probs.keys())
    n = len(states)
    if n == 0:
        return
    ang = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, n, endpoint=False)
    pos = {s: (np.cos(a), np.sin(a)) for s, a in zip(states, ang)}
    fmax = max(state_freq.get(s, 1) for s in states)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.axis("off")
    for src, targets in transition_probs.items():
        for dst, p in targets.items():
            if p < min_prob or dst not in pos:
                continue
            (x1, y1), (x2, y2) = pos[src], pos[dst]
            if src == dst:
                ax.add_patch(plt.Circle((x1 * 1.13, y1 * 1.13), 0.07, fill=False, lw=0.6 + 3 * p, ec="#8aa9cf"))
                ax.text(x1 * 1.27, y1 * 1.27, f"{p:.2f}", fontsize=6.5, color=TEXT2, ha="center", va="center")
                continue
            arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle="arc3,rad=0.15", arrowstyle="-|>",
                                  mutation_scale=9, lw=0.4 + 3 * p, color="#8aa9cf", alpha=0.85,
                                  shrinkA=20, shrinkB=20)
            ax.add_patch(arr)
            if p >= 0.2:
                # etiket yayın gerçek orta noktasına (arc3: M + rad/2 * (dy, -dx)); zıt yönlü oklar ayrışır
                dx, dy = x2 - x1, y2 - y1
                lx, ly = (x1 + x2) / 2 + 0.075 * dy, (y1 + y2) / 2 - 0.075 * dx
                ax.text(lx, ly, f"{p:.2f}", fontsize=6.5, color=TEXT2, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8), zorder=2)
    for s, (x, y) in pos.items():
        r_min = 0.02 * len(s) + 0.01          # etiket düğümün içine sığsın
        r = r_min + 0.05 * np.sqrt(state_freq.get(s, 1) / fmax)
        ax.add_patch(plt.Circle((x, y), r, color="#257de0", zorder=3, ec="white", lw=2))
        ax.text(x, y, s, ha="center", va="center", fontsize=7, color="white", zorder=4, fontweight="bold")
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-1.45, 1.45)
    ax.set_title(title + f"\n(en sık {n} durum; ok: P ≥ {min_prob}, kalınlık ∝ olasılık, düğüm ∝ frekans)",
                 color=TEXT)
    _save(fig, save_path)


def plot_transition_heatmap(transition_probs: Dict[str, Dict[str, float]], title: str, save_path: str) -> None:
    states = list(transition_probs.keys())
    n = len(states)
    if n == 0:
        return
    idx = {s: i for i, s in enumerate(states)}
    M = np.zeros((n, n))
    for src, t in transition_probs.items():
        for dst, p in t.items():
            if dst in idx:
                M[idx[src], idx[dst]] = p
    size = max(6, 0.38 * n + 2)
    fig, ax = plt.subplots(figsize=(size + 1, size))
    im = ax.imshow(M, cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(n), states, rotation=90, fontsize=7)
    ax.set_yticks(range(n), states, fontsize=7)
    if n <= 16:
        for (i, j), v in np.ndenumerate(M):
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if v > 0.55 else TEXT)
    ax.set_xlabel("Hedef durum (S_j)")
    ax.set_ylabel("Kaynak durum (S_i)")
    ax.set_title(title, color=TEXT)
    fig.colorbar(im, ax=ax, fraction=0.04, label="P(S_j | S_i)")
    _save(fig, save_path)


def plot_parameter_sensitivity(sens: Dict[str, dict], save_path: str) -> None:
    """sens: {dataset: {"window_size": [...], "alphabet_size": [...]}} -> 2x4 panel
    (performans, durum sayısı, geçiş yoğunluğu, unseen oranı)."""
    metrics = [("f1", "F1 (test)"), ("states", "Durum sayısı"),
               ("density", "Geçiş yoğunluğu (gözlenen / |S|²)"), ("unseen_rate", "Unseen satır oranı (test)")]
    ds_colors = {"SKAB": "#257de0", "BATADAL": "#f47230"}
    fig, axes = plt.subplots(2, len(metrics), figsize=(17, 7))
    for row, param in enumerate(["window_size", "alphabet_size"]):
        for col, (key, label) in enumerate(metrics):
            ax = axes[row, col]
            for ds, d in sens.items():
                rs = d[param]
                xs = [r[param] for r in rs]
                m = np.array([r[f"{key}_mean"] for r in rs])
                s = np.array([r[f"{key}_std"] for r in rs])
                c = ds_colors.get(ds, "#6a4ce2")
                ax.plot(xs, m, marker="o", ms=6, lw=2, color=c, label=ds)
                ax.fill_between(xs, np.maximum(m - s, 0), m + s, color=c, alpha=0.15, lw=0)  # metrikler >= 0
            fixed = "alphabet_size" if param == "window_size" else "window_size"
            fv = next(iter(sens.values()))["fixed"][fixed]
            ax.set_xlabel(f"{param} ({fixed}={fv} sabit)")
            ax.set_ylabel(label)
            ax.set_xticks(xs)
            if key == "f1":
                ax.set_ylim(0, 1)
            if row == 0 and col == 0:
                ax.legend()
    fig.suptitle("Otomata parametre duyarlılığı (ortalama ± std)", color=TEXT)
    fig.tight_layout()
    _save(fig, save_path)


def plot_model_comparison(summary: Dict[str, Dict[str, dict]], title: str, save_path: str,
                          scenarios: Sequence[str] = ("original", "noise", "unseen"),
                          baseline: Optional[float] = None) -> None:
    """summary[model][scenario] = {"mean":..,"std":..}; gruplu bar (model renk, senaryo desen)."""
    models = list(summary.keys())
    x = np.arange(len(models))
    width = 0.8 / len(scenarios)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for k, sc in enumerate(scenarios):
        means = [summary[m].get(sc, {}).get("mean", np.nan) for m in models]
        stds = [summary[m].get(sc, {}).get("std", 0) for m in models]
        bars = ax.bar(x + (k - (len(scenarios) - 1) / 2) * width, means, width * 0.92, yerr=stds, capsize=3,
                      color=[_color(m) for m in models], hatch=SCENARIO_HATCH.get(sc, ""), edgecolor="white",
                      linewidth=0.8, error_kw={"elinewidth": 0.8, "ecolor": TEXT2})
        for b, v in zip(bars, means):
            if not np.isnan(v):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", fontsize=7, color=TEXT)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    handles = [Patch(facecolor="#cccccc", hatch=SCENARIO_HATCH[s], edgecolor="white", label=s) for s in scenarios]
    if baseline is not None:
        ax.axhline(baseline, ls="--", lw=1, color=TEXT2)
        handles.append(Line2D([0], [0], ls="--", lw=1, color=TEXT2,
                              label=f"hepsine 'anomali' diyen taban F1 = {baseline:.2f}"))
    # lejant grafiğin altında: çubuklar ve değer etiketleriyle çakışmaz
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(handles),
              frameon=False, fontsize=8)
    ax.set_xticks(x, models)
    ax.set_ylabel("F1 (anomali sınıfı)")
    ax.set_ylim(0, 1.1)
    ax.set_title(title, color=TEXT)
    _save(fig, save_path)


def plot_noise_robustness(levels: List[float], curves: Dict[str, Dict[str, np.ndarray]], title: str,
                          save_path: str) -> None:
    """curves[model] = {"mean": arr, "std": arr}"""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, c in curves.items():
        m, s = np.asarray(c["mean"]), np.asarray(c["std"])
        ax.plot(levels, m, marker="o", ms=6, lw=2, color=_color(name), label=name)
        ax.fill_between(levels, m - s, m + s, color=_color(name), alpha=0.12, lw=0)
        ax.text(levels[-1] + 0.02, m[-1], name, fontsize=8, color=TEXT, va="center")
    ax.set_xlabel("Gauss gürültü std (standartlaştırılmış özellik uzayı)")
    ax.set_ylabel("F1 (test)")
    ax.set_ylim(0, 1)
    ax.set_xlim(levels[0] - 0.03, levels[-1] + 0.2)
    ax.legend(loc="lower left")
    ax.set_title(title, color=TEXT)
    _save(fig, save_path)


def plot_timeline(signal: np.ndarray, y_true: np.ndarray, automata_prob: np.ndarray, threshold: float,
                  dl_proba: Optional[Dict[str, np.ndarray]], title: str, save_path: str, x=None) -> None:
    """Üç panel: PC1 + gerçek anomali bölgeleri; otomata path probability (log); DL olasılıkları."""
    x = np.arange(len(signal)) if x is None else x
    n_panels = 3 if dl_proba else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 2.4 * n_panels), sharex=True)

    def shade(ax):
        on = np.asarray(y_true).astype(bool)
        edges = np.diff(np.concatenate([[0], on.astype(int), [0]]))
        for a, b in zip(np.where(edges == 1)[0], np.where(edges == -1)[0]):
            ax.axvspan(x[a], x[min(b, len(x) - 1)], color="#ec4647", alpha=0.12, lw=0)

    axes[0].plot(x, signal, lw=0.8, color=TEXT2)
    shade(axes[0])
    axes[0].set_ylabel("PC1 (z)")
    axes[0].set_title(title + "  (kırmızı bölge: gerçek anomali)", color=TEXT)
    axes[1].semilogy(x, np.clip(automata_prob, 1e-12, 1), lw=1, color=_color("Automata"), label="Automata")
    axes[1].axhline(threshold, ls="--", lw=1, color=TEXT2)
    axes[1].text(x[0], threshold, f" eşik={threshold:.1e}", fontsize=7, color=TEXT2, va="bottom")
    shade(axes[1])
    axes[1].set_ylabel("Path probability")
    if dl_proba:
        for name, p in dl_proba.items():
            axes[2].plot(x, p, lw=1, color=_color(name), label=name)
        shade(axes[2])
        axes[2].set_ylabel("P(anomali)")
        axes[2].set_ylim(0, 1)
        axes[2].legend(loc="upper left", ncol=3)
    fig.tight_layout()
    _save(fig, save_path)
