"""
Görselleştirme modülü.
- Confusion Matrix
- ROC / Precision-Recall eğrisi
- Automata state diyagramı
- Transition probability heatmap
- Parametre duyarlılık grafikleri
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Dict, List, Optional, Tuple
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Anomali"],
        yticklabels=["Normal", "Anomali"],
    )
    plt.title(title)
    plt.ylabel("Gerçek")
    plt.xlabel("Tahmin")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_roc_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Eğrisi")
    plt.legend(loc="lower right")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_precision_recall_curve(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[str] = None,
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, lw=2, label=model_name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Eğrisi")
    plt.legend()
    plt.tight_layout()
    _save_or_show(save_path)


def plot_automata_state_diagram(
    transition_probs: Dict[str, Dict[str, float]],
    title: str = "Automata State Diagram",
    save_path: Optional[str] = None,
    min_prob: float = 0.05,
) -> None:
    """Otomata durum diyagramı çizer (graphviz yoksa matplotlib fallback)."""
    try:
        import graphviz  # type: ignore

        dot = graphviz.Digraph(comment=title)
        dot.attr(rankdir="LR")
        states = set(transition_probs.keys())
        for targets in transition_probs.values():
            states.update(targets.keys())
        for state in states:
            dot.node(state, state)
        for src, targets in transition_probs.items():
            for dst, prob in targets.items():
                if prob >= min_prob:
                    dot.edge(src, dst, label=f"{prob:.2f}")
        if save_path:
            base, _ = os.path.splitext(save_path)
            dot.render(base, format="png", cleanup=True)
        else:
            dot.view()
        return
    except ImportError:
        pass

    # Matplotlib fallback (basit çizim)
    states = list(transition_probs.keys())
    n = len(states)
    if n == 0:
        return
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {s: (np.cos(a), np.sin(a)) for s, a in zip(states, angles)}

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_title(title)
    ax.set_aspect("equal")
    ax.axis("off")

    for state, (x, y) in pos.items():
        circle = plt.Circle((x, y), 0.1, fill=True, color="steelblue", alpha=0.7)
        ax.add_patch(circle)
        ax.text(x, y, state, ha="center", va="center", fontsize=7, color="white", fontweight="bold")

    for src, targets in transition_probs.items():
        sx, sy = pos.get(src, (0, 0))
        for dst, prob in targets.items():
            if prob < min_prob:
                continue
            dx, dy = pos.get(dst, (0, 0))
            ax.annotate(
                "",
                xy=(dx, dy),
                xytext=(sx, sy),
                arrowprops=dict(arrowstyle="->", color="gray", lw=1.0),
            )
            mx, my = (sx + dx) / 2, (sy + dy) / 2
            ax.text(mx, my, f"{prob:.2f}", fontsize=6, color="darkred")

    plt.tight_layout()
    _save_or_show(save_path)


def plot_transition_heatmap(
    transition_probs: Dict[str, Dict[str, float]],
    title: str = "Transition Probability Heatmap",
    save_path: Optional[str] = None,
) -> None:
    states = sorted(
        set(list(transition_probs.keys()))
        | set(s for targets in transition_probs.values() for s in targets)
    )
    n = len(states)
    matrix = np.zeros((n, n))
    state_idx = {s: i for i, s in enumerate(states)}
    for src, targets in transition_probs.items():
        for dst, prob in targets.items():
            matrix[state_idx[src]][state_idx[dst]] = prob

    plt.figure(figsize=(max(8, n), max(6, n)))
    sns.heatmap(
        matrix,
        xticklabels=states,
        yticklabels=states,
        cmap="YlOrRd",
        annot=n <= 15,
        fmt=".2f",
        linewidths=0.3,
    )
    plt.title(title)
    plt.xlabel("Hedef Durum")
    plt.ylabel("Kaynak Durum")
    plt.tight_layout()
    _save_or_show(save_path)


def plot_parameter_sensitivity(
    results: Dict[str, List[float]],
    param_values: List[int],
    param_name: str,
    metric_name: str = "F1-score",
    save_path: Optional[str] = None,
) -> None:
    """Parametre duyarlılık grafiği (window_size veya alphabet_size)."""
    plt.figure(figsize=(8, 5))
    for dataset_name, scores in results.items():
        plt.plot(param_values, scores, marker="o", label=dataset_name)
    plt.xlabel(param_name)
    plt.ylabel(metric_name)
    plt.title(f"Parametre Duyarlılığı – {param_name}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    _save_or_show(save_path)


def plot_model_comparison(
    results: Dict[str, Dict[str, float]],
    metric: str = "f1",
    title: str = "Model Karşılaştırması",
    save_path: Optional[str] = None,
) -> None:
    """Tüm modellerin belirtilen metrik üzerinde bar grafiği."""
    models = list(results.keys())
    means = [results[m].get("mean", 0) for m in models]
    stds = [results[m].get("std", 0) for m in models]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(models, means, yerr=stds, capsize=5, color="steelblue", alpha=0.8)
    plt.ylabel(metric.upper())
    plt.title(title)
    plt.ylim(0, 1.05)
    for bar, mean in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.01,
            f"{mean:.3f}",
            ha="center",
            fontsize=9,
        )
    plt.tight_layout()
    _save_or_show(save_path)


def _save_or_show(save_path: Optional[str]) -> None:
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
