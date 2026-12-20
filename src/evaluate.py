"""Accuracy, macro-F1, dan weighted-F1 untuk skema 3-way dan 2-way."""
import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from .data import LABEL_3, ke_2way


def metrik(asli, prediksi):
    hasil = {}
    for skema, y, p, label in [("3-way", list(asli), list(prediksi), LABEL_3),
                               ("2-way", ke_2way(asli), ke_2way(prediksi), ["correct", "incorrect"])]:
        hasil[skema] = {"accuracy": accuracy_score(y, p),
                        "macro_f1": f1_score(y, p, labels=label, average="macro", zero_division=0),
                        "weighted_f1": f1_score(y, p, labels=label, average="weighted", zero_division=0)}
    return hasil


def ci_selisih(asli, a, b, ulang=1000, seed=42):
    """Interval kepercayaan 95% untuk selisih macro-F1 3-way (a - b) dengan bootstrap berpasangan."""
    asli, a, b = map(np.asarray, (asli, a, b))
    rng = np.random.default_rng(seed)
    f1 = lambda p, i: f1_score(asli[i], p[i], labels=LABEL_3, average="macro", zero_division=0)
    selisih = [f1(a, i) - f1(b, i) for i in rng.integers(0, len(asli), (ulang, len(asli)))]
    return np.percentile(selisih, [2.5, 97.5])
