"""Classification metrics, ROC curve computation, and permutation feature importance."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class EvalMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    tp: int
    fp: int
    tn: int
    fn: int


def compute_roc_curve(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[list[float], list[float], float]:
    order = np.argsort(-y_prob)
    y_sorted = y_true[order]
    pos_total = max(1, int((y_true == 1).sum()))
    neg_total = max(1, int((y_true == 0).sum()))

    tpr_list = [0.0]
    fpr_list = [0.0]
    tp = 0
    fp = 0
    for val in y_sorted:
        if val == 1:
            tp += 1
        else:
            fp += 1
        tpr_list.append(tp / pos_total)
        fpr_list.append(fp / neg_total)

    auc = float(np.trapezoid(tpr_list, fpr_list)) if hasattr(np, "trapezoid") else float(np.trapz(tpr_list, fpr_list))
    return fpr_list, tpr_list, round(auc, 4)


def evaluate_predictions(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> EvalMetrics:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    _, _, auc = compute_roc_curve(y_true, y_prob)

    return EvalMetrics(
        accuracy=round(acc, 4),
        precision=round(prec, 4),
        recall=round(rec, 4),
        f1=round(f1, 4),
        roc_auc=auc,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
    )


def permutation_importance(
    predict_proba_fn,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_repeats: int = 5,
    seed: int = 42,
) -> list[tuple[str, float]]:
    rng = np.random.default_rng(seed)
    base_auc = evaluate_predictions(y, predict_proba_fn(X)).roc_auc
    importances: list[tuple[str, float]] = []

    for j, name in enumerate(feature_names):
        drops: list[float] = []
        X_perm = X.copy()
        for _ in range(n_repeats):
            X_perm[:, j] = rng.permutation(X[:, j])
            perm_auc = evaluate_predictions(y, predict_proba_fn(X_perm)).roc_auc
            drops.append(max(0.0, base_auc - perm_auc))
            X_perm[:, j] = X[:, j]
        importances.append((name, round(float(np.mean(drops)), 4)))

    importances.sort(key=lambda item: -item[1])
    return importances
