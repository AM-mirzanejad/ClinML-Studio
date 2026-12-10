"""End-to-end Stratified K-Fold benchmark & permutation explainability runner."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from .metrics import EvalMetrics, compute_roc_curve, evaluate_predictions, permutation_importance
from .models import get_candidate_models
from .preprocessing import prepare_features, standardize_fit_transform, stratified_kfold_indices


@dataclass
class ModelBenchmarkResult:
    name: str
    metrics: EvalMetrics
    oof_probs: list[float] = field(default_factory=list)


@dataclass
class BenchmarkSuiteResult:
    dataset_name: str
    n_samples: int
    n_features: int
    positive_rate: float
    champion_model: str
    results: list[ModelBenchmarkResult]
    feature_importance: list[tuple[str, float]]
    roc_fpr: list[float]
    roc_tpr: list[float]


def run_benchmark(
    df: pd.DataFrame,
    target_col: str,
    dataset_name: str = "custom",
    n_splits: int = 5,
) -> BenchmarkSuiteResult:
    X, y, feature_names = prepare_features(df, target_col)
    splits = stratified_kfold_indices(y, n_splits=n_splits, seed=42)
    models = get_candidate_models()

    results: list[ModelBenchmarkResult] = []
    best_model = None
    best_auc = -1.0
    best_oof = np.zeros(len(y), dtype=np.float64)

    for model in models:
        oof = np.zeros(len(y), dtype=np.float64)
        for tr_idx, va_idx in splits:
            X_tr, X_va = standardize_fit_transform(X[tr_idx], X[va_idx])
            model.fit(X_tr, y[tr_idx])
            oof[va_idx] = model.predict_proba(X_va)

        metrics = evaluate_predictions(y, oof)
        results.append(ModelBenchmarkResult(name=model.name, metrics=metrics, oof_probs=oof.round(4).tolist()))
        if metrics.roc_auc > best_auc:
            best_auc = metrics.roc_auc
            best_model = model
            best_oof = oof

    results.sort(key=lambda r: (-r.metrics.roc_auc, -r.metrics.f1))
    fpr, tpr, _ = compute_roc_curve(y, best_oof)

    # Fit champion on standardized full data for permutation feature importance
    X_std, _ = standardize_fit_transform(X, X)
    best_model.fit(X_std, y)
    feat_imp = permutation_importance(best_model.predict_proba, X_std, y, feature_names, n_repeats=5)

    return BenchmarkSuiteResult(
        dataset_name=dataset_name,
        n_samples=len(y),
        n_features=len(feature_names),
        positive_rate=round(float(y.mean()), 4),
        champion_model=results[0].name,
        results=results,
        feature_importance=feat_imp[:10],
        roc_fpr=[round(v, 4) for v in fpr],
        roc_tpr=[round(v, 4) for v in tpr],
    )
