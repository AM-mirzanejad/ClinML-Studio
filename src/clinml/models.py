"""Pure-NumPy tabular classifiers + optional scikit-learn model integration."""

from __future__ import annotations

import numpy as np


class LogisticRegressionL2:
    name = "Logistic Regression (L2)"

    def __init__(self, lr: float = 0.15, epochs: int = 350, l2: float = 0.01) -> None:
        self.lr = lr
        self.epochs = epochs
        self.l2 = l2
        self.w: np.ndarray | None = None
        self.b: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionL2":
        n, d = X.shape
        self.w = np.zeros(d, dtype=np.float64)
        self.b = 0.0
        for _ in range(self.epochs):
            z = np.clip(X @ self.w + self.b, -30, 30)
            p = 1.0 / (1.0 + np.exp(-z))
            err = p - y
            grad_w = (X.T @ err) / n + self.l2 * self.w
            grad_b = float(np.mean(err))
            self.w -= self.lr * grad_w
            self.b -= self.lr * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        z = np.clip(X @ self.w + self.b, -30, 30)
        return 1.0 / (1.0 + np.exp(-z))


class GaussianNaiveBayes:
    name = "Gaussian Naive Bayes"

    def __init__(self) -> None:
        self.means: np.ndarray | None = None
        self.vars: np.ndarray | None = None
        self.priors: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        self.means = np.vstack([X[y == 0].mean(axis=0), X[y == 1].mean(axis=0)])
        self.vars = np.vstack([X[y == 0].var(axis=0) + 1e-4, X[y == 1].var(axis=0) + 1e-4])
        p1 = max(1e-4, min(1 - 1e-4, float(y.mean())))
        self.priors = np.array([1.0 - p1, p1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        log_probs = []
        for c in (0, 1):
            lp = np.log(self.priors[c]) - 0.5 * np.sum(
                np.log(2 * np.pi * self.vars[c]) + ((X - self.means[c]) ** 2) / self.vars[c],
                axis=1,
            )
            log_probs.append(lp)
        stacked = np.vstack(log_probs).T
        stacked -= stacked.max(axis=1, keepdims=True)
        probs = np.exp(stacked)
        probs /= probs.sum(axis=1, keepdims=True)
        return probs[:, 1]


class BaggedDecisionStumps:
    name = "Bagged Stump Ensemble"

    def __init__(self, n_estimators: int = 35, seed: int = 42) -> None:
        self.n_estimators = n_estimators
        self.seed = seed
        self.stumps: list[tuple[int, float, float, float]] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaggedDecisionStumps":
        rng = np.random.default_rng(self.seed)
        n, d = X.shape
        self.stumps = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            Xb, yb = X[idx], y[idx]
            best = (0, 0.0, 0.5, 0.5, 1e9)
            feat_candidates = rng.choice(d, size=min(d, max(2, int(np.sqrt(d)) + 1)), replace=False)
            for j in feat_candidates:
                col = Xb[:, j]
                for thr in np.quantile(col, [0.25, 0.5, 0.75]):
                    left = yb[col <= thr]
                    right = yb[col > thr]
                    if len(left) == 0 or len(right) == 0:
                        continue
                    pl = float(left.mean())
                    pr = float(right.mean())
                    gini = len(left) * pl * (1 - pl) + len(right) * pr * (1 - pr)
                    if gini < best[4]:
                        best = (int(j), float(thr), pl, pr, float(gini))
            self.stumps.append(best[:4])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        preds = np.zeros(len(X), dtype=np.float64)
        for j, thr, pl, pr in self.stumps:
            preds += np.where(X[:, j] <= thr, pl, pr)
        return preds / max(1, len(self.stumps))


class WeightedKNN:
    name = "Distance-Weighted KNN (k=7)"

    def __init__(self, k: int = 7) -> None:
        self.k = k
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "WeightedKNN":
        self.X_train = X
        self.y_train = y
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        dists = np.sqrt(((X[:, None, :] - self.X_train[None, :, :]) ** 2).sum(axis=2))
        k_eff = min(self.k, len(self.X_train))
        nn_idx = np.argpartition(dists, k_eff - 1, axis=1)[:, :k_eff]
        nn_dists = np.take_along_axis(dists, nn_idx, axis=1) + 1e-4
        weights = 1.0 / nn_dists
        nn_labels = self.y_train[nn_idx]
        return (weights * nn_labels).sum(axis=1) / weights.sum(axis=1)


def get_candidate_models() -> list[object]:
    models: list[object] = [
        LogisticRegressionL2(),
        GaussianNaiveBayes(),
        BaggedDecisionStumps(),
        WeightedKNN(),
    ]
    try:
        from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier  # type: ignore

        class _SkWrap:
            def __init__(self, name: str, est) -> None:
                self.name = name
                self.est = est

            def fit(self, X: np.ndarray, y: np.ndarray):
                self.est.fit(X, y)
                return self

            def predict_proba(self, X: np.ndarray) -> np.ndarray:
                return self.est.predict_proba(X)[:, 1]

        models.append(_SkWrap("Random Forest (sklearn)", RandomForestClassifier(n_estimators=120, random_state=42)))
        models.append(_SkWrap("Gradient Boosting (sklearn)", GradientBoostingClassifier(random_state=42)))
    except ImportError:
        pass
    return models
