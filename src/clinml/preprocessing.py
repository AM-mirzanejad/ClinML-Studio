"""Tabular preprocessing, stratified K-fold splitting, and feature encoding."""

from __future__ import annotations

import numpy as np
import pandas as pd


def prepare_features(df: pd.DataFrame, target_col: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    y_raw = df[target_col].to_numpy()
    unique_vals = sorted(pd.unique(y_raw).tolist())
    if len(unique_vals) != 2:
        raise ValueError(f"Binary classification requires 2 target classes, found {len(unique_vals)}.")
    y = (y_raw == unique_vals[-1]).astype(np.int64)

    feat_df = df.drop(columns=[target_col]).copy()
    for col in feat_df.columns:
        if pd.api.types.is_numeric_dtype(feat_df[col]):
            median_val = feat_df[col].median()
            feat_df[col] = feat_df[col].fillna(0.0 if pd.isna(median_val) else float(median_val))
        else:
            mode_series = feat_df[col].mode()
            fill_val = mode_series.iloc[0] if not mode_series.empty else "missing"
            feat_df[col] = feat_df[col].fillna(fill_val).astype(str)

    encoded = pd.get_dummies(feat_df, drop_first=False, dtype=float)
    feature_names = [str(c) for c in encoded.columns]
    X = encoded.to_numpy(dtype=np.float64)
    return X, y, feature_names


def standardize_fit_transform(X_train: np.ndarray, X_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std < 1e-8] = 1.0
    return (X_train - mean) / std, (X_test - mean) / std


def stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    rng.shuffle(pos_idx)
    rng.shuffle(neg_idx)

    pos_folds = np.array_split(pos_idx, n_splits)
    neg_folds = np.array_split(neg_idx, n_splits)

    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_splits):
        val_idx = np.concatenate([pos_folds[k], neg_folds[k]])
        train_idx = np.concatenate(
            [pos_folds[i] for i in range(n_splits) if i != k]
            + [neg_folds[i] for i in range(n_splits) if i != k]
        )
        splits.append((train_idx, val_idx))
    return splits
