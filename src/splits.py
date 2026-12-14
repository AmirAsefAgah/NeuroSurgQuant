"""Group-disjoint train/val and K-fold dataset splitting by case_id or surgeon_id."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def make_group_disjoint_split(
    metadata_df: pd.DataFrame,
    group_col: str = "case_id",
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split records so each group in `group_col` appears in only one split."""
    if group_col not in metadata_df.columns:
        raise ValueError(f"Column '{group_col}' not found in metadata DataFrame.")

    if metadata_df[group_col].isna().any():
        raise ValueError(f"Group column '{group_col}' contains missing identifiers.")
    unique_groups = np.array(sorted(metadata_df[group_col].unique()))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct groups to perform a disjoint split.")

    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)

    if not 0 < val_fraction < 1:
        raise ValueError("Validation fraction must be between zero and one.")
    n_val = min(len(shuffled) - 1, max(1, int(round(len(shuffled) * val_fraction))))
    val_groups = set(shuffled[:n_val].tolist())
    train_groups = set(shuffled[n_val:].tolist())

    assert train_groups.isdisjoint(val_groups), "Data leakage detected between train and val groups!"

    train_df = metadata_df[metadata_df[group_col].isin(train_groups)].reset_index(drop=True)
    val_df = metadata_df[metadata_df[group_col].isin(val_groups)].reset_index(drop=True)
    return train_df, val_df


def make_group_disjoint_kfolds(
    metadata_df: pd.DataFrame,
    group_col: str = "case_id",
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
    """Create K group-disjoint (train_df, val_df) folds for cross-validation (e.g. PitVis/MACS/OSATS)."""
    if group_col not in metadata_df.columns:
        raise ValueError(f"Column '{group_col}' not found in metadata DataFrame.")

    if metadata_df[group_col].isna().any():
        raise ValueError(f"Group column '{group_col}' contains missing identifiers.")
    unique_groups = np.array(sorted(metadata_df[group_col].unique()))
    if n_splits < 2:
        raise ValueError("At least two folds are required.")
    if len(unique_groups) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct '{group_col}' groups, found {len(unique_groups)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)
    fold_groups = np.array_split(shuffled, n_splits)

    folds: List[Tuple[pd.DataFrame, pd.DataFrame]] = []
    for k in range(n_splits):
        val_g = set(fold_groups[k].tolist())
        train_g = set(shuffled.tolist()) - val_g
        assert train_g.isdisjoint(val_g), "Data leakage detected in K-fold split!"
        train_df = metadata_df[metadata_df[group_col].isin(train_g)].reset_index(drop=True)
        val_df = metadata_df[metadata_df[group_col].isin(val_g)].reset_index(drop=True)
        folds.append((train_df, val_df))
    return folds
