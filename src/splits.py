"""Leakage-free procedure-level and surgeon-level dataset splitting utilities."""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def make_group_disjoint_split(
    metadata_df: pd.DataFrame,
    group_col: str = "case_id",
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split surgical records strictly by `case_id` or `surgeon_id` so no frames or windows
    from the same surgery (or surgeon, when testing skill generalization) leak across splits.
    """
    if group_col not in metadata_df.columns:
        raise ValueError(f"Column '{group_col}' not found in metadata DataFrame.")

    unique_groups = np.array(sorted(metadata_df[group_col].unique()))
    if len(unique_groups) < 2:
        raise ValueError("Need at least 2 distinct groups to perform a disjoint split.")

    rng = np.random.default_rng(seed)
    shuffled = unique_groups.copy()
    rng.shuffle(shuffled)

    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    val_groups = set(shuffled[:n_val].tolist())
    train_groups = set(shuffled[n_val:].tolist())

    assert train_groups.isdisjoint(val_groups), "Data leakage detected between train and val groups!"

    train_df = metadata_df[metadata_df[group_col].isin(train_groups)].reset_index(drop=True)
    val_df = metadata_df[metadata_df[group_col].isin(val_groups)].reset_index(drop=True)
    return train_df, val_df
