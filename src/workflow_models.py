"""Offline temporal model prototypes, smoothing and workflow metrics."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def _collapse_segments(labels: Sequence[int]) -> List[Tuple[int, int, int]]:
    """Collapse frame-level class sequence into list of (label, start_idx, end_idx_exclusive)."""
    if len(labels) == 0:
        return []
    segs: List[Tuple[int, int, int]] = []
    cur = int(labels[0])
    start = 0
    for i in range(1, len(labels)):
        lbl = int(labels[i])
        if lbl != cur:
            segs.append((cur, start, i))
            cur = lbl
            start = i
    segs.append((cur, start, len(labels)))
    return segs


def threshold_smoothing_filter(
    probs: np.ndarray,
    min_duration_frames: int = 5,
    conf_thresh: float = 0.0,
) -> np.ndarray:
    """Threshold Smoothing Filter (TSF) to suppress short over-segmentation flickers."""
    if probs.ndim != 2 or len(probs) == 0:
        return np.zeros(0, dtype=np.int64)

    preds = np.argmax(probs, axis=1).astype(np.int64)
    if conf_thresh > 0.0:
        max_p = np.max(probs, axis=1)
        for t in range(1, len(preds)):
            if max_p[t] < conf_thresh:
                preds[t] = preds[t - 1]

               # Iteratively absorb segments shorter than min_duration_frames
    changed = True
    while changed:
        changed = False
        segs = _collapse_segments(preds)
        if len(segs) <= 1:
            break
        for idx, (_, s, e) in enumerate(segs):
            if (e - s) < min_duration_frames:
                if idx == 0:
                    fill_lbl = segs[1][0]
                elif idx == len(segs) - 1:
                    fill_lbl = segs[idx - 1][0]
                else:
                    left_lbl = segs[idx - 1][0]
                    right_lbl = segs[idx + 1][0]
                    p_left = float(probs[s:e, left_lbl].mean())
                    p_right = float(probs[s:e, right_lbl].mean())
                    fill_lbl = left_lbl if p_left >= p_right else right_lbl
                preds[s:e] = fill_lbl
                changed = True
                break
    return preds


def harmonic_smoothing_filter(
    probs: np.ndarray,
    window_size: int = 11,
    eps: float = 1e-6,
    min_duration_frames: int = 3,
) -> np.ndarray:
    """Harmonic Smoothing Filter (TSF) over sliding temporal probability windows."""
    if probs.ndim != 2 or len(probs) == 0:
        return np.zeros(0, dtype=np.int64)
    num_samples = len(probs)
    w = max(1, int(window_size))
    if w % 2 == 0:
        w += 1
    half = w // 2
    p_safe = np.clip(probs.astype(np.float64), eps, 1.0)
    inv_p = 1.0 / p_safe

    smoothed = np.zeros_like(p_safe)
    for t in range(num_samples):
        lo = max(0, t - half)
        hi = min(num_samples, t + half + 1)
        smoothed[t] = (hi - lo) / np.sum(inv_p[lo:hi], axis=0)
    smoothed = smoothed / np.maximum(smoothed.sum(axis=1, keepdims=True), eps)

    if min_duration_frames > 1:
        return threshold_smoothing_filter(smoothed, min_duration_frames=min_duration_frames)
    return np.argmax(smoothed, axis=1).astype(np.int64)


def macro_f1_score(y_true: Sequence[int], y_pred: Sequence[int], num_classes: Optional[int] = None) -> float:
    """Compute Macro-F1 across all classes present in `y_true` (or 0..num_classes-1)."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    classes = list(range(num_classes)) if num_classes is not None else sorted(set(yt.tolist()) | set(yp.tolist()))
    f1s: List[float] = []
    for c in classes:
        tp = int(np.sum((yt == c) & (yp == c)))
        fp = int(np.sum((yt != c) & (yp == c)))
        fn = int(np.sum((yt == c) & (yp != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s)) if f1s else 0.0


def segmental_edit_score(y_true: Sequence[int], y_pred: Sequence[int], norm: bool = True) -> float:
    """Compute segmental Edit Score (0..100 if norm=True) via Levenshtein distance on collapsed segments."""
    gt_seq = [s[0] for s in _collapse_segments(y_true)]
    pr_seq = [s[0] for s in _collapse_segments(y_pred)]
    m, n = len(pr_seq), len(gt_seq)
    if m == 0 and n == 0:
        return 100.0 if norm else 0.0

    dp = np.zeros((m + 1, n + 1), dtype=np.int64)
    for i in range(m + 1):
        dp[i, 0] = i
    for j in range(n + 1):
        dp[0, j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if pr_seq[i - 1] == gt_seq[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)

    dist = float(dp[m, n])
    if norm:
        return float((1.0 - dist / max(m, n)) * 100.0)
    return dist


def segmental_f1_at_k(y_true: Sequence[int], y_pred: Sequence[int], overlap: float = 0.25) -> float:
    """Compute segmental F1@k (e.g., F1@10, F1@25, F1@50) standard in MS-TCN++ benchmarks."""
    gt_segs = _collapse_segments(y_true)
    pr_segs = _collapse_segments(y_pred)
    if not gt_segs and not pr_segs:
        return 100.0
    if not gt_segs or not pr_segs:
        return 0.0

    matched_gt = np.zeros(len(gt_segs), dtype=bool)
    tp = 0
    for p_lbl, ps, pe in pr_segs:
        best_iou = 0.0
        best_j = -1
        for j, (g_lbl, gs, ge) in enumerate(gt_segs):
            if matched_gt[j] or g_lbl != p_lbl:
                continue
            inter = max(0, min(pe, ge) - max(ps, gs))
            union = max(pe, ge) - min(ps, gs)
            iou = inter / max(union, 1)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= overlap and best_j >= 0:
            matched_gt[best_j] = True
            tp += 1

    fp = len(pr_segs) - tp
    fn = len(gt_segs) - tp
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return float(f1 * 100.0)


def evaluate_workflow_predictions(
    y_true: Sequence[int],
    probs: np.ndarray,
    num_classes: Optional[int] = None,
    tsf_mode: str = "harmonic",
    tsf_window: int = 11,
    min_duration_frames: int = 5,
) -> Dict[str, float]:
    """Evaluate raw vs. TSF-smoothed workflow predictions (Macro-F1, Edit-Score, F1@10/25/50)."""
    raw_pred = np.argmax(probs, axis=1)
    if tsf_mode == "harmonic":
        tsf_pred = harmonic_smoothing_filter(
            probs, window_size=tsf_window, min_duration_frames=min_duration_frames
        )
    elif tsf_mode == "threshold":
        tsf_pred = threshold_smoothing_filter(probs, min_duration_frames=min_duration_frames)
    else:
        tsf_pred = raw_pred

    return {
        "raw_macro_f1": macro_f1_score(y_true, raw_pred, num_classes=num_classes),
        "raw_edit_score": segmental_edit_score(y_true, raw_pred),
        "raw_f1_25": segmental_f1_at_k(y_true, raw_pred, overlap=0.25),
        "tsf_macro_f1": macro_f1_score(y_true, tsf_pred, num_classes=num_classes),
        "tsf_edit_score": segmental_edit_score(y_true, tsf_pred),
        "tsf_f1_10": segmental_f1_at_k(y_true, tsf_pred, overlap=0.10),
        "tsf_f1_25": segmental_f1_at_k(y_true, tsf_pred, overlap=0.25),
        "tsf_f1_50": segmental_f1_at_k(y_true, tsf_pred, overlap=0.50),
    }


def _require_torch():
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        return torch, nn, F
    except ImportError as exc:
        raise ImportError(
            "Workflow neural architectures require PyTorch (`pip install torch`). "
            "TSF filters and workflow evaluation metrics work without PyTorch."
        ) from exc


def build_workflow_model(
    arch: str,
    input_dim: int,
    num_steps: int,
    num_instruments: int,
    hidden_dim: int = 128,
    num_layers: int = 6,
    num_stages: int = 3,
    dropout: float = 0.25,
    condition_on_instruments: bool = True,
):
    """Instantiate one of the benchmark multi-task workflow models."""
    torch, nn, F = _require_torch()

    class InstrumentConditionedFusion(nn.Module):
        """Gated cross-feature conditioning of step representations on predicted instrument probs."""

        def __init__(self, feat_dim: int, n_inst: int) -> None:
            super().__init__()
            self.inst_proj = nn.Linear(n_inst, feat_dim)
            self.gate = nn.Sequential(nn.Linear(feat_dim * 2, feat_dim), nn.Sigmoid())
            self.norm = nn.LayerNorm(feat_dim)

        def forward(self, h: torch.Tensor, inst_probs: torch.Tensor) -> torch.Tensor:
            # h: (B, T, D), inst_probs: (B, T, num_inst)
            e_inst = self.inst_proj(inst_probs)
            g = self.gate(torch.cat([h, e_inst], dim=-1))
            return self.norm(h + g * e_inst)

    class DualDilatedResidualLayer(nn.Module):
        def __init__(self, dilation: int, channels: int, dropout_p: float) -> None:
            super().__init__()
            self.conv_dilated_1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
            self.conv_dilated_2 = nn.Conv1d(channels, channels, 3, padding=max(1, dilation // 2), dilation=max(1, dilation // 2))
            self.conv_1x1 = nn.Conv1d(channels * 2, channels, 1)
            self.drop = nn.Dropout(dropout_p)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out1 = F.relu(self.conv_dilated_1(x))
            out2 = F.relu(self.conv_dilated_2(x))
            out = self.conv_1x1(torch.cat([out1, out2], dim=1))
            return x + self.drop(out)

    class MultiStageTemporalConv(nn.Module):
        """Multi-stage temporal convolutions with an optional instrument conditioning branch."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Conv1d(input_dim, hidden_dim, 1)
            self.stage1 = nn.ModuleList(
                [DualDilatedResidualLayer(2**i, hidden_dim, dropout) for i in range(num_layers)]
            )
            self.inst_head = nn.Conv1d(hidden_dim, num_instruments, 1)
            self.cond = InstrumentConditionedFusion(hidden_dim, num_instruments) if condition_on_instruments else None
            self.step_head_s1 = nn.Conv1d(hidden_dim, num_steps, 1)

            self.refinement_stages = nn.ModuleList()
            for _ in range(max(num_stages - 1, 0)):
                stage_in = num_steps + (num_instruments if condition_on_instruments else 0)
                self.refinement_stages.append(
                    nn.ModuleDict(
                        {
                            "in_conv": nn.Conv1d(stage_in, hidden_dim, 1),
                            "layers": nn.ModuleList(
                                [DualDilatedResidualLayer(2**i, hidden_dim, dropout) for i in range(num_layers)]
                            ),
                            "out_conv": nn.Conv1d(hidden_dim, num_steps, 1),
                        }
                    )
                )

        def forward(self, x: torch.Tensor):
            # x: (B, T, F)
            h = self.in_proj(x.transpose(1, 2))             # (B, D, T)
            for layer in self.stage1:
                h = layer(h)
            inst_logits = self.inst_head(h).transpose(1, 2)             # (B, T, I)
            inst_probs = torch.sigmoid(inst_logits)

            h_t = h.transpose(1, 2)
            if self.cond is not None:
                h_t = self.cond(h_t, inst_probs)
            step_logits = self.step_head_s1(h_t.transpose(1, 2))             # (B, S, T)
            stage_outputs = [step_logits.transpose(1, 2)]

            for st in self.refinement_stages:
                p_step = F.softmax(step_logits, dim=1)
                st_in = torch.cat([p_step, inst_probs.transpose(1, 2)], dim=1) if condition_on_instruments else p_step
                r = st["in_conv"](st_in)
                for layer in st["layers"]:
                    r = layer(r)
                step_logits = st["out_conv"](r)
                stage_outputs.append(step_logits.transpose(1, 2))

            return {
                "step_logits": stage_outputs[-1],
                "stage_step_logits": stage_outputs,
                "instrument_logits": inst_logits,
            }

    class DiagonalStateSpaceBlock(nn.Module):
        """Input-dependent diagonal state-space recurrence."""

        def __init__(self, d_model: int, dropout_p: float) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(d_model)
            self.in_proj = nn.Linear(d_model, d_model * 2)
            self.delta_proj = nn.Linear(d_model, d_model)
            self.log_A = nn.Parameter(torch.linspace(-3.0, -0.3, d_model))
            self.B_proj = nn.Linear(d_model, d_model)
            self.C_proj = nn.Linear(d_model, d_model)
            self.out_proj = nn.Linear(d_model, d_model)
            self.drop = nn.Dropout(dropout_p)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # x: (B, T, D)
            residual = x
            u, gate = self.in_proj(self.norm(x)).chunk(2, dim=-1)
            gate = torch.sigmoid(gate)
            # Softplus enforces a positive time step.
            delta = F.softplus(self.delta_proj(u))
            A = -torch.exp(self.log_A)             # negative decay rates
            decay = torch.exp(delta * A)             # (B, T, D)
            bu = self.B_proj(u) * delta

            # Update the state sequentially over time.
            B, T, D = u.shape
            h = torch.zeros((B, D), device=x.device, dtype=x.dtype)
            ys = []
            for t in range(T):
                h = decay[:, t, :] * h + bu[:, t, :]
                ys.append(h)
            y = torch.stack(ys, dim=1)
            y = self.C_proj(y) * gate
            return residual + self.drop(self.out_proj(y))

    class DiagonalStateSpaceModel(nn.Module):
        """Diagonal state-space model with an auxiliary instrument head."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(input_dim, hidden_dim)
            self.blocks = nn.ModuleList([DiagonalStateSpaceBlock(hidden_dim, dropout) for _ in range(max(2, num_layers // 2))])
            self.inst_head = nn.Linear(hidden_dim, num_instruments)
            self.cond = InstrumentConditionedFusion(hidden_dim, num_instruments) if condition_on_instruments else None
            self.step_head = nn.Linear(hidden_dim, num_steps)

        def forward(self, x: torch.Tensor):
            h = self.in_proj(x)
            for blk in self.blocks:
                h = blk(h)
            inst_logits = self.inst_head(h)
            inst_probs = torch.sigmoid(inst_logits)
            if self.cond is not None:
                h = self.cond(h, inst_probs)
            step_logits = self.step_head(h)
            return {
                "step_logits": step_logits,
                "stage_step_logits": [step_logits],
                "instrument_logits": inst_logits,
            }

    class BidirectionalLSTM(nn.Module):
        """Bidirectional LSTM over pre-extracted feature vectors."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())
            self.lstm = nn.LSTM(
                hidden_dim, hidden_dim // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout
            )
            self.inst_head = nn.Linear(hidden_dim, num_instruments)
            self.cond = InstrumentConditionedFusion(hidden_dim, num_instruments) if condition_on_instruments else None
            self.step_head = nn.Linear(hidden_dim, num_steps)

        def forward(self, x: torch.Tensor):
            h, _ = self.lstm(self.in_proj(x))
            inst_logits = self.inst_head(h)
            inst_probs = torch.sigmoid(inst_logits)
            if self.cond is not None:
                h = self.cond(h, inst_probs)
            step_logits = self.step_head(h)
            return {
                "step_logits": step_logits,
                "stage_step_logits": [step_logits],
                "instrument_logits": inst_logits,
            }

    class TransformerGRU(nn.Module):
        """Transformer encoder followed by a GRU over pre-extracted feature vectors."""

        def __init__(self) -> None:
            super().__init__()
            self.in_proj = nn.Linear(input_dim, hidden_dim)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=max(1, hidden_dim // 32),
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.ar_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
            self.inst_head = nn.Linear(hidden_dim, num_instruments)
            self.cond = InstrumentConditionedFusion(hidden_dim, num_instruments) if condition_on_instruments else None
            self.step_head = nn.Linear(hidden_dim, num_steps)

        def forward(self, x: torch.Tensor):
            h = self.transformer(self.in_proj(x))
            h, _ = self.ar_gru(h)
            inst_logits = self.inst_head(h)
            inst_probs = torch.sigmoid(inst_logits)
            if self.cond is not None:
                h = self.cond(h, inst_probs)
            step_logits = self.step_head(h)
            return {
                "step_logits": step_logits,
                "stage_step_logits": [step_logits],
                "instrument_logits": inst_logits,
            }

    key = arch.lower().strip()
    if key in ("temporal_conv", "mstcn_pp", "ms-tcn++", "mstcn++"):
        return MultiStageTemporalConv()
    if key in ("diagonal_ssm", "liquid_s4", "liquid-s4", "s4"):
        return DiagonalStateSpaceModel()
    if key in ("bilstm", "convnext_lstm", "convnext+lstm"):
        return BidirectionalLSTM()
    if key in ("transformer_gru", "swin_arst", "swin+arst"):
        return TransformerGRU()
    raise ValueError(f"Unknown workflow architecture: {arch}")
