"""Train and evaluate offline temporal model prototypes on synthetic feature sequences."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.splits import make_group_disjoint_kfolds
from src.workflow_models import build_workflow_model, evaluate_workflow_predictions


def _make_synthetic_pitvis_sequences(
    n_videos: int = 10,
    seq_len: int = 180,
    feat_dim: int = 32,
    num_steps: int = 6,
    num_instruments: int = 4,
    seed: int = 42,
) -> List[Dict]:
    """Generate synthetic feature sequences with known temporal labels."""
    rng = np.random.default_rng(seed)
    step_prototypes = rng.normal(0, 1.2, size=(num_steps, feat_dim))
    inst_by_step = np.zeros((num_steps, num_instruments), dtype=np.float32)
    for s in range(num_steps):
        inst_by_step[s, s % num_instruments] = 1.0
        inst_by_step[s, (s + 1) % num_instruments] = 0.6

    videos = []
    for vid in range(n_videos):
        steps = np.zeros(seq_len, dtype=np.int64)
        seg_bounds = np.linspace(0, seq_len, num_steps + 1, dtype=int)
        for s in range(num_steps):
            steps[seg_bounds[s] : seg_bounds[s + 1]] = s
        feats = step_prototypes[steps] + rng.normal(0, 0.9, size=(seq_len, feat_dim))
        insts = (rng.random((seq_len, num_instruments)) < inst_by_step[steps]).astype(np.float32)
        videos.append(
            {
                "case_id": f"case_{vid:02d}",
                "surgeon_id": f"surg_{vid % 5}",
                "features": feats.astype(np.float32),
                "steps": steps,
                "instruments": insts,
            }
        )
    return videos


def run_workflow_benchmark(
    videos: List[Dict],
    architectures: List[str],
    num_steps: int,
    num_instruments: int,
    epochs: int = 15,
    lr: float = 1e-3,
    n_splits: int = 5,
    tsf_mode: str = "harmonic",
    out_path: Path | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    import torch
    import torch.nn as nn

    if len({v["case_id"] for v in videos}) < 2:
        raise ValueError("The benchmark requires at least two distinct cases.")
    if n_splits < 2 or epochs < 1:
        raise ValueError("Use at least two folds and one training epoch.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    meta_df = pd.DataFrame([{"idx": i, "case_id": v["case_id"], "surgeon_id": v["surgeon_id"]} for i, v in enumerate(videos)])
    folds = make_group_disjoint_kfolds(meta_df, group_col="case_id", n_splits=min(n_splits, meta_df["case_id"].nunique()), seed=seed)
    feat_dim = videos[0]["features"].shape[1]

    results = []
    for arch in architectures:
        for cond in (False, True):
            fold_metrics = []
            for fold_index, (tr_df, va_df) in enumerate(folds):
                torch.manual_seed(seed + fold_index)
                model = build_workflow_model(
                    arch=arch,
                    input_dim=feat_dim,
                    num_steps=num_steps,
                    num_instruments=num_instruments,
                    hidden_dim=64,
                    num_layers=4,
                    num_stages=2,
                    condition_on_instruments=cond,
                ).to(device)
                opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
                ce_loss = nn.CrossEntropyLoss()
                bce_loss = nn.BCEWithLogitsLoss()

                model.train()
                for _ in range(epochs):
                    for idx in tr_df["idx"].tolist():
                        v = videos[idx]
                        x = torch.from_numpy(v["features"]).unsqueeze(0).to(device)
                        y_step = torch.from_numpy(v["steps"]).unsqueeze(0).to(device)
                        y_inst = torch.from_numpy(v["instruments"]).unsqueeze(0).to(device)
                        out = model(x)
                        loss_step = sum(ce_loss(s.transpose(1, 2), y_step) for s in out["stage_step_logits"]) / len(out["stage_step_logits"])
                        loss_inst = bce_loss(out["instrument_logits"], y_inst)
                        # Penalize large jumps in step log-probabilities.
                        log_p = torch.log_softmax(out["step_logits"], dim=-1)
                        tmse = torch.mean(torch.clamp((log_p[:, 1:, :] - log_p[:, :-1, :]) ** 2, max=16.0))
                        loss = loss_step + 0.5 * loss_inst + 0.15 * tmse
                        opt.zero_grad()
                        loss.backward()
                        opt.step()

                model.eval()
                with torch.no_grad():
                    for idx in va_df["idx"].tolist():
                        v = videos[idx]
                        x = torch.from_numpy(v["features"]).unsqueeze(0).to(device)
                        probs = torch.softmax(model(x)["step_logits"][0], dim=-1).cpu().numpy()
                        m = evaluate_workflow_predictions(
                            v["steps"], probs, num_classes=num_steps, tsf_mode=tsf_mode
                        )
                        fold_metrics.append(m)

            agg = {k: float(np.mean([m[k] for m in fold_metrics])) for k in fold_metrics[0]}
            agg["architecture"] = arch
            agg["instrument_conditioned"] = cond
            agg["tsf_mode"] = tsf_mode
            results.append(agg)

    res_df = pd.DataFrame(results)
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        res_df.to_csv(out_path, index=False)
        (out_path.with_suffix(".json")).write_text(json.dumps(results, indent=2))
    return res_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Benchmark multi-task workflow models.")
    parser.add_argument("--synthetic", action="store_true", required=True, help="Run smoke benchmark on synthetic sequences.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tsf", type=str, default="harmonic", choices=["harmonic", "threshold", "none"])
    parser.add_argument("--out", type=Path, default=Path("outputs/workflow_benchmark.csv"))
    args = parser.parse_args()

    try:
        import torch
    except ImportError:
        parser.exit(1, "The synthetic workflow benchmark requires PyTorch.\n")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.out.suffix.lower() != ".csv":
        parser.error("--out must be a .csv path")
    if not torch.cuda.is_available():
        torch.set_num_threads(1)

    df = run_workflow_benchmark(
        _make_synthetic_pitvis_sequences(n_videos=6, seq_len=60, seed=args.seed),
        architectures=["temporal_conv", "diagonal_ssm", "bilstm", "transformer_gru"],
        num_steps=6,
        num_instruments=4,
        n_splits=3,
        epochs=args.epochs,
        tsf_mode=args.tsf,
        out_path=args.out,
        seed=args.seed,
    )
    columns = [
        "architecture", "instrument_conditioned", "raw_macro_f1", "tsf_macro_f1",
        "raw_edit_score", "tsf_edit_score",
    ]
    print("Synthetic workflow smoke benchmark")
    print(df[columns].to_string(index=False))
