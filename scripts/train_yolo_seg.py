"""Fine-tune YOLOv11-seg on NeuroSurgicalTools (2,476 frames) or MISAW-Seg on Colab Pro GPU."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.qc_preprocess import compute_vignette_mask, preprocess_frame
from src.splits import make_group_disjoint_split


def prepare_clahe_dataset(src_images_dir: Path, dst_images_dir: Path) -> int:
    """Preprocess training images with PitVis-style Lab-CLAHE + specular glare inpainting."""
    dst_images_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img_path in sorted(src_images_dir.glob("*.*")):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            continue
        fov = compute_vignette_mask(bgr)
        proc, _ = preprocess_frame(bgr, fov_mask=fov, apply_clahe=True, inpaint_glare=True)
        cv2.imwrite(str(dst_images_dir / img_path.name), proc)
        count += 1
    return count


def build_group_disjoint_yolo_yaml(
    metadata_csv: Path,
    out_yaml: Path,
    class_names: list[str],
    group_col: str = "case_id",
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Path:
    """Write train.txt / val.txt and Ultralytics dataset.yaml with guaranteed case/surgeon disjointness."""
    df = pd.read_csv(metadata_csv)
    tr_df, va_df = make_group_disjoint_split(df, group_col=group_col, val_fraction=val_fraction, seed=seed)
    out_dir = out_yaml.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    train_txt = out_dir / "train_images.txt"
    val_txt = out_dir / "val_images.txt"
    train_txt.write_text("\n".join(tr_df["image_path"].astype(str).tolist()))
    val_txt.write_text("\n".join(va_df["image_path"].astype(str).tolist()))

    data_cfg = {
        "train": str(train_txt.resolve()),
        "val": str(val_txt.resolve()),
        "nc": len(class_names),
        "names": {i: name for i, name in enumerate(class_names)},
    }
    out_yaml.write_text(yaml.safe_dump(data_cfg, sort_keys=False))
    return out_yaml


def train_yolo11_seg(
    data_yaml: Path,
    base_model: str = "yolo11m-seg.pt",
    epochs: int = 80,
    imgsz: int = 640,
    batch: int = 16,
    project: str = "runs/neurosurg_yolo11_seg",
    name: str = "nst_seg",
    device: str = "0",
) -> None:
    try:
        from ultralytics import YOLO  # type: ignore
    except ImportError as exc:
        raise ImportError("Install ultralytics first: `pip install ultralytics`.") from exc

    model = YOLO(base_model)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project=project,
        name=name,
        device=device,
        cos_lr=True,
        mosaic=0.7,
        copy_paste=0.2,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.35,
        degrees=15.0,
        patience=20,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv11-seg on NeuroSurgicalTools.")
    parser.add_argument("--data-yaml", "--data", type=Path, required=True, help="Ultralytics dataset YAML.")
    parser.add_argument("--model", type=str, default="yolo11m-seg.pt", help="Base YOLOv11-seg checkpoint.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", type=str, default="0")
    args = parser.parse_args()
    if not args.data_yaml.is_file():
        parser.error(f"Dataset YAML does not exist: {args.data_yaml}")
    train_yolo11_seg(
        data_yaml=args.data_yaml,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
    )
