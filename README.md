# NeuroSurgQuant (v0.1 — Phase 1 Starter)

A modular, reproducible Python framework for converting microsurgical neurosurgical operative videos into **motion-compensated, quantitative time-series representations** compatible with [Project neuroArm](https://neuroarm.org/) and the [Liquid White Box / IoT-OR](https://pmc.ncbi.nlm.nih.gov/articles/PMC12179307/) paradigm.

## What Is Included in v0.1
1. **Video Quality Control (`src/qc_preprocess.py`)**: `ffprobe` metadata audit, circular microscope vignette detection, Laplacian-variance blur scoring, and specular glare quantification.
2. **Microscope Motion Compensation (`src/motion_comp.py`)**: Sparse Lucas-Kanade optical flow on background parenchyma (excluding foreground tool masks) + RANSAC affine estimation to separate microscope pan/zoom from true instrument motion.
3. **Modular Instrument & Tip Tracking (`src/instrument_track.py`)**:
   - `ColorContourTipTracker`: Zero-dependency OpenCV metallic/tool segmentation + distal tip extractor for immediate testing on sample or phantom clips.
   - `YOLOSegTracker`: Ready-to-connect interface for `ultralytics` YOLOv11-seg + ByteTrack weights trained on `NeuroSurgicalTools`.
4. **Quantitative Kinematic & Hemorrhage Feature Extraction (`src/features.py`)**: Computes motion-compensated tip velocity, acceleration, Dimensionless Jerk (DLJ), Bimanual Coordination Index (BCI), Active Duty Cycle, Microscope Repositioning Rate, and Red-Out/Hemorrhage Proxy over sliding windows, resampled onto a 20 Hz canonical grid (matching SmartForceps).
5. **Zero-Leakage Dataset Splitting (`src/splits.py`)**: Enforces strict procedure-level and surgeon-level disjointness.
6. **Synthetic Sample Video & End-to-End Runner (`scripts/generate_sample_video.py`, `scripts/run_pipeline.py`)**: Lets you test the entire pipeline immediately before touching real clinical data.

## Quickstart (Windows / Linux / macOS)

```bash
conda create -n neurosurgquant python=3.11 -y
conda activate neurosurgquant
pip install -r requirements.txt

# 1. Generate a synthetic 10-second microsurgical sample video
python scripts/generate_sample_video.py

# 2. Run the end-to-end quantitative pipeline
python scripts/run_pipeline.py --video data/sample/demo_microsurgery.mp4 --out outputs/demo_run

# 3. Run unit tests (split leakage & motion-compensation verification)
python -m unittest discover -s tests
```

## Roadmap
- **Phase 1 (Current)**: Video QC, RANSAC microscope motion compensation, baseline tip tracking, 20 Hz kinematic feature export, and synthetic validation.
- **Phase 2**: Fine-tune YOLOv11-seg on `NeuroSurgicalTools` (2,476 frames) and benchmark `MS-TCN++` vs. `Liquid-S4` on `PitVis-2023` (25 videos) and `MACS` (16 videos).
- **Phase 3**: Fuse 20 Hz video kinematics with 20 Hz SmartForceps force telemetry using gated intermediate fusion and Captum Integrated Gradients / Reaction Matrix explainability.
