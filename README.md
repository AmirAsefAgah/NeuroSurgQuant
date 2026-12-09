# NeuroSurgQuant (v0.1 — Phase 1 Starter)

NeuroSurgQuant is an early-stage, open-source Python framework for exploring quantitative analysis of neurosurgical microsurgery videos. It began as an independent learning project to gain practical experience in surgical computer vision. Its scientific inspirations include surgical performance analysis, intelligent operating rooms, and Project neuroArm’s Liquid White Box and IoT-OR concepts. [Project neuroArm](https://neuroarm.org/) · [Liquid White Box research](https://pmc.ncbi.nlm.nih.gov/articles/PMC12179307/) · [Internet of Things operating room research](https://pubmed.ncbi.nlm.nih.gov/41202305/)

## What Is Included in v0.1
1. **Video Quality Control** (`src/qc_preprocess.py`) reads video metadata, estimates a microscope field-of-view mask, and scores blur and glare.
2. **Microscope Motion Compensation** (`src/motion_comp.py`) estimates image motion using sparse Lucas–Kanade optical flow and RANSAC affine registration with detected instrument regions masked out.
3. **Instrument Detection and Tip Localization** (`src/instrument_track.py`)
   - `ColorContourTipTracker` is an OpenCV-based baseline that detects contours using color thresholds and uses the contour point closest to the image center as an approximate tip. Left and right refer to which half of the image contains the estimated tip. The method does not infer surgeon handedness.
   - `YOLOSegTrackerStub` is an experimental Ultralytics segmentation and tracking interface. It requires separately obtained trained weights and is outside the default pipeline.
4. **Feature Extraction** (`src/features.py`) exports motion-compensated tip coordinates and velocities on a configurable time grid (20 Hz by default). Sliding-window summaries include dimensionless jerk, active duty cycle, the fraction of samples flagged as scope repositioning, and two exploratory proxies. Simultaneous instrument activity is the fraction of samples with detections on both image sides above a speed threshold. The red-out proxy is a simple color-based red-pixel fraction that cannot establish the presence or severity of hemorrhage.
5. **Group-Disjoint Dataset Splitting** (`src/splits.py`) keeps records from the same case or surgeon together according to the selected grouping column. The guarantee applies to one grouping column per split.
6. **Synthetic Sample Video and End-to-End Runner** (`scripts/generate_sample_video.py`, `scripts/run_pipeline.py`) provide a reproducible demonstration of the current pipeline.

## Quickstart (Windows / Linux / macOS)

Run these commands from the repository root. FFmpeg is optional. Install it and put `ffprobe` on your `PATH` to enable `ffprobe` metadata inspection. The pipeline falls back to OpenCV for metadata when that probe is unavailable or fails.

```bash
conda create -n neurosurgquant python=3.11 -y
conda activate neurosurgquant
pip install -r requirements.txt

# 1. Optionally regenerate the committed synthetic sample video
python scripts/generate_sample_video.py

# 2. Run the end-to-end quantitative pipeline
python scripts/run_pipeline.py --video data/sample/demo_microsurgery.mp4 --out outputs/demo_run

# 3. Run preliminary unit tests
python -m unittest discover -s tests
```

## Synthetic Demonstration

The committed 10-second synthetic video contains simulated instruments, a camera pan, and a transient red region. The scope-shift flag stays at zero at the default threshold in this run.

- [Annotated preview video](outputs/demo_run/annotated_preview.mp4)
- [Summary plot](outputs/demo_run/summary_plot.png)
- [QC report](outputs/demo_run/qc_report.json)
- [Resampled time-series CSV](outputs/demo_run/timeseries_20hz.csv)
- [Sliding-window summary CSV](outputs/demo_run/window_summary.csv)

![Synthetic demonstration summary showing estimated image-side tip speeds, the red-pixel fraction proxy, and scope repositioning flags](outputs/demo_run/summary_plot.png)

## Limitations

- Clinical operative-video validation remains outstanding. This prototype is intended for research and education only. Clinical decision-making is outside its intended use.
- Instrument detection and tip localization are heuristic. Occlusions and crossings can break instrument identity tracking.
- Motion compensation uses approximate image-space registration and can be affected by tissue deformation.
- Tip positions and velocities are measured in image-space pixels and pixels per second. Missing observations and interpolation can affect derived kinematics, including the dimensionless jerk estimate.
- Red-out and simultaneous instrument activity are exploratory proxies. Their validity as clinical or surgical skill measures has not been established.
- Integration with Project neuroArm infrastructure has not been established.

## Roadmap

- **Phase 1 — Current exploratory prototype.** Video quality control, approximate motion compensation, baseline instrument detection, and quantitative feature extraction with a synthetic demonstration and preliminary unit testing.
- **Phase 2 — Future methodological evaluation.** Evaluate on appropriately authorized neurosurgical videos using manual annotations and quantitative assessment of instrument segmentation and tracking.
- **Phase 3 — Potential future research.** Explore surgical workflow recognition, multimodal intraoperative data analysis, and video and sensor fusion.
