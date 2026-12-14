# NeuroSurgQuant v0.2

NeuroSurgQuant is a research prototype for quantitative analysis of neurosurgical video. Version 0.2 expands the synthetic video pipeline and adds tools for auditing surgical workflow predictions. It is intended for research and education. Clinical use and surgical skill assessment remain outside its scope.

[Open the results and project status on GitHub Pages](https://amirasefagah.github.io/NeuroSurgQuant/) · [Changelog](CHANGELOG.md) · [Aggregate evidence](docs/replay_audit.json)

## Run the synthetic demo

From the repository root with Python 3.11 or newer:

```console
python -m pip install -r requirements.txt
python scripts/run_pipeline.py --version
python scripts/generate_sample_video.py
python scripts/run_pipeline.py --video data/sample/demo_microsurgery.mp4 --out outputs/demo_run --config configs/default.yaml
python -m unittest discover -s tests -v
```

The generated clip contains simulated instruments, a camera pan and a red region. The CPU runner exports a QC report, the resolved configuration, an annotated preview, a summary plot, a 20 Hz time series and window summaries. The configuration controls the time grid and feature extraction. Tips and motion are image-space estimates. The redness proxy is a glare-masked color fraction. Keep experiments and generated media in local data or output folders.

FFmpeg's `ffprobe` is optional for video metadata. The pipeline can use OpenCV to read metadata when the probe is unavailable.

## Run the workflow tools

For a synthetic benchmark smoke test, install PyTorch and run:

```console
python -m pip install torch
python scripts/benchmark_workflow.py --synthetic --epochs 1 --out outputs/workflow_benchmark.csv
```

The smoke test checks the offline model pipeline on generated feature sequences. The model tags are implementation labels for the prototype. The benchmark output is suitable for software checks on synthetic data.

For optional instrument segmentation, install Ultralytics and pass separately obtained compatible weights with `--yolo-weights` to the video runner. Run `python scripts/train_yolo_seg.py --help` for the training entry point. Keep source clips, training labels and weights in authorized storage.

## Replay the historical benchmark

The NumPy replay consumes the eight authorized prediction NPZs, their companion metrics JSONs and the historical Table 3 CSV. It validates prediction keys, label vectors and shared references. The scorer averages each metric equally across five development videos.

```console
python -m src.workflow_replay --predictions-dir PRIVATE_BENCHMARK_DIR --output-dir outputs/legacy_replay
```

The tool writes per-video scores, comparisons, discrepancies and a separate organizer-policy step evaluation. It scores the saved smoothed sequences directly. Point `--table3` at the historical CSV if it lives outside the predictions directory. Reserve the output directory for private analysis.

The independent replay reproduced all 24 raw Table 3 values within 0.00001 on their reported scales. All 40 Table 3 values for saved smoothed sequences differed. The official annotation inventory recovered a 20-training and 5-development case cohort. In the local audit, zero rows have independently verified video-to-feature alignment.

For source data, consult the [PitVis release](https://doi.org/10.5522/04/26531686) and the [organizer's scoring repository](https://github.com/dreets/pitvis). Follow the access terms of the exact dataset revision you use.

## Roadmap

The next work is to verify PitVis frame alignment, review NeuroSurgicalTools labels and measure tracker accuracy against adjudicated annotations. Longer-term research directions include evaluating temporal models on MACS and exploring synchronized video kinematics and SmartForceps telemetry.

## License

The project's code is distributed under the [MIT license](LICENSE).
