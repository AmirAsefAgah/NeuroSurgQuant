# Changelog

## 0.2.0 · 2026-12-14

- Expanded the CPU video demo with glare-aware preprocessing, contour and skeleton tip detection, track identities, and gap-aware kinematics. Instrument training and inference can use optional YOLO segmentation.
- Added an offline synthetic workflow benchmark and an independent NumPy replay for the historical PitVis benchmark.
- Added a browser-readable report covering reproduced findings, open verification and next experiments.
- Recorded aggregate research evidence in the checkout. The color export now uses `redness_proxy` in the time series and `mean_redness_proxy` in window summaries. Generate the demo video and outputs locally.

The release was assembled from the local candidate and the reviewed replay code. Google Drive contains an extracted historical v0.2 source tree. Exact equality with the original ZIP bytes remains unverified. Historical workflow results use five familiar development cases. Independent feature alignment and tracker accuracy validation are open.
