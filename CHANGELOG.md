# Changelog

All notable changes to ThermalGuard AI are documented in this file.

## [0.3.0] — 2026-02-28

### Added — New Modules (Audit Round 1)
- `restoration.py` — Wiener/Richardson-Lucy deconvolution, dead pixel detection/inpainting, Kalman denoising
- `wavelet.py` — DWT decompose/reconstruct, BayesShrink/VisuShrink denoising, Gaussian/Laplacian pyramids, multi-scale anomaly detection
- `registration.py` — ORB feature extraction (cv2), RANSAC homography, NCC template matching, change detection
- `texture.py` — GLCM (6 features), LBP, Gabor filter bank, combined thermal feature vector
- `motion.py` — Lucas-Kanade, dense optical flow, frame differencing, background subtraction
- `superres.py` — Fourier interpolation (renamed from `fft_super_resolution`), Iterative Back-Projection

### Added — Backend
- `trend_service.py` — Linear regression forecasting, rate-of-change detection, with `data_mode` parameter (calibrated vs proxy)
- `trends.py` router — `/analyze`, `/anomalous-rate`, `/statistics` endpoints

### Extended — Existing Modules (Audit Round 1)
- `segmentation.py` — +5 methods: mean-shift, active contours, SLIC superpixels, GMM, emissivity-corrected threshold (now accepts per-pixel ndarray)
- `morphology.py` — +4 operations: hit-or-miss, skeletonize, geodesic dilation, morphological reconstruction
- `frequency.py` — +3 functions: directional filter, adaptive cutoff estimation, Gabor analysis (now delegates to `texture.gabor_filter_bank`)
- `evaluation.py` — +5 functions: Hu moments, shape descriptors, blob thermal stats, differential histogram, GMM histogram fitting

### Changed — Audit Round 2
- **`engine.py`** — GBT classifier REMOVED from production ensemble. System is now purely rule-based (NETA MTS). ML scorer preserved as `research_score()` with explicit circular-training warning.
- **`registration.py`** — Rewritten from scratch NumPy → OpenCV (cv2.ORB, cv2.findHomography, cv2.warpPerspective). Pure-NumPy FFT cross-correlation kept as cv2 fallback only.
- **`inference_service.py`** — Denoising selection changed from circular SSIM comparison to noise-aware approach: MAD-based SNR estimation → low SNR defaults to wavelet, high SNR uses Laplacian variance on central crop.
- **`superres.py`** — `fft_super_resolution` renamed to `fourier_interpolation` (it's sinc interpolation, not super-resolution). Old name kept as deprecated alias.
- **`trend_service.py`** — Added `data_mode` parameter. Proxy mode disables threshold predictions and includes explicit warning.
- **`evaluation.py`** — `hu_moments()` zero-handling: explicit 1e-30 clamp instead of `+1e-300` guard.
- **`frequency.py`** — `gabor_frequency_analysis()` now delegates to `texture.gabor_filter_bank()`, eliminating duplicate Gabor kernel code.

### Fixed
- LBP bilinear interpolation out-of-bounds in `texture.py` (margin increased from `radius` to `radius + 1`)
- `datetime.utcnow()` deprecation in trend service
- Severity standards citation: IEC 60068 → NETA MTS / IEC TR 62271-303

## [0.2.0] — 2026-02-27

### Added
- 8 core thermaltools modules: radiometric, emissivity, preprocessing, colormap, frequency, segmentation, morphology, evaluation
- YOLOv8n detector trained on FLIR ADAS v2 (10,478 images, 14 classes)
- Severity scoring engine with rules + GBT ensemble
- FastAPI backend with `/analyze` endpoint
- React 19 + TypeScript frontend with Analyze page, Dashboard, Equipment, Alerts, Inspections
- 42 unit tests for core IP modules
