# 🔥 ThermalGuard AI

**AI-Powered Predictive Maintenance Platform — Thermal & Infrared Image Processing**

Detect overheating components, anomalies, and safety hazards in thermal imagery using a full-stack pipeline of classical image processing + deep learning. Built as an academic demonstration of IP theory applied to the thermal/IR domain.

> Trained on real **FLIR ADAS v2** thermal data (10,478 images, 14 classes).

---

## Architecture

```
RAW THERMAL IMAGE / FLIR RJPEG
       │
       ▼
[thermaltools.radiometric]      ← IP: Planck transform, FLIR raw extraction, auto-calibration
       │
       ▼
[thermaltools.frequency]        ← IP: FFT, detect & remove FPN, directional filtering
       │
       ▼
[thermaltools.restoration]      ← IP: Wiener/RL deconvolution, dead pixel inpainting
       │
       ▼
[thermaltools.preprocessing]    ← IP: NLM denoise, CLAHE, normalize
       │
       ▼
[thermaltools.wavelet]          ← IP: DWT denoise (auto-selects vs Gaussian via SSIM)
       │
       ├──────────────────────────────────────────────┐
       ▼                                              ▼
[thermaltools.segmentation]     ← IP: Otsu,     [models/detector — YOLOv8n]
 + mean-shift, SLIC, GMM,         active          ← ML: detection (FLIR ADAS v2)
   emissivity-corrected            contours
       │                                              │
       ▼                                              │
[thermaltools.morphology]       ← IP: cleanup,        │
 + skeletonize, geodesic           reconstruct        │
   dilation, hit-or-miss                              │
       │                                              │
       ├──────────────────────────────────────────────┘
       ▼
[thermaltools.texture]          ← IP: GLCM, LBP, Gabor — anomaly texture features
       │
       ▼
[models/severity — GBT + rules] ← ML: severity scoring (NETA MTS thresholds)
       │
       ▼
[thermaltools.evaluation]       ← IP: PSNR, SSIM, Dice, IoU, Hu moments, shape descriptors
       │
       ▼
RESULT → FastAPI → Trend Service → React Dashboard → Alert
```

---

## Performance Metrics

| Model | Metric | Value |
|-------|--------|-------|
| **YOLOv8n Detector** | mAP@0.5 | **0.4156** |
| | Precision | 0.696 |
| | Recall | 0.353 |
| | mAP@0.5:0.95 | 0.231 |
| **Severity Classifier** | Macro F1 | **0.6477** |
| | Accuracy | 0.6424 |
| **E2E Pipeline** | Inference time | ~35 ms (CPU) |

**Training**: FLIR ADAS v2, 14 thermal object classes, 50 epochs on Kaggle T4 GPU.

---

## Dataset Scope & Limitations

> **Critical**: The FLIR ADAS v2 dataset contains **automotive driving scenes** (pedestrians, vehicles, signs) — not industrial equipment.

**What this means for the detector:**

The YOLOv8 detector is trained on FLIR ADAS classes (person, car, bike, truck, etc.). **It will not detect industrial equipment** (motors, transformers, bearings, electrical panels). The detector is non-functional for industrial predictive maintenance until retrained on an industrial thermal dataset. It exists to demonstrate the ML integration architecture, not to provide useful detections on industrial scenes.

**What works regardless of dataset:**

The **classical IP pipeline** — radiometric calibration, frequency analysis, wavelet denoising, segmentation, morphological analysis, texture features, registration, and change detection — operates on pixel-level thermal properties and is **domain-independent**. These modules detect thermal anomalies (hot spots, temperature gradients, spatial patterns) in any thermal image without requiring object class labels. For industrial use, the IP pipeline is the operative anomaly detection system; the detector is decorative.

| Component | Industrial Applicability |
|---|---|
| **YOLOv8 detector** | ❌ Non-functional — trained on automotive data, will not detect industrial equipment |
| **Severity rules (NETA MTS)** | ✅ Valid — standard delta-T thresholds for electrical/mechanical equipment |
| **Severity ML model** | ❌ Removed from production — was circular (trained on self-generated labels). System is now rule-based only. |
| **Classical IP modules (14)** | ✅ Domain-independent — work on any thermal image |
| **Temperature values** | ⚠️ 8-bit JPEG proxies — NOT radiometric temperatures. See `detect_calibration_mode()`. |
| **Trend service** | ⚠️ Works, but threshold predictions disabled in proxy mode (uncalibrated data) |

---

## Tech Stack

| Layer | Technology |
|---|---|
| **Thermal Image Processing** | `thermaltools` (custom library, **14 modules, 120+ functions**) |
| **Object Detection** | YOLOv8n (Ultralytics), ONNX Runtime |
| **Severity Scoring** | Gradient Boosting + **NETA MTS / IEC TR 62271-303** rules ensemble |
| **Backend** | FastAPI, async SQLAlchemy, Celery |
| **Frontend** | React 19 + TypeScript + Vite + Recharts |
| **Database** | PostgreSQL / SQLite (dev) |
| **Object Storage** | MinIO (S3-compatible) |

---

## Project Structure

```
thermalguard-ai/
├── thermaltools/               # Standalone IR image processing library (v0.3.0)
│   ├── radiometric.py          # Planck calibration, FLIR raw extraction, auto-calibrate
│   ├── emissivity.py           # Material emissivity lookup & per-pixel correction
│   ├── preprocessing.py        # NLM denoise, CLAHE, normalization, augmentation
│   ├── colormap.py             # Ironbow, Rainbow, White-hot false-color palettes
│   ├── frequency.py            # FFT, FPN detection/removal, directional filter, Gabor
│   ├── segmentation.py         # Otsu, watershed, mean-shift, SLIC, GMM, active contours
│   ├── morphology.py           # Erosion, dilation, skeletonize, geodesic, reconstruction
│   ├── evaluation.py           # PSNR, SSIM, Dice, IoU, Hu moments, shape descriptors
│   ├── restoration.py          # Wiener/RL deconvolution, PSF estimation, dead pixel fix
│   ├── wavelet.py              # DWT, pyramids, multi-scale anomaly detection
│   ├── registration.py         # Harris/BRIEF, RANSAC homography, change detection
│   ├── texture.py              # GLCM, LBP, Gabor filters, thermal texture features
│   ├── motion.py               # Lucas-Kanade, dense flow, background subtraction
│   ├── superres.py             # Bicubic, FFT zero-padding, IBP super-resolution
│   └── tests/
│
├── models/
│   ├── detector/               # YOLOv8n thermal object detector
│   │   ├── config.py           # 14 FLIR ADAS classes, training hyperparams
│   │   ├── inference.py        # PT + ONNX dual-backend inference
│   │   └── weights/            # detector_best.pt, detector.onnx
│   ├── severity/               # Severity scoring engine
│   │   ├── engine.py           # Rules + ML weighted ensemble (NETA MTS)
│   │   ├── ml_scorer.py        # Gradient Boosting classifier
│   │   ├── rules.py            # NETA MTS / IEC TR 62271-303 threshold rules
│   │   └── weights/            # severity_rf.joblib
│   ├── segmenter/              # U-Net anomaly segmentation
│   ├── forecaster/             # Temperature trend prediction
│   └── explainability/         # Grad-CAM, SHAP
│
├── backend/
│   ├── main.py                 # FastAPI app with lifespan model loading
│   ├── routers/
│   │   ├── analyze.py          # POST /analyze — direct image analysis
│   │   ├── trends.py           # POST /trends — temperature forecasting
│   │   ├── equipment.py        # Equipment CRUD
│   │   ├── inspections.py      # Inspection management + image upload
│   │   └── alerts.py           # Alert management
│   ├── services/
│   │   ├── inference_service.py # 7-step inference pipeline orchestrator
│   │   └── trend_service.py    # Linear regression forecasting, rate-of-change detection
│   └── tests/
│       └── test_thermaltools_integration.py  # 29 integration tests
│
├── frontend/                   # React 19 + TypeScript + Vite
│   └── src/
│       ├── pages/
│       │   ├── Analyze.tsx     # Drag-drop upload → full AI results display
│       │   ├── Dashboard.tsx   # System overview
│       │   ├── Equipment.tsx   # Equipment management
│       │   ├── Alerts.tsx      # Alert monitoring
│       │   └── Inspections.tsx # Inspection history
│       └── components/
│           └── Layout.tsx      # Premium dark-mode sidebar shell
│
├── kaggle_train_detector.py    # YOLOv8 training script (Kaggle T4)
├── kaggle_train_severity.py    # Severity classifier training script
├── test_e2e_inference.py       # End-to-end pipeline test
└── README.md
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Node.js 18+

### 1. Install dependencies
```bash
pip install -e .
pip install -r requirements.txt
cd frontend && npm install && cd ..
```

### 2. Run the backend
```bash
uvicorn backend.main:app --reload --port 8000
```
API docs: http://localhost:8000/docs

### 3. Run the frontend
```bash
cd frontend
npx vite --port 5173
```
Dashboard: http://localhost:5173
**Analyze page**: http://localhost:5173/analyze

### 4. Run tests
```bash
# Integration tests (29 tests — all thermaltools modules)
pytest backend/tests/test_thermaltools_integration.py --noconftest -v

# E2E inference test
python test_e2e_inference.py
```

---

## API Reference

### `POST /api/v1/analyze/`
Upload a thermal image for instant AI analysis.

**Request:** `multipart/form-data`
| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `file` | File | ✅ | Thermal image (JPEG/PNG/TIFF) |
| `baseline_temp` | float | ❌ | Baseline temperature (°C) for delta |

**Response:**
```json
{
  "status": "success",
  "filename": "thermal_001.jpg",
  "image_shape": [512, 640],
  "results": {
    "detections": [
      {"bbox": [120, 80, 340, 290], "class": "person", "confidence": 0.89}
    ],
    "overall_severity": "warning",
    "severity_score": 42.3,
    "recommended_action": "Schedule inspection within 1 week",
    "max_temperature": 78.4,
    "mean_temperature": 32.1,
    "ip_metrics": {
      "calibration_mode": "proxy",
      "fpn_removed": true,
      "denoising_method": "wavelet_bayes",
      "entropy_original": 5.49,
      "entropy_enhanced": 4.43,
      "otsu_threshold": 141.4,
      "anomaly_blobs": 1
    },
    "inference_time_ms": 35.2
  }
}
```

### `POST /api/v1/trends/analyze`
Temperature trend analysis and forecasting.

**Request body:**
```json
{
  "data_points": [
    {"timestamp": "2024-01-01T00:00:00", "temperature": 30.0},
    {"timestamp": "2024-01-01T01:00:00", "temperature": 30.5}
  ],
  "baseline_temp": 25.0
}
```

**Response:**
```json
{
  "trend": {
    "slope_per_hour": 0.5,
    "slope_per_day": 12.0,
    "forecast_24h": 42.0,
    "forecast_48h": 54.0,
    "days_to_warning": 0.8,
    "trend_direction": "heating",
    "confidence": 0.99
  }
}
```

---

## thermaltools Library Reference

### 14 Modules, 120+ Functions

#### Core Modules
| Module | Key Functions |
|---|---|
| `radiometric.py` | `raw_to_celsius()`, `auto_calibrate()`, `detect_calibration_mode()` |
| `preprocessing.py` | `denoise_thermal()`, `apply_clahe()`, `normalize()`, `augment_thermal()` |
| `colormap.py` | `apply_colormap()`, `generate_scale_bar()`, `overlay_thermal()` |
| `emissivity.py` | `get_emissivity()`, `correct_emissivity()`, `build_emissivity_map()` |

#### Analysis & Filtering
| Module | Key Functions |
|---|---|
| `frequency.py` | `detect_fpn()`, `remove_fpn()`, `directional_filter()`, `adaptive_cutoff_estimation()` |
| `wavelet.py` | `wavelet_denoise()`, `multiscale_anomaly_detect()`, `gaussian_pyramid()` |
| `restoration.py` | `wiener_deconvolution()`, `richardson_lucy()`, `detect_dead_pixels()` |

#### Segmentation & Morphology
| Module | Key Functions |
|---|---|
| `segmentation.py` | `otsu_threshold()`, `mean_shift_segmentation()`, `gmm_segmentation()`, `active_contours()` |
| `morphology.py` | `cleanup_mask()`, `skeletonize()`, `geodesic_dilation()`, `morphological_reconstruction()` |

#### Feature Extraction & Evaluation
| Module | Key Functions |
|---|---|
| `texture.py` | `glcm()`, `glcm_features()`, `lbp()`, `thermal_texture_features()` |
| `evaluation.py` | `psnr()`, `ssim()`, `hu_moments()`, `shape_descriptors()`, `blob_thermal_stats()` |

#### Temporal & Enhancement
| Module | Key Functions |
|---|---|
| `registration.py` | `register_images()`, `template_match()`, `change_detection()` |
| `motion.py` | `lucas_kanade()`, `dense_optical_flow()`, `background_subtraction()` |
| `superres.py` | `fft_super_resolution()`, `iterative_back_projection()` |

---

## Severity Levels (NETA MTS / IEC TR 62271-303)

| Level | ΔT Above Baseline | Action |
|---|---|---|
| 🟢 Normal | < 10°C | No action required |
| 🟡 Warning | 10–20°C | Schedule inspection within 1 week |
| 🟠 Critical | 20–40°C | Inspect within 24–48 hours |
| 🔴 Emergency | > 40°C | Immediate shutdown and inspection |

> **Note:** When operating in proxy mode (8-bit JPEG, no radiometric data), severity confidence is reduced to 50%. Use `detect_calibration_mode()` to check data quality.

---

## IP Course Alignment

| IP Topic | Module | Key Techniques |
|----------|--------|----------------|
| Image Fundamentals | `radiometric.py` | Planck's law, FLIR raw extraction, radiometric calibration |
| Spatial Domain | `preprocessing.py` | NLM denoising, bilateral filtering, CLAHE |
| Frequency Domain | `frequency.py` | FFT, FPN detection, notch filter, directional filter, Gabor |
| Segmentation | `segmentation.py` | Otsu, watershed, mean-shift, SLIC, GMM, active contours |
| Morphological Ops | `morphology.py` | Erosion, dilation, skeletonization, geodesic dilation |
| Image Restoration | `restoration.py` | Wiener deconvolution, Richardson-Lucy, dead pixel inpainting |
| Multi-Scale Analysis | `wavelet.py` | DWT, Gaussian/Laplacian pyramids, multi-scale anomaly detection |
| Image Registration | `registration.py` | Harris corners, BRIEF descriptors, RANSAC, change detection |
| Texture Analysis | `texture.py` | GLCM, LBP, Gabor filter bank, thermal texture features |
| Motion Analysis | `motion.py` | Lucas-Kanade optical flow, frame differencing |
| Super-Resolution | `superres.py` | FFT zero-padding, Iterative Back-Projection |
| Feature Extraction | `morphology.py`, `evaluation.py` | Hu moments, shape descriptors, blob statistics |
| Enhancement | `preprocessing.py`, `colormap.py` | CLAHE, false-color mapping, normalization |
| Quantitative Eval | `evaluation.py` | PSNR, SSIM, Dice, IoU, differential histogram, GMM fitting |
| Deep Learning | `models/detector/` | YOLOv8, on IP-preprocessed inputs |

---

## License
MIT License — See LICENSE for details.
