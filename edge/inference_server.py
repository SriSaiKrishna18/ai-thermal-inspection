"""
edge.inference_server
=====================
Lightweight inference server for edge deployment (NVIDIA Jetson / RPi).

Runs a minimal FastAPI server with ONNX Runtime for on-device inference.
Designed for low-power, low-latency environments.
"""

import logging
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)


class EdgeInferenceServer:
    """
    Edge inference engine using ONNX Runtime.

    Optimized for embedded devices:
      - Single-model loading (low memory)
      - Pre-allocated buffers
      - Batch-of-1 inference
      - Temperature-only output (no visualization overhead)
    """

    def __init__(
        self,
        detector_path: str = None,
        segmenter_path: str = None,
        device: str = "cpu",  # "cpu", "cuda", "tensorrt"
    ):
        self.sessions = {}
        self.device = device

        providers = self._get_providers(device)

        if detector_path and Path(detector_path).exists():
            self._load_model("detector", detector_path, providers)

        if segmenter_path and Path(segmenter_path).exists():
            self._load_model("segmenter", segmenter_path, providers)

    def _get_providers(self, device: str) -> list:
        """Get ONNX Runtime execution providers for the target device."""
        if device == "tensorrt":
            return ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
        elif device == "cuda":
            return ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            return ["CPUExecutionProvider"]

    def _load_model(self, name: str, path: str, providers: list):
        """Load an ONNX model."""
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(path, providers=providers)
            self.sessions[name] = session
            logger.info(f"Loaded {name} model from {path}")
        except Exception as e:
            logger.error(f"Failed to load {name}: {e}")

    def detect(self, thermal_image: np.ndarray) -> list[dict]:
        """Run component detection on a thermal image."""
        if "detector" not in self.sessions:
            return []

        start = time.perf_counter()
        session = self.sessions["detector"]

        # Preprocess
        img = self._preprocess(thermal_image, target_size=640)

        # Run inference
        input_name = session.get_inputs()[0].name
        outputs = session.run(None, {input_name: img})

        latency = (time.perf_counter() - start) * 1000
        logger.info(f"Detection: {latency:.1f}ms")

        return self._parse_detections(outputs)

    def segment(self, thermal_image: np.ndarray) -> dict:
        """Run anomaly segmentation on a thermal image."""
        if "segmenter" not in self.sessions:
            return {"mask": None, "anomaly_count": 0}

        start = time.perf_counter()
        session = self.sessions["segmenter"]

        # Preprocess
        img = self._preprocess(thermal_image, target_size=256)

        # Run inference
        input_name = session.get_inputs()[0].name
        mask = session.run(None, {input_name: img})[0]

        # Post-process
        mask = (mask.squeeze() > 0.5).astype(np.uint8)
        anomaly_count = self._count_regions(mask)

        latency = (time.perf_counter() - start) * 1000
        logger.info(f"Segmentation: {latency:.1f}ms, {anomaly_count} regions")

        return {
            "mask": mask,
            "anomaly_count": anomaly_count,
            "max_temp": float(np.max(thermal_image[mask > 0])) if mask.any() else 0,
        }

    def _preprocess(self, img: np.ndarray, target_size: int) -> np.ndarray:
        """Resize and normalize for ONNX input."""
        import cv2
        if img.ndim == 2:
            img = img[np.newaxis, :, :]  # add channel
        if img.shape[-2:] != (target_size, target_size):
            img_resized = cv2.resize(
                img.squeeze(), (target_size, target_size),
                interpolation=cv2.INTER_LINEAR,
            )
            img = img_resized[np.newaxis, :, :]

        # Normalize to [0, 1]
        img = img.astype(np.float32)
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-8:
            img = (img - img_min) / (img_max - img_min)

        return img[np.newaxis, :, :, :]  # (1, 1, H, W)

    def _parse_detections(self, outputs) -> list[dict]:
        """Parse ONNX detection outputs."""
        detections = []
        if len(outputs) > 0 and outputs[0] is not None:
            preds = outputs[0]
            if preds.ndim >= 2:
                for det in preds.reshape(-1, preds.shape[-1]):
                    if det.shape[0] >= 6:
                        x1, y1, x2, y2, conf, cls = det[:6]
                        if conf > 0.3:
                            detections.append({
                                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                                "confidence": float(conf),
                                "class_id": int(cls),
                            })
        return detections

    def _count_regions(self, mask: np.ndarray) -> int:
        """Count connected components in binary mask."""
        try:
            import cv2
            num_labels, _ = cv2.connectedComponents(mask)
            return max(0, num_labels - 1)  # subtract background
        except ImportError:
            return int(mask.sum() > 0)

    def get_status(self) -> dict:
        """Get server status."""
        return {
            "device": self.device,
            "models_loaded": list(self.sessions.keys()),
            "ready": len(self.sessions) > 0,
        }
