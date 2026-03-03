"""
models.detector.inference
=========================
Component detection inference engine.

Supports both PyTorch and ONNX Runtime backends for flexible deployment.
"""

import logging
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from models.detector.config import (
    DetectorConfig, ID_TO_CLASS, COMPONENT_CLASSES,
)

logger = logging.getLogger(__name__)


class ComponentDetector:
    """
    Industrial component detector for thermal images.

    Uses YOLOv10 to detect and classify equipment components
    (motors, transformers, bearings, etc.) in thermal imagery.

    Supports both PyTorch (.pt) and ONNX (.onnx) model formats.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        config: Optional[DetectorConfig] = None,
        device: str = "cpu",
    ):
        self.config = config or DetectorConfig()
        self.device = device
        self._model = None
        self._backend = None  # "ultralytics" or "onnx"

        if model_path:
            self.load(model_path)
        else:
            # Try default paths (matching Kaggle-trained filenames)
            for path in [
                self.config.weights_dir + "/detector_best.pt",
                self.config.weights_dir + "/detector.onnx",
                self.config.weights_dir + "/best.pt",
                self.config.weights_dir + "/best.onnx",
            ]:
                if Path(path).exists():
                    self.load(path)
                    break

    def load(self, model_path: str):
        """Load a detector model from disk."""
        path = Path(model_path)
        if not path.exists():
            logger.warning(f"Model not found at {model_path}. Running in stub mode.")
            return

        if path.suffix == ".onnx":
            self._load_onnx(str(path))
        elif path.suffix == ".pt":
            self._load_ultralytics(str(path))
        else:
            raise ValueError(f"Unsupported model format: {path.suffix}")

    def _load_onnx(self, path: str):
        """Load ONNX model using ONNX Runtime."""
        try:
            import onnxruntime as ort
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            self._model = ort.InferenceSession(path, providers=providers)
            self._backend = "onnx"
            logger.info(f"Loaded ONNX detector from {path}")
        except ImportError:
            logger.error("onnxruntime not installed: pip install onnxruntime")

    def _load_ultralytics(self, path: str):
        """Load PyTorch model via Ultralytics."""
        try:
            from ultralytics import YOLO
            self._model = YOLO(path)
            self._backend = "ultralytics"
            logger.info(f"Loaded Ultralytics detector from {path}")
        except ImportError:
            logger.error("ultralytics not installed: pip install ultralytics")

    def detect(
        self,
        image: np.ndarray,
        confidence: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> list[dict]:
        """
        Detect industrial components in a thermal image.

        Parameters
        ----------
        image : np.ndarray
            Thermal image — either HxW (temperature map) or HxWx3 (colorized).
        confidence : float, optional
            Override detection confidence threshold.
        iou_threshold : float, optional
            Override NMS IoU threshold.

        Returns
        -------
        list[dict]
            Detections with keys: bbox, class, confidence, class_id.
            bbox format: [x1, y1, x2, y2] in pixel coordinates.
        """
        conf = confidence or self.config.confidence_threshold
        iou = iou_threshold or self.config.iou_threshold

        if self._model is None:
            return self._stub_detect(image)

        if self._backend == "ultralytics":
            return self._detect_ultralytics(image, conf, iou)
        elif self._backend == "onnx":
            return self._detect_onnx(image, conf, iou)

        return []

    def _detect_ultralytics(
        self, image: np.ndarray, conf: float, iou: float
    ) -> list[dict]:
        """Run detection with Ultralytics backend."""
        # Prepare input
        if image.ndim == 2:
            # Convert single-channel thermal to 3-channel
            img = np.stack([image] * 3, axis=-1)
        else:
            img = image

        # Scale to uint8 if float
        if img.dtype in (np.float32, np.float64):
            img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)

        results = self._model(
            img,
            conf=conf,
            iou=iou,
            max_det=self.config.max_detections,
            verbose=False,
        )

        detections = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                xyxy = boxes.xyxy[i].cpu().numpy()
                cls_id = int(boxes.cls[i].cpu().numpy())
                score = float(boxes.conf[i].cpu().numpy())
                detections.append({
                    "bbox": xyxy.tolist(),
                    "class": ID_TO_CLASS.get(cls_id, "other"),
                    "class_id": cls_id,
                    "confidence": round(score, 4),
                })

        return detections

    def _detect_onnx(
        self, image: np.ndarray, conf: float, iou: float
    ) -> list[dict]:
        """Run detection with ONNX Runtime backend."""
        # Prepare input tensor
        if image.ndim == 2:
            img = np.stack([image] * 3, axis=-1)
        else:
            img = image.copy()

        # Normalize
        if img.dtype in (np.float32, np.float64):
            img = ((img - img.min()) / (img.max() - img.min() + 1e-8) * 255).astype(np.uint8)

        # Resize
        img = cv2.resize(img, (self.config.input_size, self.config.input_size))

        # HWC → CHW, normalize to [0,1], add batch dim
        blob = img.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)
        blob = np.expand_dims(blob, 0)

        # Inference
        input_name = self._model.get_inputs()[0].name
        outputs = self._model.run(None, {input_name: blob})

        # Parse YOLO output format
        detections = self._parse_onnx_output(outputs[0], conf, iou, image.shape)
        return detections

    def _parse_onnx_output(
        self, output: np.ndarray, conf: float, iou: float, img_shape: tuple
    ) -> list[dict]:
        """Parse raw ONNX output into detections."""
        detections = []

        # YOLO output shape: (1, num_detections, 4+num_classes) or similar
        if output.ndim == 3:
            output = output[0]  # Remove batch dim

        h, w = img_shape[:2]
        scale_x = w / self.config.input_size
        scale_y = h / self.config.input_size

        for det in output:
            if len(det) < 5:
                continue

            # Format: [x_center, y_center, width, height, class_scores...]
            scores = det[4:]
            cls_id = int(np.argmax(scores))
            score = float(scores[cls_id])

            if score < conf:
                continue

            cx, cy, bw, bh = det[:4]
            x1 = (cx - bw / 2) * scale_x
            y1 = (cy - bh / 2) * scale_y
            x2 = (cx + bw / 2) * scale_x
            y2 = (cy + bh / 2) * scale_y

            detections.append({
                "bbox": [float(x1), float(y1), float(x2), float(y2)],
                "class": ID_TO_CLASS.get(cls_id, "other"),
                "class_id": cls_id,
                "confidence": round(score, 4),
            })

        # Apply NMS
        if len(detections) > 1:
            detections = self._nms(detections, iou)

        return detections[:self.config.max_detections]

    def _nms(self, detections: list[dict], iou_threshold: float) -> list[dict]:
        """Non-Maximum Suppression."""
        if not detections:
            return []

        boxes = np.array([d["bbox"] for d in detections])
        scores = np.array([d["confidence"] for d in detections])

        x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)

            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])

            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-8)

            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]

        return [detections[i] for i in keep]

    def _stub_detect(self, image: np.ndarray) -> list[dict]:
        """
        Stub detection for when no trained model is available.
        Uses simple thresholding to simulate detections.
        """
        if image.ndim == 3:
            thermal = image[:, :, 0] if image.shape[2] > 1 else image[:, :, 0]
        else:
            thermal = image

        h, w = thermal.shape
        detections = []

        # Simple hot region detection via thresholding
        threshold = np.percentile(thermal, 90)
        hot_mask = (thermal > threshold).astype(np.uint8)

        contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            area = cv2.contourArea(contour)
            if area < (h * w * 0.005):  # Skip tiny blobs
                continue

            x, y, bw, bh = cv2.boundingRect(contour)
            detections.append({
                "bbox": [float(x), float(y), float(x + bw), float(y + bh)],
                "class": "other",
                "class_id": 9,
                "confidence": 0.5,
            })

        return detections[:self.config.max_detections]

    def detect_batch(
        self, images: list[np.ndarray], **kwargs
    ) -> list[list[dict]]:
        """Run detection on a batch of images."""
        return [self.detect(img, **kwargs) for img in images]
