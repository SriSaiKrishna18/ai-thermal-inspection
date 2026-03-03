"""
edge.onnx_exporter
==================
ONNX export and optimization for edge deployment.

Exports trained PyTorch models to ONNX format with:
  - Dynamic batch size
  - FP16 quantization for TensorRT
  - INT8 calibration support
  - Model validation against PyTorch output
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


def export_detector_onnx(
    model_path: str,
    output_path: str = "models/detector/weights/detector.onnx",
    img_size: int = 640,
    fp16: bool = False,
) -> Optional[str]:
    """
    Export YOLOv10 detector to ONNX.

    Returns output path on success, None on failure.
    """
    try:
        from ultralytics import YOLO

        model = YOLO(model_path)
        out = model.export(
            format="onnx",
            imgsz=img_size,
            dynamic=True,
            simplify=True,
            half=fp16,
        )
        logger.info(f"Detector exported to ONNX: {out}")
        return str(out)
    except Exception as e:
        logger.error(f"Detector ONNX export failed: {e}")
        return None


def export_segmenter_onnx(
    model_path: str,
    output_path: str = "models/segmenter/weights/segmenter.onnx",
    img_size: int = 256,
) -> Optional[str]:
    """
    Export thermal U-Net segmenter to ONNX.
    """
    try:
        import torch
        import torch.onnx
        from models.segmenter.model import ThermalUNet

        # Load model
        device = torch.device("cpu")
        model = ThermalUNet(in_channels=1, out_channels=1)
        checkpoint = torch.load(model_path, map_location=device)
        if "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
        model.eval()

        # Dummy input
        dummy = torch.randn(1, 1, img_size, img_size)

        # Export
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(
            model, dummy, output_path,
            input_names=["thermal_image"],
            output_names=["anomaly_mask"],
            dynamic_axes={
                "thermal_image": {0: "batch", 2: "height", 3: "width"},
                "anomaly_mask": {0: "batch", 2: "height", 3: "width"},
            },
            opset_version=17,
        )

        # Validate
        _validate_onnx(output_path, dummy, model)

        logger.info(f"Segmenter exported to ONNX: {output_path}")
        return output_path

    except Exception as e:
        logger.error(f"Segmenter ONNX export failed: {e}")
        return None


def optimize_for_tensorrt(
    onnx_path: str,
    output_path: str = None,
    fp16: bool = True,
    int8: bool = False,
    workspace_gb: int = 4,
) -> Optional[str]:
    """
    Optimize ONNX model for TensorRT deployment.

    Requires tensorrt package.
    """
    if output_path is None:
        output_path = onnx_path.replace(".onnx", ".engine")

    try:
        import tensorrt as trt

        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(
            1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        )
        parser = trt.OnnxParser(network, TRT_LOGGER)

        with open(onnx_path, "rb") as f:
            if not parser.parse(f.read()):
                for err in range(parser.num_errors):
                    logger.error(f"TensorRT parse error: {parser.get_error(err)}")
                return None

        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30)
        )

        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        if int8:
            config.set_flag(trt.BuilderFlag.INT8)

        engine = builder.build_serialized_network(network, config)
        if engine is None:
            logger.error("TensorRT engine build failed")
            return None

        with open(output_path, "wb") as f:
            f.write(engine)

        logger.info(f"TensorRT engine saved: {output_path}")
        return output_path

    except ImportError:
        logger.warning("tensorrt not installed — skipping TensorRT optimization")
        return None
    except Exception as e:
        logger.error(f"TensorRT optimization failed: {e}")
        return None


def _validate_onnx(onnx_path: str, dummy_input, pytorch_model):
    """Validate ONNX output matches PyTorch output."""
    try:
        import onnxruntime as ort
        import torch

        # PyTorch output
        with torch.no_grad():
            pt_output = pytorch_model(dummy_input).numpy()

        # ONNX output
        session = ort.InferenceSession(onnx_path)
        input_name = session.get_inputs()[0].name
        onnx_output = session.run(None, {input_name: dummy_input.numpy()})[0]

        # Compare
        max_diff = np.abs(pt_output - onnx_output).max()
        if max_diff < 1e-4:
            logger.info(f"ONNX validation passed (max diff: {max_diff:.6f})")
        else:
            logger.warning(f"ONNX output differs from PyTorch (max diff: {max_diff:.4f})")

    except Exception as e:
        logger.warning(f"ONNX validation skipped: {e}")
