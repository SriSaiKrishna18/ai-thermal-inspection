"""
backend.routers.analyze
========================
Direct thermal image analysis endpoint.

Accepts a thermal image upload and returns full inference results
without requiring DB records or MinIO storage — ideal for quick
analysis and testing.
"""

import io
import logging

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/analyze", tags=["Analysis"])


@router.post("/")
async def analyze_thermal_image(
    file: UploadFile = File(...),
    baseline_temp: float = None,
):
    """
    Upload a thermal image and get instant AI analysis.

    Accepts JPEG, PNG, or TIFF thermal images. Returns:
      - Object detections (YOLOv8)
      - Anomaly segmentation (Otsu + morphological cleanup)
      - Severity classification (ML + rules ensemble)
      - Image processing metrics (entropy, CIR, FPN)

    Parameters
    ----------
    file : UploadFile
        Thermal image file.
    baseline_temp : float, optional
        Known baseline temperature for delta computation.
    """
    # Validate file type
    allowed = {"image/jpeg", "image/png", "image/tiff",
               "application/octet-stream"}
    if file.content_type and file.content_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. "
                   f"Use JPEG, PNG, or TIFF.",
        )

    # Read the image
    try:
        content = await file.read()
        # Try PIL first (handles more formats)
        try:
            from PIL import Image
            img = Image.open(io.BytesIO(content))
            thermal_image = np.array(img).astype(np.float32)
        except ImportError:
            # Fallback to OpenCV
            import cv2
            nparr = np.frombuffer(content, np.uint8)
            thermal_image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if thermal_image is None:
                raise ValueError("Could not decode image")
            thermal_image = thermal_image.astype(np.float32)

        # If RGB/RGBA, convert to single-channel (use green for thermal)
        if thermal_image.ndim == 3:
            if thermal_image.shape[2] == 4:
                thermal_image = thermal_image[:, :, :3]  # Drop alpha
            thermal_image = np.mean(thermal_image, axis=2)

    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to read image: {e}",
        )

    # Run inference
    try:
        from backend.services.inference_service import get_inference_service

        service = get_inference_service()
        if not service._initialized:
            await service.initialize()

        result = await service.run_pipeline(
            thermal_image=thermal_image,
            baseline_temp=baseline_temp,
        )

        return JSONResponse(content={
            "status": "success",
            "filename": file.filename,
            "image_shape": list(thermal_image.shape),
            "results": result.to_dict(),
        })

    except Exception as e:
        logger.error(f"Inference error: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Inference failed: {e}",
        )


@router.get("/status")
async def analysis_status():
    """Check if the inference service is ready."""
    try:
        from backend.services.inference_service import get_inference_service
        service = get_inference_service()
        return {
            "initialized": service._initialized,
            "detector_loaded": service._detector is not None and service._detector._model is not None,
            "severity_engine_loaded": service._severity_engine is not None,
        }
    except Exception as e:
        return {"initialized": False, "error": str(e)}
