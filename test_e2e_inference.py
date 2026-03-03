"""
End-to-end test for the inference pipeline.

Tests the full pipeline without requiring the FastAPI server:
  1. Loads detector + severity models
  2. Generates a synthetic thermal image
  3. Runs the complete inference pipeline
  4. Validates output structure and values
"""

import asyncio
import sys
from pathlib import Path

# Ensure project root is on sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np


async def main():
    print("=" * 60)
    print("  THERMALGUARD — End-to-End Inference Test")
    print("=" * 60)

    # Check weight files
    det_path = ROOT / "models" / "detector" / "weights" / "detector_best.pt"
    sev_path = ROOT / "models" / "severity" / "weights" / "severity_rf.joblib"

    print(f"\n  Detector weights: {det_path}")
    print(f"    Exists: {det_path.exists()}")
    if det_path.exists():
        print(f"    Size: {det_path.stat().st_size / 1e6:.1f} MB")

    print(f"\n  Severity weights: {sev_path}")
    print(f"    Exists: {sev_path.exists()}")
    if sev_path.exists():
        print(f"    Size: {sev_path.stat().st_size / 1e3:.1f} KB")

    # Generate a synthetic thermal image
    print("\n── Generating synthetic thermal image ──")
    np.random.seed(42)
    h, w = 512, 640

    # Background at ~120 (cool environment)
    thermal = np.random.normal(120, 5, (h, w)).astype(np.float32)

    # Warm region (person)
    thermal[150:350, 200:300] += 40

    # Hot spot (anomaly)
    thermal[250:280, 240:270] += 80

    # Add some noise
    thermal += np.random.randn(h, w).astype(np.float32) * 2

    print(f"  Image: {thermal.shape}, range [{thermal.min():.0f}, {thermal.max():.0f}]")

    # Run inference
    print("\n── Running inference pipeline ──")
    from backend.services.inference_service import InferenceService

    service = InferenceService()
    await service.initialize()

    result = await service.run_pipeline(
        thermal_image=thermal,
        baseline_temp=120.0,
    )

    # Print results
    print(f"\n── Results ──")
    print(f"  Inference time:   {result.inference_time_ms:.1f} ms")
    print(f"  Max temperature:  {result.max_temperature:.1f}")
    print(f"  Mean temperature: {result.mean_temperature:.1f}")
    print(f"  Delta from base:  {result.delta_from_baseline:.1f}")
    print(f"  Detections:       {len(result.detections)}")
    for det in result.detections[:5]:
        print(f"    • {det['class']} ({det['confidence']:.3f})")
    print(f"  Anomaly regions:  {len(result.anomaly_regions)}")
    print(f"  Overall severity: {result.overall_severity}")
    print(f"  Severity score:   {result.severity_score}")
    print(f"  Action:           {result.recommended_action}")
    print(f"  Explanation:      {result.explanation_text}")

    # IP metrics
    print(f"\n── IP Metrics ──")
    for k, v in result.ip_metrics.items():
        print(f"  {k}: {v}")

    # Validate structure
    print(f"\n── Validation ──")
    d = result.to_dict()
    required_keys = [
        "detections", "anomaly_regions", "overall_severity",
        "severity_score", "recommended_action", "max_temperature",
        "mean_temperature", "ip_metrics", "inference_time_ms",
    ]
    all_ok = True
    for key in required_keys:
        present = key in d
        if not present:
            all_ok = False
        print(f"  {'✓' if present else '✗'} {key}")

    assert all_ok, "Missing required keys in output!"
    assert result.overall_severity in ("normal", "warning", "critical", "emergency")

    print(f"\n{'=' * 60}")
    print(f"  ✅ END-TO-END TEST PASSED")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    asyncio.run(main())
