"""
thermaltools.radiometric
========================
Radiometric conversion: raw sensor values → real-world temperatures.

Handles:
  - FLIR radiometric JPEG (EXIF metadata extraction)
  - CSV tabular thermal data
  - Raw numpy arrays with manual calibration constants
  - Synthetic data generation for development/testing
  - Ambient temperature compensation (reflected apparent temperature)
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import numpy as np

# ---------------------------------------------------------------------------
# Calibration constants dataclass
# ---------------------------------------------------------------------------

@dataclass
class FLIRCalibration:
    """
    Planck-law calibration constants extracted from FLIR camera metadata.

    These values are stored in the EXIF of every radiometric JPEG.
    Defaults here are representative FLIR Lepton 3.5 values.

    Attributes
    ----------
    R1, R2 : Planck constants (camera-specific)
    B      : Temperature constant (related to peak emission wavelength)
    F      : Non-uniformity correction flag
    O      : Offset constant
    tau    : Atmospheric transmission coefficient (0–1)
    emissivity : Default object emissivity (overridden per-pixel in correction)
    ambient_temp_kelvin : Reflected apparent temperature (K)
    """
    R1: float = 21106.77
    R2: float = 0.012545258
    B: float = 1501.0
    F: float = 1.0
    O: float = -7340.0
    tau: float = 0.95
    emissivity: float = 0.95
    ambient_temp_kelvin: float = 295.15  # ~22°C

    @classmethod
    def from_dict(cls, d: dict) -> "FLIRCalibration":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Core Planck-law conversion
# ---------------------------------------------------------------------------

def raw_to_kelvin(
    raw: np.ndarray,
    cal: FLIRCalibration,
) -> np.ndarray:
    """
    Convert raw 16-bit sensor values to temperature in Kelvin using the
    FLIR/Planck radiometric formula:

        T = B / ln(R1 / (R2 * (raw - O)) + F)

    Parameters
    ----------
    raw : np.ndarray
        Raw pixel values (uint16 or float32).
    cal : FLIRCalibration
        Camera calibration constants.

    Returns
    -------
    np.ndarray (float32)
        Temperature in Kelvin for each pixel.
    """
    raw = np.asarray(raw, dtype=np.float64)
    denom = cal.R2 * (raw - cal.O)
    # Clamp to avoid log(<=0)
    denom = np.clip(denom, 1e-10, None)
    ratio = cal.R1 / denom + cal.F
    ratio = np.clip(ratio, 1.0 + 1e-10, None)  # ln(x) valid for x > 1
    kelvin = cal.B / np.log(ratio)
    return kelvin.astype(np.float32)


def kelvin_to_celsius(k: np.ndarray) -> np.ndarray:
    return (np.asarray(k, dtype=np.float32) - 273.15)


def kelvin_to_fahrenheit(k: np.ndarray) -> np.ndarray:
    return kelvin_to_celsius(k) * 9.0 / 5.0 + 32.0


def raw_to_celsius(raw: np.ndarray, cal: FLIRCalibration) -> np.ndarray:
    return kelvin_to_celsius(raw_to_kelvin(raw, cal))


# ---------------------------------------------------------------------------
# Ambient temperature compensation
# ---------------------------------------------------------------------------

def compensate_ambient(
    temp_kelvin: np.ndarray,
    emissivity: Union[float, np.ndarray],
    ambient_kelvin: float,
) -> np.ndarray:
    """
    Correct apparent temperature for reflected ambient radiation.

    Formula (Stefan-Boltzmann):
        T_object = ((T_apparent^4 - (1 - ε) * T_ambient^4) / ε) ^ 0.25

    Parameters
    ----------
    temp_kelvin : np.ndarray
        Apparent temperature from sensor (K).
    emissivity : float or np.ndarray
        Object emissivity per pixel or scalar.
    ambient_kelvin : float
        Reflected apparent temperature (K) — use a reference blackbody reading.

    Returns
    -------
    np.ndarray (float32)
        Corrected object temperature in Kelvin.
    """
    T4 = np.power(temp_kelvin.astype(np.float64), 4)
    T_amb4 = ambient_kelvin ** 4
    eps = np.clip(np.asarray(emissivity, dtype=np.float64), 0.01, 1.0)
    corrected = np.power(np.clip((T4 - (1.0 - eps) * T_amb4) / eps, 0.0, None), 0.25)
    return corrected.astype(np.float32)


# ---------------------------------------------------------------------------
# FLIR EXIF metadata parser (requires exiftool)
# ---------------------------------------------------------------------------

def parse_flir_exif(image_path: Union[str, Path]) -> FLIRCalibration:
    """
    Extract radiometric calibration constants from a FLIR radiometric JPEG
    using ExifTool.

    Requires: `exiftool` installed on system (apt install libimage-exiftool-perl)

    Parameters
    ----------
    image_path : str or Path
        Path to FLIR radiometric JPEG (.jpg).

    Returns
    -------
    FLIRCalibration
        Parsed calibration constants.

    Raises
    ------
    FileNotFoundError
        If exiftool is not installed or image not found.
    ValueError
        If required EXIF fields are missing.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    try:
        result = subprocess.run(
            ["exiftool", "-j", str(path)],
            capture_output=True, text=True, check=True
        )
        meta = json.loads(result.stdout)[0]
    except FileNotFoundError:
        raise FileNotFoundError(
            "exiftool not found. Install with: apt install libimage-exiftool-perl"
        )
    except subprocess.CalledProcessError as e:
        raise ValueError(f"exiftool failed: {e.stderr}")

    # FLIR stores constants under these tags
    field_map = {
        "PlanckR1": "R1",
        "PlanckR2": "R2",
        "PlanckB": "B",
        "PlanckF": "F",
        "PlanckO": "O",
        "AtmosphericTransAlpha1": "tau",
        "Emissivity": "emissivity",
        "ReflectedApparentTemperature": "ambient_temp_kelvin",
    }

    kwargs: dict = {}
    for exif_key, attr in field_map.items():
        if exif_key in meta:
            val = meta[exif_key]
            # ReflectedApparentTemperature is often "22.0 C" — parse it
            if isinstance(val, str) and "C" in val:
                val = float(val.replace("C", "").strip()) + 273.15
            kwargs[attr] = float(val)

    return FLIRCalibration.from_dict(kwargs)


# ---------------------------------------------------------------------------
# CSV thermal data loader
# ---------------------------------------------------------------------------

def load_csv_thermal(
    csv_path: Union[str, Path],
    unit: str = "celsius",
) -> np.ndarray:
    """
    Load a thermal image stored as a 2D CSV (rows = height, cols = width).

    Parameters
    ----------
    csv_path : str or Path
        Path to CSV file with temperature values.
    unit : str
        Input unit: 'celsius', 'kelvin', or 'fahrenheit'.

    Returns
    -------
    np.ndarray (float32)
        Temperature array in Celsius.
    """
    data = np.loadtxt(csv_path, delimiter=",", dtype=np.float32)
    if unit == "kelvin":
        return kelvin_to_celsius(data)
    elif unit == "fahrenheit":
        return (data - 32.0) * 5.0 / 9.0
    return data  # already celsius


# ---------------------------------------------------------------------------
# FLIR Radiometric JPEG raw thermal extraction
# ---------------------------------------------------------------------------

def extract_flir_raw_thermal(
    image_path: Union[str, Path],
) -> Optional[np.ndarray]:
    """
    Extract embedded 16-bit raw thermal data from a FLIR radiometric JPEG.

    FLIR radiometric JPEGs (.rjpeg) embed the raw 16-bit thermal data
    inside the JPEG file as a secondary image in the APP1 segment.
    Regular 8-bit JPEGs (like FLIR ADAS v2) do NOT contain this data.

    This function attempts extraction without requiring flirpy or exiftool.
    It searches for the embedded raw thermal data by looking for the FLIR
    FFF header signature within the file.

    Parameters
    ----------
    image_path : str or Path
        Path to a FLIR radiometric JPEG file.

    Returns
    -------
    np.ndarray or None
        16-bit raw thermal data as uint16 array (H×W), or None if the
        file does not contain embedded radiometric data (i.e., it's a
        regular JPEG).

    Notes
    -----
    Regular JPEGs from FLIR ADAS v2 will return None — they contain only
    8-bit visible data. Only radiometric JPEGs (.rjpeg) from FLIR cameras
    with radiometric streaming enabled will contain the raw thermal data.
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    with open(path, "rb") as f:
        data = f.read()

    # Search for FLIR FFF magic bytes: "FFF\x00" header
    # FLIR embeds raw thermal data after this marker
    fff_marker = b"FFF\x00"
    pos = data.find(fff_marker)

    if pos == -1:
        # Also try the FLIR segment marker used in newer cameras
        # Look for "FLIR" followed by raw data segment identifier
        flir_marker = b"FLIR\x00"
        pos = data.find(flir_marker)
        if pos == -1:
            return None  # No embedded radiometric data

    # Try to find the raw thermal data segment
    # FLIR stores raw data with a specific sub-header containing dimensions
    # Search for the raw thermal data pattern after the FLIR marker
    search_start = pos

    # Look for multiple potential raw data indicators
    # The raw thermal segment typically has width/height encoded as uint16 LE
    # Common FLIR thermal resolutions: 640x512, 640x480, 320x240, 160x120
    known_resolutions = [
        (640, 512), (640, 480), (320, 240), (160, 120),
        (1024, 768), (464, 348), (384, 288),
    ]

    for w, h in known_resolutions:
        expected_bytes = w * h * 2  # uint16
        # Search for a segment of exactly the right size
        # by looking for width/height values in the header
        w_bytes = w.to_bytes(2, "little")
        h_bytes = h.to_bytes(2, "little")

        for search_pos in range(search_start, min(len(data) - 4, search_start + 10000)):
            if data[search_pos:search_pos+2] == w_bytes and \
               data[search_pos+2:search_pos+4] == h_bytes:
                # Found potential dimension header
                raw_start = search_pos + 4
                raw_end = raw_start + expected_bytes
                if raw_end <= len(data):
                    raw_array = np.frombuffer(
                        data[raw_start:raw_end], dtype=np.uint16
                    ).reshape(h, w)
                    # Sanity check: raw thermal values should be in
                    # reasonable range (not all zeros, not all same value)
                    if raw_array.std() > 10 and raw_array.mean() > 1000:
                        return raw_array.copy()

    # Fallback: try to find any contiguous block of uint16 data
    # that could be a thermal frame
    for w, h in known_resolutions:
        expected_bytes = w * h * 2
        # Search after the FLIR marker
        for offset in range(search_start + 100, len(data) - expected_bytes, 100):
            candidate = np.frombuffer(
                data[offset:offset + expected_bytes], dtype=np.uint16
            ).reshape(h, w)
            if 500 < candidate.mean() < 30000 and candidate.std() > 50:
                return candidate.copy()

    return None  # Could not extract raw data


def auto_calibrate(
    image_path: Union[str, Path],
    cal: Optional[FLIRCalibration] = None,
) -> tuple[np.ndarray, str]:
    """
    Automatically load and calibrate a FLIR thermal image.

    Attempts radiometric extraction first. If the file contains embedded
    raw 16-bit data, applies Planck-law calibration to produce Celsius
    temperatures. If no raw data exists (regular JPEG), returns the 8-bit
    pixel values in "proxy" mode with an explicit flag.

    Parameters
    ----------
    image_path : str or Path
        Path to thermal image file.
    cal : FLIRCalibration, optional
        Calibration constants. If None, attempts to parse from EXIF.
        Falls back to default FLIRCalibration() if EXIF parsing fails.

    Returns
    -------
    tuple[np.ndarray, str]
        (temperature_or_intensity_map, mode)

        mode is one of:
        - "radiometric" — values are calibrated Celsius temperatures
        - "proxy" — values are 8-bit pixel intensities (uncalibrated)
    """
    path = Path(image_path)

    # Step 1: Try to extract raw 16-bit radiometric data
    raw = extract_flir_raw_thermal(path)

    if raw is not None:
        # We have real radiometric data — calibrate it
        if cal is None:
            try:
                cal = parse_flir_exif(path)
            except (FileNotFoundError, ValueError):
                cal = FLIRCalibration()  # defaults

        temp_celsius = raw_to_celsius(raw, cal)
        return temp_celsius, "radiometric"

    # Step 2: Fallback — load as regular image (proxy mode)
    # Try PIL first, then raw numpy
    try:
        from PIL import Image
        img = Image.open(path)
        arr = np.array(img, dtype=np.float32)
        if arr.ndim == 3:
            # Convert to grayscale (thermal images are single-channel)
            arr = np.mean(arr[:, :, :3], axis=2)
        return arr, "proxy"
    except ImportError:
        pass

    # Last resort: try loading with numpy directly
    raise ValueError(
        f"Cannot load {path}. Install Pillow: pip install Pillow"
    )


def detect_calibration_mode(image_path: Union[str, Path]) -> dict:
    """
    Detect whether a thermal image file contains real radiometric data.

    Parameters
    ----------
    image_path : str or Path
        Path to thermal image file.

    Returns
    -------
    dict
        {
            'has_radiometric': bool,
            'has_exif_calibration': bool,
            'file_format': str,  # 'rjpeg', 'jpeg', 'tiff', 'png', etc.
            'mode': str,         # 'radiometric' or 'proxy'
            'limitations': list[str],
        }
    """
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    result = {
        "has_radiometric": False,
        "has_exif_calibration": False,
        "file_format": path.suffix.lower().lstrip("."),
        "mode": "proxy",
        "limitations": [],
    }

    # Check for embedded raw thermal data
    raw = extract_flir_raw_thermal(path)
    if raw is not None:
        result["has_radiometric"] = True
        result["mode"] = "radiometric"
    else:
        result["limitations"].append(
            "No embedded 16-bit radiometric data found. "
            "File appears to be a standard 8-bit JPEG. "
            "Temperature values are pixel intensity proxies, not calibrated."
        )

    # Check for EXIF calibration constants
    try:
        cal = parse_flir_exif(path)
        result["has_exif_calibration"] = True
    except (FileNotFoundError, ValueError, OSError):
        result["has_exif_calibration"] = False
        result["limitations"].append(
            "No FLIR EXIF calibration constants found. "
            "Planck-law conversion requires R1, R2, B, F, O constants "
            "from a radiometric FLIR camera."
        )

    if result["file_format"] in ("jpg", "jpeg"):
        if not result["has_radiometric"]:
            result["limitations"].append(
                "JPEG compression destroys 14/16-bit radiometric precision. "
                "Only 8-bit pixel values are available."
            )

    return result


# ---------------------------------------------------------------------------
# Synthetic thermal data generator
# ---------------------------------------------------------------------------

@dataclass
class SyntheticSceneConfig:
    """Configuration for synthetic thermal scene generation."""
    height: int = 512
    width: int = 640
    background_temp: float = 25.0       # °C ambient
    noise_std: float = 0.3              # sensor noise (°C)
    num_components: int = 4             # number of equipment components
    anomaly_probability: float = 0.3    # chance each component is anomalous
    hot_spot_delta_range: tuple = (5.0, 60.0)  # °C above baseline for anomalies


def generate_synthetic_thermal(
    config: Optional[SyntheticSceneConfig] = None,
    seed: Optional[int] = None,
) -> tuple[np.ndarray, list[dict]]:
    """
    Generate a synthetic thermal scene for development and testing.

    Creates a realistic-looking thermal image with:
      - Background thermal gradient
      - Multiple rectangular "components" at operating temperature
      - Optional hot spots (anomalies) on some components
      - Gaussian sensor noise

    Parameters
    ----------
    config : SyntheticSceneConfig, optional
        Scene configuration. Uses defaults if not provided.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    temperature_map : np.ndarray (float32, shape HxW)
        Synthetic temperature map in Celsius.
    annotations : list[dict]
        Ground truth annotations:
        [{"bbox": [x1,y1,x2,y2], "label": "motor", "is_anomaly": bool,
          "max_temp": float, "baseline_temp": float}, ...]
    """
    if config is None:
        config = SyntheticSceneConfig()

    rng = np.random.default_rng(seed)
    H, W = config.height, config.width

    # --- Background: slow thermal gradient + base temperature ---
    y_grad = np.linspace(0, 2.0, H).reshape(-1, 1)
    x_grad = np.linspace(0, 1.5, W).reshape(1, -1)
    scene = np.full((H, W), config.background_temp, dtype=np.float64)
    scene += y_grad + x_grad

    component_labels = ["motor", "transformer", "bearing", "electrical_panel",
                        "pump", "fuse", "circuit_breaker", "pipe"]

    annotations = []
    for i in range(config.num_components):
        # Random component bounding box
        x1 = int(rng.integers(20, W - 120))
        y1 = int(rng.integers(20, H - 100))
        bw = int(rng.integers(60, min(200, W - x1 - 10)))
        bh = int(rng.integers(50, min(120, H - y1 - 10)))
        x2, y2 = x1 + bw, y1 + bh

        label = component_labels[i % len(component_labels)]
        # Components run warmer than ambient (operating temperature)
        baseline_temp = config.background_temp + rng.uniform(10.0, 25.0)
        scene[y1:y2, x1:x2] = baseline_temp

        is_anomaly = rng.random() < config.anomaly_probability
        max_temp = baseline_temp

        if is_anomaly:
            # Hot spot: smaller region within component, much hotter
            delta = rng.uniform(*config.hot_spot_delta_range)
            hs_x1 = x1 + int(bw * rng.uniform(0.1, 0.4))
            hs_y1 = y1 + int(bh * rng.uniform(0.1, 0.4))
            hs_x2 = hs_x1 + int(bw * rng.uniform(0.2, 0.45))
            hs_y2 = hs_y1 + int(bh * rng.uniform(0.2, 0.45))
            hs_x2 = min(hs_x2, x2)
            hs_y2 = min(hs_y2, y2)

            # Gaussian heat spread from center
            cx = (hs_x1 + hs_x2) / 2
            cy = (hs_y1 + hs_y2) / 2
            xs = np.arange(hs_x1, hs_x2)
            ys = np.arange(hs_y1, hs_y2)
            xx, yy = np.meshgrid(xs, ys)
            sigma = max((hs_x2 - hs_x1), (hs_y2 - hs_y1)) / 3.0
            gaussian = np.exp(-((xx - cx)**2 + (yy - cy)**2) / (2 * sigma**2))
            scene[hs_y1:hs_y2, hs_x1:hs_x2] += delta * gaussian
            max_temp = baseline_temp + delta

        annotations.append({
            "bbox": [x1, y1, x2, y2],
            "label": label,
            "is_anomaly": is_anomaly,
            "max_temp": float(max_temp),
            "baseline_temp": float(baseline_temp),
        })

    # Add sensor noise
    scene += rng.normal(0, config.noise_std, (H, W))

    return scene.astype(np.float32), annotations
