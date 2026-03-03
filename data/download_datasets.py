"""
data/download_datasets.py
=========================
Downloads and prepares real thermal datasets for ThermalGuard AI.

Datasets:
  1. FLIR ADAS v2 (Kaggle) — 26,442 annotated thermal frames
  2. Mendeley Transformer Thermal — 255 industrial thermal images
  3. Synthetic (built-in) — 5,000+ generated thermal scenes

Usage:
    python data/download_datasets.py --all
    python data/download_datasets.py --synthetic-only
    python data/download_datasets.py --flir
    python data/download_datasets.py --mendeley
"""

import argparse
import logging
import os
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_ROOT = Path(__file__).parent
SYNTH_DIR = DATA_ROOT / "synthetic"
FLIR_DIR = DATA_ROOT / "flir_adas"
MENDELEY_DIR = DATA_ROOT / "mendeley_transformer"


def download_flir_adas():
    """
    Download FLIR ADAS v2 dataset from Kaggle.

    Prerequisites:
        1. pip install kaggle
        2. Place kaggle.json in ~/.kaggle/ (or C:\\Users\\<you>\\.kaggle\\)
           Get it from: https://www.kaggle.com/settings → API → Create New Token
    """
    logger.info("=" * 60)
    logger.info("FLIR ADAS v2 Dataset (Kaggle)")
    logger.info("=" * 60)

    try:
        import kaggle
    except ImportError:
        logger.error(
            "Kaggle library not installed. Run:\n"
            "  pip install kaggle\n"
            "Then place your kaggle.json in ~/.kaggle/"
        )
        return False
    except OSError as e:
        if "kaggle.json" in str(e):
            logger.error(
                "Kaggle API credentials not found.\n"
                "  1. Go to https://www.kaggle.com/settings\n"
                "  2. Scroll to API → Create New API Token\n"
                "  3. Save kaggle.json to:\n"
                f"     Windows: C:\\Users\\{os.environ.get('USERNAME', '<you>')}\\{'.kaggle'}\\kaggle.json\n"
                "     Linux: ~/.kaggle/kaggle.json"
            )
            return False

    FLIR_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading FLIR ADAS v2 from Kaggle (~5 GB)...")
    logger.info("This may take 10-30 minutes depending on your connection.")

    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()

        # The dataset slug on Kaggle
        api.dataset_download_files(
            "deepnewbie/flir-thermal-images-dataset",
            path=str(FLIR_DIR),
            unzip=True,
        )
        logger.info(f"✓ FLIR ADAS downloaded to {FLIR_DIR}")

        # Count files
        count = sum(1 for f in FLIR_DIR.rglob("*") if f.is_file() and f.suffix in {".jpg", ".jpeg", ".png"})
        logger.info(f"  Total thermal images: {count}")
        return True

    except Exception as e:
        logger.error(f"Download failed: {e}")
        logger.info(
            "\nManual download instructions:\n"
            "  1. Go to: https://www.kaggle.com/datasets/deepnewbie/flir-thermal-images-dataset\n"
            "  2. Click 'Download' (requires Kaggle account)\n"
            f"  3. Extract to: {FLIR_DIR}\n"
        )
        return False


def download_mendeley_transformer():
    """
    Download Mendeley transformer thermal dataset.

    255 thermal images of 1-phase dry type transformers with
    8 short-circuit fault conditions + 1 healthy condition.
    """
    logger.info("=" * 60)
    logger.info("Mendeley Transformer Thermal Dataset")
    logger.info("=" * 60)

    MENDELEY_DIR.mkdir(parents=True, exist_ok=True)

    # Mendeley Data doesn't have a simple direct download API.
    # Provide manual instructions.
    logger.info(
        "This dataset requires manual download:\n"
        "\n"
        "  1. Go to: https://data.mendeley.com/datasets/yjckxhkwf3/1\n"
        "     Title: 'Thermal Images dataset, Transformer, 1 phase dry type'\n"
        "\n"
        "  2. Click 'Download All' (it's a .rar file, ~50 MB)\n"
        "\n"
        f"  3. Extract to: {MENDELEY_DIR}\n"
        "\n"
        "  Dataset contents:\n"
        "    - 255 thermal images across 9 conditions\n"
        "    - 8 short-circuit failure types + 1 healthy\n"
        "    - Captured with Dali-tech T4/T8 IR camera\n"
        "    - Ideal for severity classification training\n"
    )
    return False  # manual download needed


def generate_synthetic_data(
    n_train: int = 4000,
    n_val: int = 500,
    n_test: int = 500,
    img_size: int = 640,
):
    """
    Generate large synthetic thermal dataset using thermaltools.

    Creates annotated thermal scenes with bounding boxes for:
    - Component detection training (YOLO format)
    - Severity classification training
    - Anomaly segmentation masks
    """
    logger.info("=" * 60)
    logger.info(f"Generating Synthetic Dataset ({n_train + n_val + n_test} images)")
    logger.info("=" * 60)

    # Add project root to path
    project_root = Path(__file__).parent.parent
    sys.path.insert(0, str(project_root))

    from thermaltools.radiometric import generate_synthetic_thermal, SyntheticSceneConfig
    import numpy as np
    import csv
    import json

    for split, n_images in [("train", n_train), ("val", n_val), ("test", n_test)]:
        split_dir = SYNTH_DIR / split / "images"
        label_dir = SYNTH_DIR / split / "labels"
        split_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        logger.info(f"  Generating {split}: {n_images} images...")

        # Severity labels CSV
        severity_csv_path = SYNTH_DIR / split / "severity_labels.csv"
        severity_rows = []

        for i in range(n_images):
            # Vary parameters for diversity
            seed = 42 + i + (0 if split == "train" else 10000 if split == "val" else 20000)
            rng = np.random.RandomState(seed)

            n_components = rng.randint(2, 7)
            anomaly_prob = rng.uniform(0.1, 0.8)
            ambient = rng.uniform(18.0, 35.0)
            delta_low = rng.uniform(5.0, 15.0)
            delta_high = rng.uniform(25.0, 60.0)

            config = SyntheticSceneConfig(
                height=img_size,
                width=img_size,
                background_temp=ambient,
                num_components=n_components,
                anomaly_probability=anomaly_prob,
                hot_spot_delta_range=(delta_low, delta_high),
                noise_std=rng.uniform(0.1, 0.5),
            )

            thermal_map, annotations = generate_synthetic_thermal(
                config=config,
                seed=seed,
            )

            # Save thermal map as .npy (preserves float temperatures)
            npy_path = split_dir / f"thermal_{i:05d}.npy"
            np.save(npy_path, thermal_map.astype(np.float32))

            # Save YOLO-format labels
            yolo_lines = []
            component_types = [
                "motor", "transformer", "bearing", "electrical_panel",
                "pump", "compressor", "circuit_breaker", "server_rack", "pipe", "other",
            ]

            max_temp = float(np.max(thermal_map))
            max_delta = max_temp - ambient
            n_anomalous = sum(1 for a in annotations if a.get("is_anomaly", False))

            for ann in annotations:
                bbox = ann["bbox"]  # [x1, y1, x2, y2] in pixels
                # Convert to YOLO format: cx, cy, w, h (normalized 0-1)
                x1, y1, x2, y2 = bbox
                cx = (x1 + x2) / 2 / img_size
                cy = (y1 + y2) / 2 / img_size
                w = (x2 - x1) / img_size
                h = (y2 - y1) / img_size

                # Assign class based on component index
                class_id = i % len(component_types)
                yolo_lines.append(f"{class_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

            label_path = label_dir / f"thermal_{i:05d}.txt"
            label_path.write_text("\n".join(yolo_lines))

            # Determine severity for this image
            if n_anomalous == 0 or max_delta < 10:
                severity = 0  # normal
            elif max_delta < 20:
                severity = 1  # warning
            elif max_delta < 40:
                severity = 2  # critical
            else:
                severity = 3  # emergency

            severity_rows.append({
                "filename": f"thermal_{i:05d}.npy",
                "max_temp": round(max_temp, 2),
                "ambient_temp": round(ambient, 2),
                "delta_t": round(max_delta, 2),
                "n_components": n_components,
                "n_anomalous": n_anomalous,
                "severity": severity,
            })

            if (i + 1) % 500 == 0:
                logger.info(f"    {i + 1}/{n_images} done")

        # Write severity CSV
        with open(severity_csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=severity_rows[0].keys())
            writer.writeheader()
            writer.writerows(severity_rows)

        logger.info(f"  ✓ {split}: {n_images} images saved to {split_dir}")

    # Write YOLO data.yaml
    component_types = [
        "motor", "transformer", "bearing", "electrical_panel",
        "pump", "compressor", "circuit_breaker", "server_rack", "pipe", "other",
    ]
    yaml_content = (
        f"path: {SYNTH_DIR.resolve()}\n"
        f"train: train/images\n"
        f"val: val/images\n"
        f"test: test/images\n"
        f"nc: {len(component_types)}\n"
        f"names: {component_types}\n"
    )
    (SYNTH_DIR / "data.yaml").write_text(yaml_content)
    logger.info(f"  ✓ data.yaml written to {SYNTH_DIR / 'data.yaml'}")

    # Summary
    total = n_train + n_val + n_test
    logger.info(f"\n  SYNTHETIC DATASET COMPLETE")
    logger.info(f"  Total images: {total}")
    logger.info(f"  Train: {n_train} | Val: {n_val} | Test: {n_test}")
    logger.info(f"  Location: {SYNTH_DIR}")
    return True


def print_data_summary():
    """Print summary of all available data."""
    logger.info("\n" + "=" * 60)
    logger.info("DATA SUMMARY")
    logger.info("=" * 60)

    for name, path in [
        ("Synthetic", SYNTH_DIR),
        ("FLIR ADAS", FLIR_DIR),
        ("Mendeley Transformer", MENDELEY_DIR),
    ]:
        if path.exists():
            n_files = sum(
                1 for f in path.rglob("*")
                if f.is_file() and f.suffix in {".npy", ".jpg", ".jpeg", ".png", ".bmp", ".tif"}
            )
            total_mb = sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / (1024 * 1024)
            logger.info(f"  {name:25s} {n_files:6d} images  ({total_mb:.1f} MB)")
        else:
            logger.info(f"  {name:25s} NOT DOWNLOADED")


def main():
    parser = argparse.ArgumentParser(description="Download and generate thermal datasets")
    parser.add_argument("--all", action="store_true", help="Download all datasets")
    parser.add_argument("--flir", action="store_true", help="Download FLIR ADAS from Kaggle")
    parser.add_argument("--mendeley", action="store_true", help="Instructions for Mendeley dataset")
    parser.add_argument("--synthetic-only", action="store_true", help="Generate synthetic data only")
    parser.add_argument("--n-train", type=int, default=4000, help="Number of synthetic training images")
    parser.add_argument("--n-val", type=int, default=500, help="Number of synthetic validation images")
    parser.add_argument("--n-test", type=int, default=500, help="Number of synthetic test images")
    args = parser.parse_args()

    if not any([args.all, args.flir, args.mendeley, args.synthetic_only]):
        # Default: generate synthetic
        args.synthetic_only = True

    if args.all or args.synthetic_only:
        generate_synthetic_data(args.n_train, args.n_val, args.n_test)

    if args.all or args.flir:
        download_flir_adas()

    if args.all or args.mendeley:
        download_mendeley_transformer()

    print_data_summary()


if __name__ == "__main__":
    main()
