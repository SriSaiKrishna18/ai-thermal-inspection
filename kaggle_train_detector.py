"""
ThermalGuard AI — YOLOv8 Thermal Detector Training (Kaggle GPU)
================================================================
Copy-paste this into a Kaggle notebook cell and run.
Make sure FLIR ADAS dataset is added as input and GPU is enabled.
"""

# IMPORTANT: Run this line first in a separate cell!
# !pip install ultralytics --quiet

import subprocess, sys
try:
    from ultralytics import YOLO
except ModuleNotFoundError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "-q"])
    from ultralytics import YOLO

import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import torch
print(f"PyTorch: {torch.__version__}")
print(f"CUDA: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---- Find FLIR thermal dirs by searching for coco.json ----

KAGGLE_INPUT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working/thermalguard")
WORK_DIR.mkdir(parents=True, exist_ok=True)

print("Searching for FLIR dataset...")
thermal_train = None
thermal_val = None

for coco_file in KAGGLE_INPUT.rglob("coco.json"):
    parent = coco_file.parent
    name = parent.name.lower()
    print(f"  Found coco.json in: {parent}")
    if "thermal" in name and "train" in name:
        thermal_train = parent
    elif "thermal" in name and "val" in name:
        thermal_val = parent

if thermal_train is None or thermal_val is None:
    for d in KAGGLE_INPUT.rglob("images_thermal_train"):
        if d.is_dir():
            thermal_train = d
    for d in KAGGLE_INPUT.rglob("images_thermal_val"):
        if d.is_dir():
            thermal_val = d

if thermal_train is None:
    print("\nERROR: Could not find thermal train data!")
    print("Directory tree:")
    for p in KAGGLE_INPUT.rglob("*"):
        if p.is_dir():
            print(f"  {p}")
    raise FileNotFoundError("FLIR thermal train directory not found")

print(f"\nThermal train: {thermal_train}")
print(f"Thermal val:   {thermal_val}")

assert (thermal_train / "coco.json").exists(), f"No coco.json in {thermal_train}"
if thermal_val:
    assert (thermal_val / "coco.json").exists(), f"No coco.json in {thermal_val}"

# ---- COCO to YOLO Conversion ----

YOLO_DIR = WORK_DIR / "flir_yolo"

FLIR_TO_YOLO = {
    "person": 0, "car": 1, "bike": 2, "motor": 3,
    "bus": 4, "truck": 5, "light": 6, "sign": 7,
    "other vehicle": 8, "hydrant": 9, "dog": 10,
    "deer": 11, "skateboard": 12, "stroller": 13,
}
CLASS_NAMES = list(FLIR_TO_YOLO.keys())


def convert_coco_to_yolo(coco_dir, split_name):
    coco_path = coco_dir / "coco.json"
    with open(coco_path) as f:
        data = json.load(f)

    cat_id_to_name = {c["id"]: c["name"] for c in data["categories"]}
    cat_id_to_yolo = {
        fid: FLIR_TO_YOLO[name]
        for fid, name in cat_id_to_name.items()
        if name in FLIR_TO_YOLO
    }

    img_annotations = defaultdict(list)
    for ann in data["annotations"]:
        if ann["category_id"] in cat_id_to_yolo:
            img_annotations[ann["image_id"]].append(ann)

    id_to_img = {img["id"]: img for img in data["images"]}

    img_out = YOLO_DIR / "images" / split_name
    lbl_out = YOLO_DIR / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    count = 0
    for img_id, img_info in id_to_img.items():
        anns = img_annotations.get(img_id, [])
        if not anns:
            continue

        src = coco_dir / img_info["file_name"]
        if not src.exists():
            continue

        safe_name = src.stem + ".jpg"
        dst = img_out / safe_name
        if not dst.exists():
            try:
                dst.symlink_to(src)
            except OSError:
                shutil.copy2(src, dst)

        w, h = img_info["width"], img_info["height"]
        lines = []
        for ann in anns:
            cls = cat_id_to_yolo[ann["category_id"]]
            bx, by, bw, bh = ann["bbox"]
            cx = max(0, min(1, (bx + bw/2) / w))
            cy = max(0, min(1, (by + bh/2) / h))
            nw = max(0, min(1, bw / w))
            nh = max(0, min(1, bh / h))
            lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")

        (lbl_out / safe_name.replace(".jpg", ".txt")).write_text("\n".join(lines))
        count += 1

        if count % 2000 == 0:
            print(f"    {count} images...")

    print(f"  {split_name}: {count} images converted")
    return count


print("\nConverting COCO to YOLO format...")
train_count = convert_coco_to_yolo(thermal_train, "train")
val_count = 0
if thermal_val:
    val_count = convert_coco_to_yolo(thermal_val, "val")

data_yaml = YOLO_DIR / "data.yaml"
data_yaml.write_text(
    f"path: {YOLO_DIR}\n"
    f"train: images/train\n"
    f"val: images/val\n"
    f"nc: {len(CLASS_NAMES)}\n"
    f"names: {CLASS_NAMES}\n"
)
print(f"data.yaml written. Total: {train_count} train + {val_count} val")

# ---- Train YOLOv8n ----

model = YOLO("yolov8n.pt")
print(f"\nLoaded yolov8n.pt (COCO pretrained)")
print(f"Training on {train_count} thermal images with GPU...")

results = model.train(
    data=str(data_yaml),
    epochs=50,
    batch=16,
    imgsz=640,
    device=0 if torch.cuda.is_available() else "cpu",
    patience=10,
    optimizer="SGD",
    lr0=0.01,
    weight_decay=0.0005,
    warmup_epochs=3,
    hsv_h=0.0,
    hsv_s=0.0,
    hsv_v=0.1,
    degrees=5.0,
    translate=0.1,
    scale=0.3,
    flipud=0.2,
    fliplr=0.5,
    mosaic=0.5,
    mixup=0.0,
    project=str(WORK_DIR / "runs"),
    name="thermal_yolov8n_gpu",
    exist_ok=True,
    save=True,
    save_period=10,
    plots=True,
    verbose=True,
)

# ---- Validate & Report ----

print("\n" + "=" * 60)
print("  VALIDATION RESULTS")
print("=" * 60)

metrics = model.val()
print(f"  mAP@0.5:      {metrics.box.map50:.4f}")
print(f"  mAP@0.5:0.95: {metrics.box.map:.4f}")
print(f"  Precision:     {metrics.box.mp:.4f}")
print(f"  Recall:        {metrics.box.mr:.4f}")

if hasattr(metrics.box, "ap50") and metrics.box.ap50 is not None:
    print("\n  Per-class AP@0.5:")
    for i, ap in enumerate(metrics.box.ap50):
        if i < len(CLASS_NAMES):
            print(f"    {CLASS_NAMES[i]:20s}: {ap:.4f}")

# ---- Save Weights ----

output_dir = WORK_DIR / "weights"
output_dir.mkdir(exist_ok=True)

best_pt = WORK_DIR / "runs" / "thermal_yolov8n_gpu" / "weights" / "best.pt"
if best_pt.exists():
    shutil.copy2(best_pt, output_dir / "detector_best.pt")
    print(f"\nBest weights: {output_dir / 'detector_best.pt'}")
    print(f"Size: {best_pt.stat().st_size / 1024 / 1024:.1f} MB")

last_pt = WORK_DIR / "runs" / "thermal_yolov8n_gpu" / "weights" / "last.pt"
if last_pt.exists():
    shutil.copy2(last_pt, output_dir / "detector_last.pt")

try:
    onnx_path = model.export(format="onnx", imgsz=640, simplify=True)
    shutil.copy2(onnx_path, output_dir / "detector.onnx")
    print(f"ONNX model: {output_dir / 'detector.onnx'}")
except Exception as e:
    print(f"ONNX export failed: {e}")

print("\n" + "=" * 60)
print("  DONE! Download from /kaggle/working/thermalguard/weights/")
print("  detector_best.pt -> models/detector/weights/")
print("=" * 60)
