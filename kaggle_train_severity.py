"""
ThermalGuard AI — Severity Classifier Training (Kaggle GPU)
=============================================================
Run this AFTER the detector notebook, or in a separate notebook.
Make sure FLIR ADAS dataset is added as input.
"""

import json
import numpy as np
from pathlib import Path
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report, f1_score
import joblib

# ---- Find FLIR thermal dirs ----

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

if thermal_train is None:
    for d in KAGGLE_INPUT.rglob("images_thermal_train"):
        if d.is_dir():
            thermal_train = d
    for d in KAGGLE_INPUT.rglob("images_thermal_val"):
        if d.is_dir():
            thermal_val = d

if thermal_train is None:
    print("Directory tree:")
    for p in KAGGLE_INPUT.rglob("*"):
        if p.is_dir():
            print(f"  {p}")
    raise FileNotFoundError("FLIR thermal train directory not found")

print(f"Thermal train: {thermal_train}")
print(f"Thermal val:   {thermal_val}")

# ---- Extract Features from FLIR Images ----

from PIL import Image


def extract_features_from_split(coco_dir, max_images=5000):
    coco_path = coco_dir / "coco.json"
    with open(coco_path) as f:
        data = json.load(f)

    id_to_img = {img["id"]: img for img in data["images"]}
    img_anns = defaultdict(list)
    for ann in data["annotations"]:
        img_anns[ann["image_id"]].append(ann)

    features = []
    count = 0

    for img_id, img_info in id_to_img.items():
        if count >= max_images:
            break

        src = coco_dir / img_info["file_name"]
        if not src.exists():
            continue

        try:
            img = np.array(Image.open(src).convert("L"), dtype=np.float32)
        except Exception:
            continue

        anns = img_anns.get(img_id, [])

        global_max = float(np.max(img))
        global_min = float(np.min(img))
        global_mean = float(np.mean(img))
        global_std = float(np.std(img))
        dynamic_range = global_max - global_min

        gy, gx = np.gradient(img)
        grad_mag = np.sqrt(gx**2 + gy**2)
        max_gradient = float(np.max(grad_mag))
        mean_gradient = float(np.mean(grad_mag))

        n_objects = len(anns)
        total_bbox_area = 0
        max_bbox_intensity = 0

        for ann in anns:
            bx, by, bw, bh = [int(v) for v in ann["bbox"]]
            bx2 = min(bx + bw, img.shape[1])
            by2 = min(by + bh, img.shape[0])
            bx = max(0, bx)
            by = max(0, by)
            if bx2 > bx and by2 > by:
                roi = img[by:by2, bx:bx2]
                total_bbox_area += bw * bh
                roi_max = float(np.max(roi))
                if roi_max > max_bbox_intensity:
                    max_bbox_intensity = roi_max

        bbox_area_ratio = total_bbox_area / (img.shape[0] * img.shape[1])

        threshold_95 = np.percentile(img, 95)
        hot_pixel_ratio = float(np.mean(img > threshold_95))

        ambient_proxy = np.percentile(img, 25)
        delta_from_ambient = global_max - ambient_proxy

        feat = [
            global_max, global_min, global_mean, global_std,
            dynamic_range, max_gradient, mean_gradient,
            n_objects, bbox_area_ratio, max_bbox_intensity,
            hot_pixel_ratio, delta_from_ambient,
        ]
        features.append(feat)
        count += 1

        if count % 1000 == 0:
            print(f"  {count} images processed...")

    return np.array(features, dtype=np.float32)


FEATURE_NAMES = [
    "max_intensity", "min_intensity", "mean_intensity", "std_intensity",
    "dynamic_range", "max_gradient", "mean_gradient",
    "n_objects", "bbox_area_ratio", "max_bbox_intensity",
    "hot_pixel_ratio", "delta_from_ambient",
]

print("\nExtracting features from TRAIN images...")
X_train = extract_features_from_split(thermal_train, max_images=8000)
print(f"  Train: {X_train.shape[0]} samples, {X_train.shape[1]} features")

print("\nExtracting features from VAL images...")
if thermal_val:
    X_val = extract_features_from_split(thermal_val, max_images=1200)
else:
    X_val = None

# ---- Assign severity labels using ADAPTIVE percentile-based thresholds ----
# FLIR ADAS pixels are 0-255 grayscale, NOT actual temperatures.
# We compute a composite "severity score" and use percentiles
# to create a roughly balanced 4-class split.

severity_names = ["normal", "warning", "critical", "emergency"]

def compute_severity_score(X):
    """Compute a continuous severity score from features."""
    max_int = X[:, 0]       # max_intensity (0-255)
    dyn_range = X[:, 4]     # dynamic_range
    max_grad = X[:, 5]      # max_gradient
    n_obj = X[:, 7]         # n_objects
    hot_pix = X[:, 10]      # hot_pixel_ratio

    def norm(x):
        mn, mx = x.min(), x.max()
        return (x - mn) / (mx - mn + 1e-8)

    score = (0.3 * norm(max_int)
             + 0.2 * norm(dyn_range)
             + 0.2 * norm(max_grad)
             + 0.15 * norm(n_obj)
             + 0.15 * norm(hot_pix))
    return score


# Compute score on train, derive thresholds from train distribution
train_score = compute_severity_score(X_train)
p25 = float(np.percentile(train_score, 25))
p50 = float(np.percentile(train_score, 50))
p75 = float(np.percentile(train_score, 75))
print(f"\nSeverity score thresholds (from train): p25={p25:.4f}, p50={p50:.4f}, p75={p75:.4f}")


def assign_labels(score, t25, t50, t75):
    """Assign 4-class labels using fixed thresholds."""
    labels = np.zeros(len(score), dtype=int)
    labels[score >= t25] = 1  # warning
    labels[score >= t50] = 2  # critical
    labels[score >= t75] = 3  # emergency
    return labels


y_train = assign_labels(train_score, p25, p50, p75)

if X_val is not None:
    val_score = compute_severity_score(X_val)
    y_val = assign_labels(val_score, p25, p50, p75)
else:
    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.15, random_state=42, stratify=y_train
    )

print(f"  Val: {X_val.shape[0]} samples")

print("\nClass distribution (train):")
for label, count in sorted(Counter(y_train).items()):
    print(f"  {severity_names[label]:12s}: {count:5d}")
print("\nClass distribution (val):")
for label, count in sorted(Counter(y_val).items()):
    print(f"  {severity_names[label]:12s}: {count:5d}")

# ---- Train Models ----

print("\n" + "=" * 60)
print("  TRAINING SEVERITY CLASSIFIERS")
print("=" * 60)

# Use explicit labels list so classification_report never mismatches
all_labels = [0, 1, 2, 3]

rf = RandomForestClassifier(
    n_estimators=300, max_depth=15, min_samples_split=5,
    min_samples_leaf=2, class_weight="balanced",
    random_state=42, n_jobs=-1,
)
print("\n1. Random Forest...")
cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="f1_macro")
print(f"   CV F1 (macro): {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_val)
print(classification_report(y_val, y_pred_rf, labels=all_labels,
                            target_names=severity_names, digits=4,
                            zero_division=0))

gb = GradientBoostingClassifier(
    n_estimators=200, max_depth=8, learning_rate=0.1,
    min_samples_split=5, subsample=0.8, random_state=42,
)
print("2. Gradient Boosting...")
cv_scores_gb = cross_val_score(gb, X_train, y_train, cv=5, scoring="f1_macro")
print(f"   CV F1 (macro): {cv_scores_gb.mean():.4f} +/- {cv_scores_gb.std():.4f}")
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_val)
print(classification_report(y_val, y_pred_gb, labels=all_labels,
                            target_names=severity_names, digits=4,
                            zero_division=0))

print("Feature Importance (RF):")
for name, imp in sorted(zip(FEATURE_NAMES, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {name:25s}: {imp:.4f}")

# ---- Save Best Model ----

output_dir = WORK_DIR / "weights"
output_dir.mkdir(exist_ok=True)

f1_rf = f1_score(y_val, y_pred_rf, average="macro", zero_division=0)
f1_gb = f1_score(y_val, y_pred_gb, average="macro", zero_division=0)

best_model = rf if f1_rf >= f1_gb else gb
best_name = "RandomForest" if f1_rf >= f1_gb else "GradientBoosting"
best_f1 = max(f1_rf, f1_gb)

# Save model + thresholds so inference can reuse the same scoring
model_data = {
    "model": best_model,
    "feature_names": FEATURE_NAMES,
    "class_names": severity_names,
    "val_f1_macro": best_f1,
    "model_type": best_name,
    "score_thresholds": {"p25": p25, "p50": p50, "p75": p75},
}

save_path = output_dir / "severity_rf.joblib"
joblib.dump(model_data, save_path)
print(f"\nBest model: {best_name} (F1={best_f1:.4f})")
print(f"Saved to: {save_path}")
print(f"Size: {save_path.stat().st_size / 1024:.1f} KB")

print("\n" + "=" * 60)
print("  DONE! Download severity_rf.joblib from")
print("  /kaggle/working/thermalguard/weights/")
print("  Place in: models/severity/weights/")
print("=" * 60)
