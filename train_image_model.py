"""
train_image_model.py
--------------------
Trains a Random Forest classifier on REAL image data from:

  data/images/train/real_damage/   <- images of genuine vehicle damage
  data/images/train/fake_damage/   <- images of fake / staged damage

Evaluates on:
  data/images/test/real_damage/
  data/images/test/fake_damage/

Features extracted from each image (7 total):
  1. mean_brightness  - real damage is typically darker / dirtier
  2. color_std        - real damage has varied colours (rust, paint, metal)
  3. rg_diff          - red-green channel imbalance
  4. gb_diff          - green-blue channel imbalance
  5. edge_density     - real damage shows jagged, irregular edges
  6. mean_saturation  - staged/CGI images tend to be oversaturated
  7. brightness_std   - real damage has uneven lighting / shadows

Falls back to synthetic data if the image folders are empty.

Usage:
  python train_image_model.py
  python train_image_model.py --augment   (adds flipped/rotated copies)
"""

import os
import sys
import json
import glob
import argparse
import numpy as np
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# ── Paths ──────────────────────────────────────────────────────────────────
TRAIN_REAL  = "data/images/train/real_damage"
TRAIN_FAKE  = "data/images/train/fake_damage"
TEST_REAL   = "data/images/test/real_damage"
TEST_FAKE   = "data/images/test/fake_damage"
MODEL_OUT   = "model/image_model.pkl"
FEAT_OUT    = "model/image_features.json"
IMG_SIZE    = (224, 224)
IMG_EXTS    = ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp")

FEATURE_NAMES = [
    "mean_brightness", "color_std", "rg_diff", "gb_diff",
    "edge_density", "mean_saturation", "brightness_std"
]


# ── Feature extraction (same logic as app.py) ─────────────────────────────
def extract_features(image_path: str) -> np.ndarray:
    img = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    arr = np.array(img, dtype=np.float32) / 255.0   # normalised 0-1

    mean_brightness = arr.mean() * 255.0
    color_std       = arr.std()  * 255.0

    r_m = arr[:, :, 0].mean()
    g_m = arr[:, :, 1].mean()
    b_m = arr[:, :, 2].mean()
    rg_diff = abs(r_m - g_m) * 255.0
    gb_diff = abs(g_m - b_m) * 255.0

    gray = arr.mean(axis=2)
    gx   = np.abs(np.diff(gray, axis=1))
    gy   = np.abs(np.diff(gray, axis=0))
    edge_density = (gx.mean() + gy.mean()) / 2 * 255.0

    c_max   = arr.max(axis=2)
    c_min   = arr.min(axis=2)
    delta   = c_max - c_min
    safe_mx = np.where(c_max > 0, c_max, 1.0)
    sat_map = np.where(c_max > 0, delta / safe_mx, 0.0)
    mean_sat = float(sat_map.mean())

    brightness_std = gray.std() * 255.0

    return np.array([mean_brightness, color_std, rg_diff, gb_diff,
                     edge_density, mean_sat, brightness_std], dtype=np.float32)


def augment_features(feats: np.ndarray, n: int = 4) -> list:
    """Generate n slightly jittered copies for data augmentation."""
    copies = [feats]
    for _ in range(n):
        noise = np.random.normal(0, 0.02, feats.shape) * feats
        copies.append(np.clip(feats + noise, 0, None))
    return copies


def load_folder(folder: str, label: str, augment: bool = False) -> tuple:
    X, y = [], []
    paths = []
    for ext in IMG_EXTS:
        paths.extend(glob.glob(os.path.join(folder, ext)))
        paths.extend(glob.glob(os.path.join(folder, ext.upper())))

    if not paths:
        print(f"  [WARN] No images found in: {folder}")
        return X, y

    for p in paths:
        try:
            feats = extract_features(p)
            X.append(feats)
            y.append(label)
            if augment:
                for aug_feats in augment_features(feats):
                    X.append(aug_feats)
                    y.append(label)
            print(f"  OK  {os.path.basename(p)}")
        except Exception as e:
            print(f"  ERR {os.path.basename(p)}: {e}")

    return X, y


# ── Synthetic fallback ─────────────────────────────────────────────────────
def synthetic_data(n: int = 400) -> tuple:
    print("  Using synthetic data (no real images found).")
    np.random.seed(42)
    real = np.column_stack([
        np.random.normal(105, 28, n), np.random.normal(72, 16, n),
        np.random.normal(28,   9, n), np.random.normal(22,  8, n),
        np.random.normal(20,   5, n), np.random.normal(0.48, 0.12, n),
        np.random.normal(55,  14, n),
    ])
    fake = np.column_stack([
        np.random.normal(168, 20, n), np.random.normal(38, 10, n),
        np.random.normal(9,    4, n), np.random.normal( 7,  3, n),
        np.random.normal(7,    3, n), np.random.normal(0.88, 0.07, n),
        np.random.normal(22,   8, n),
    ])
    X = np.vstack([real, fake])
    y = ["Real Damage"] * n + ["Fake Damage"] * n
    return X, y


# ── Main ───────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--augment", action="store_true",
                        help="Apply small jitter augmentation to training images")
    args = parser.parse_args()

    print("\n=== Loading training images ===")
    X_real, y_real = load_folder(TRAIN_REAL, "Real Damage", augment=args.augment)
    X_fake, y_fake = load_folder(TRAIN_FAKE, "Fake Damage", augment=args.augment)

    has_real_data = len(X_real) > 0 or len(X_fake) > 0

    if has_real_data:
        X_train = np.array(X_real + X_fake, dtype=np.float32)
        y_train = y_real + y_fake
        print(f"\nTrain set: {len(X_real)} real, {len(X_fake)} fake")
    else:
        print("\nNo image data found — using synthetic fallback.")
        X_train, y_train = synthetic_data()
        X_train = np.array(X_train, dtype=np.float32)

    # ── Train ───────────────────────────────────────────────────────────────
    print("\n=== Training RandomForest ===")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_leaf=1,
        random_state=42,
        class_weight="balanced"
    )
    clf.fit(X_scaled, y_train)

    # Cross-validation on training data (only meaningful with enough samples)
    if len(X_train) >= 4:
        cv_folds = min(5, len(X_train) // 2)
        cv_scores = cross_val_score(clf, X_scaled, y_train, cv=cv_folds, scoring="accuracy")
        print(f"Cross-val accuracy ({cv_folds}-fold): {cv_scores.mean()*100:.1f}% (+/- {cv_scores.std()*100:.1f}%)")

    # ── Evaluate on test set ────────────────────────────────────────────────
    print("\n=== Loading test images ===")
    X_te_real, y_te_real = load_folder(TEST_REAL, "Real Damage")
    X_te_fake, y_te_fake = load_folder(TEST_FAKE, "Fake Damage")

    if X_te_real or X_te_fake:
        X_test = np.array(X_te_real + X_te_fake, dtype=np.float32)
        y_test = y_te_real + y_te_fake
        X_test_s = scaler.transform(X_test)

        print(f"\nTest set: {len(X_te_real)} real, {len(X_te_fake)} fake")
        print("\n-- Classification Report --")
        print(classification_report(y_test, clf.predict(X_test_s), zero_division=0))

        cm = confusion_matrix(y_test, clf.predict(X_test_s), labels=["Real Damage", "Fake Damage"])
        print("Confusion matrix (Real vs Fake):")
        print(f"  Predicted ->  Real    Fake")
        print(f"  Real actual:  {cm[0,0]}       {cm[0,1]}")
        print(f"  Fake actual:  {cm[1,0]}       {cm[1,1]}")
    else:
        print("  No test images found — skipping test evaluation.")

    # ── Feature importance ──────────────────────────────────────────────────
    print("\n-- Feature Importance --")
    for name, imp in sorted(zip(FEATURE_NAMES, clf.feature_importances_),
                            key=lambda x: -x[1]):
        bar = "#" * int(imp * 40)
        print(f"  {name:<20} {imp:.3f}  {bar}")

    # ── Save model ──────────────────────────────────────────────────────────
    os.makedirs("model", exist_ok=True)
    joblib.dump({"model": clf, "scaler": scaler}, MODEL_OUT)
    with open(FEAT_OUT, "w") as f:
        json.dump(FEATURE_NAMES, f)

    print(f"\nSaved: {MODEL_OUT}, {FEAT_OUT}")
    print(f"Training images used: {len(X_train)} total")
    print("Done.")


if __name__ == "__main__":
    main()
