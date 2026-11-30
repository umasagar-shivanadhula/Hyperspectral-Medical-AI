"""
Demo mode: train small models on SYNTHETIC data, no dataset download needed.

Usage:
    pip install -r backend/requirements.txt
    python demo.py
    python run.py

The models and results only show that the pipeline works end to end.
They say nothing about real medical accuracy.
"""

import sys
import warnings

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config.config import (
    N_INFORMATIVE_BANDS, N_PCA_PERF, N_PCA_TUMOR, PATCH_SIZE, PROJECT_ROOT,
    STRIDE, STRIDE_PERF, TRAINED_MODELS_DIR,
)
from ml_pipeline.prediction.predict import (
    PERFUSION_CLASSES, TUMOR_CLASSES, _build_feature_matrix,
)
from ml_pipeline.preprocessing.patch_extraction import select_informative_bands
from ml_pipeline.preprocessing.radiometric import apply_radiometric_correction

# scikit-learn notice about SVC(probability=True); harmless here
warnings.filterwarnings("ignore", category=FutureWarning)

SAMPLES_DIR = PROJECT_ROOT / "demo_samples"
BANDS = 16
SIZE = 96
CUBES_PER_CLASS = 12

TASKS = {
    "tumor":     (TUMOR_CLASSES,     STRIDE,      N_PCA_TUMOR),
    "perfusion": (PERFUSION_CLASSES, STRIDE_PERF, N_PCA_PERF),
}


def make_cube(class_idx, n_classes, rng):
    """Synthetic (H, W, B) cube. Each class gets a differently placed absorption dip."""
    x = np.linspace(0, 1, BANDS)
    centre = (class_idx + 1) / (n_classes + 1) + rng.normal(0, 0.03)
    spectrum = 0.7 - rng.uniform(0.25, 0.4) * np.exp(-((x - centre) ** 2) / 0.02)
    texture = 1 + rng.normal(0, 0.03 + 0.03 * class_idx, (SIZE, SIZE, 1))
    noise = rng.normal(0, 0.02, (SIZE, SIZE, BANDS))
    return np.clip(spectrum * texture + noise, 0, 1).astype(np.float32)


def features_for(cube, stride):
    """Same preprocessing and feature code that inference uses."""
    cube = apply_radiometric_correction(cube)
    cube = select_informative_bands(cube, n_bands=N_INFORMATIVE_BANDS)
    return _build_feature_matrix(cube, PATCH_SIZE, stride)


def refuse_to_overwrite_real_models(task):
    path = TRAINED_MODELS_DIR / f"{task}_scaler.pkl"
    if path.exists() and not getattr(joblib.load(path), "demo_mode_", False):
        sys.exit(f"Real {task} models found in {TRAINED_MODELS_DIR}. "
                 "Demo mode will not overwrite them. Move them elsewhere first.")


def train(task):
    classes, stride, n_pca = TASKS[task]
    rng = np.random.default_rng(42)
    features, labels = [], []
    for class_idx in range(len(classes)):
        for _ in range(CUBES_PER_CLASS):
            f = features_for(make_cube(class_idx, len(classes), rng), stride)
            features.append(f)
            labels += [class_idx] * len(f)
    X, y = np.vstack(features), np.array(labels)

    scaler = StandardScaler().fit(X)
    scaler.demo_mode_ = True  # travels with the model, so results get labelled
    X_scaled = scaler.transform(X)
    pca = PCA(n_components=min(n_pca, *X.shape), random_state=42).fit(X_scaled)
    X_pca = pca.transform(X_scaled)

    rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_pca, y)
    svm = SVC(probability=True, random_state=42).fit(X_pca, y)

    for name, model in {"rf": rf, "svm": svm, "scaler": scaler, "pca": pca}.items():
        joblib.dump(model, TRAINED_MODELS_DIR / f"{task}_{name}.pkl")

    # Fresh samples (not used in training) for uploading in the web page
    for class_idx, class_name in enumerate(classes):
        file_name = f"{task}_{class_name.lower().replace(' ', '_').replace('-', '_')}.npy"
        np.save(SAMPLES_DIR / file_name, make_cube(class_idx, len(classes), rng))

    print(f"[OK] {task}: demo models trained on {len(y)} synthetic patches")


if __name__ == "__main__":
    for task in TASKS:
        refuse_to_overwrite_real_models(task)
    SAMPLES_DIR.mkdir(exist_ok=True)
    for task in TASKS:
        train(task)
    print(f"\nSample files to upload: {SAMPLES_DIR}")
    print("Next: python run.py, then open frontend/tumor.html")
