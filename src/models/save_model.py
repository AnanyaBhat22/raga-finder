# src/models/save_model.py
"""Train the classifier on every clip (annotated tonics) and save it for predict.py.

There is no held-out data left here, so this prints no accuracy. For that, see
train_baseline.py and evaluate_predict.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np

from models.predict import MODEL_PATH, OTHER
from models.train_baseline import load_features, make_classifier


def save_model(feature_npz: Path, other_npz: Path, model_path: Path = MODEL_PATH):
    X, y = load_features(feature_npz, "transitions"), np.load(feature_npz)["y"]
    if other_npz.exists():
        X_other = np.load(other_npz)["X_transitions"]
        X, y = np.vstack([X, X_other]), np.concatenate([y, np.full(len(X_other), OTHER)])
    else:
        print(f"No {other_npz}, so this model can't recognise that a raga is unknown to it.")
    clf = make_classifier(balance=True).fit(X, y)
    clf.set_params(n_jobs=1)  # threads only slow down predicting a few clips
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, model_path, compress=3)
    print(f"Trained on {len(y)} clips, saved {model_path} ({model_path.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    save_model(Path("data/features/histogram_features.npz"), Path("data/features/other_features.npz"))
