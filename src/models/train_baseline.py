# src/models/train_baseline.py
"""
Raga classifier: Random Forest on tonic-normalized pitch features.

Features (--features):
  histogram    60 bins of 20 cents (src/features/pitch_histogram.py)
  semitones    12 bins, one per note
  transitions  12x12 table of note now vs note 0.3 s later
               (src/features/note_transitions.py) - the default
Classes are balanced unless --no-balance is given. The original baseline is
"--features histogram --no-balance"; "--compare" scores every combination.

By default evaluated leave-one-artist-out: each artist is predicted by a model
trained on all the others, so every clip is tested once and no result hangs on
which artists happened to be held out. "--single-split" runs the fixed
artist-disjoint split (src/features/artist_split.py) instead.

Reports per-class F1 with support (n) shown alongside, and a confusion
matrix - not just overall accuracy - because class sizes here are severely
imbalanced (shankarabharanam has 65 clips from two artists; bhairavi has 647). A single accuracy number would hide that a model which
just predicts the majority class a lot can look deceptively good.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

from features.artist_split import apply_split, compute_split
from features.note_transitions import to_semitone_histogram

FEATURES = ("histogram", "semitones", "transitions")


def load_features(feature_npz: Path, features: str) -> np.ndarray:
    data = np.load(feature_npz)
    if features == "histogram":
        return data["X"]
    if features == "semitones":
        return to_semitone_histogram(data["X_transitions"])
    return data["X_transitions"]


def make_classifier(balance: bool, random_state: int = 42, n_jobs: int = -1) -> RandomForestClassifier:
    """balance weights every raga equally in training. It also stops trees
    growing down to single clips, where the weights would have little effect."""
    return RandomForestClassifier(
        n_estimators=300, random_state=random_state, n_jobs=n_jobs,
        class_weight="balanced" if balance else None,
        min_samples_leaf=3 if balance else 1,
    )


def predict_leave_one_artist_out(X, y, artist, balance: bool, random_state: int = 42):
    # Artists run in parallel, one thread each: faster than threading each forest.
    return cross_val_predict(
        make_classifier(balance, random_state, n_jobs=1), X, y,
        groups=artist, cv=LeaveOneGroupOut(), n_jobs=-1,
    )


def vote_per_recording(data, y_pred) -> pd.DataFrame:
    """Majority vote of each recording's clip predictions."""
    df = pd.DataFrame({
        "recording": data["recording_id"], "artist": data["artist"],
        "raga": data["y"], "predicted": y_pred,
    })
    return df.groupby("recording").agg(
        raga=("raga", "first"), artist=("artist", "first"), clips=("raga", "size"),
        predicted=("predicted", lambda s: s.mode()[0]),
    ).sort_values(["raga", "artist"])


def compare(feature_npz: Path):
    """Score every feature/balancing combination on the same test."""
    data = np.load(feature_npz)
    y = data["y"]
    print(f"{'features':12s} {'balanced':>8s} {'accuracy':>9s} {'macro F1':>9s} {'recordings':>11s}")
    for features in FEATURES:
        X = load_features(feature_npz, features)
        for balance in (False, True):
            y_pred = predict_leave_one_artist_out(X, y, data["artist"], balance)
            votes = vote_per_recording(data, y_pred)
            right = (votes["raga"] == votes["predicted"]).sum()
            print(f"{features:12s} {'yes' if balance else 'no':>8s} {accuracy_score(y, y_pred):9.3f} "
                  f"{f1_score(y, y_pred, average='macro'):9.3f} {right:8d}/{len(votes)}", flush=True)


def print_metrics(y_true, y_pred, labels):
    print("\n=== Per-class report (precision / recall / F1 / support) ===")
    print(classification_report(y_true, y_pred, labels=labels, zero_division=0))

    print("=== Confusion matrix (rows = true, cols = predicted) ===")
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    header = "".join(f"{l[:10]:>12s}" for l in labels)
    print(" " * 16 + header)
    for label, row in zip(labels, cm):
        print(f"{label[:16]:16s}" + "".join(f"{v:12d}" for v in row))


def evaluate_leave_one_artist_out(feature_npz: Path, features: str, balance: bool, random_state: int = 42):
    """Predict each artist's clips with a model trained on all other artists."""
    data = np.load(feature_npz)
    X, y, artist = load_features(feature_npz, features), data["y"], data["artist"]

    print(f"Leave-one-artist-out: {len(y)} clips, {len(set(artist))} artists")
    y_pred = predict_leave_one_artist_out(X, y, artist, balance, random_state)
    print_metrics(y, y_pred, sorted(set(y)))

    per_rec = vote_per_recording(data, y_pred)
    correct = per_rec["raga"] == per_rec["predicted"]
    print(f"\n=== Per recording, by majority vote of its clips: {correct.sum()}/{len(per_rec)} correct ===")
    print(per_rec.to_string(index=False))
    return y, y_pred


def train_and_evaluate(
    feature_npz: Path, clip_manifest_csv: Path, features: str, balance: bool, random_state: int = 42
):
    artist_split = compute_split(clip_manifest_csv)
    split = apply_split(feature_npz, artist_split, load_features(feature_npz, features))

    X_train, y_train = split["X_train"], split["y_train"]
    X_test, y_test = split["X_test"], split["y_test"]

    print(f"Train: {X_train.shape[0]} clips, Test: {X_test.shape[0]} clips")

    clf = make_classifier(balance, random_state)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    labels = sorted(set(y_train) | set(y_test))
    print_metrics(y_test, y_pred, labels)

    if features != "histogram":
        return clf, y_test, y_pred

    print("\n=== Feature importances (top 10 pitch-class bins, 20 cents/bin) ===")
    importances = clf.feature_importances_
    top = np.argsort(importances)[::-1][:10]
    for bin_idx in top:
        cents = bin_idx * 20
        print(f"  bin {bin_idx:2d} ({cents:4d}-{cents+20:4d} cents): importance {importances[bin_idx]:.4f}")

    return clf, y_test, y_pred


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the baseline raga classifier.")
    parser.add_argument("--single-split", action="store_true", help="Use the fixed artist split instead.")
    parser.add_argument("--features", choices=FEATURES, default="transitions")
    parser.add_argument("--no-balance", action="store_true", help="Don't weight ragas equally in training.")
    parser.add_argument("--compare", action="store_true", help="Score every feature/balancing combination.")
    args = parser.parse_args()
    balance = not args.no_balance

    feature_npz = Path("data/features/histogram_features.npz")
    if args.compare:
        compare(feature_npz)
    elif args.single_split:
        train_and_evaluate(
            feature_npz, Path("data/processed/clip_manifest.csv"), args.features, balance
        )
    else:
        evaluate_leave_one_artist_out(feature_npz, args.features, balance)
