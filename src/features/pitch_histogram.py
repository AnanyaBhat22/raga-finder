# src/features/pitch_histogram.py
"""
Fixed-length pitch-class histogram feature, per clip.

Each clip's .npz (from src/data_prep/extract_pitch.py) holds raw f0 (Hz)
and a voiced_flag - NOT tonic-normalized cents, and NOT a per-clip tonic.
The tonic is fixed per recording and shared by all clips with the same
recording_id. By default it comes from Saraga's annotations (see
data_prep/annotated_tonic.py). "--tonic estimated" uses pitch_manifest.csv's
tonic_hz column instead, which shows how the model does when no annotation
is available, as with new audio.

So building this feature means: for each clip, load its raw f0, look up
its recording's tonic_hz, convert voiced f0 to cents relative to that
tonic, fold to a single octave, and histogram - all done here rather than
at extraction time, since the tonic wasn't known per-clip at that point.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd

from data_prep.annotated_tonic import load_annotated_tonics
from data_prep.import_recordings import add_my_recordings
from features.note_transitions import clip_to_transitions

N_BINS = 60  # 20 cents per bin across 1200 cents


def clip_to_histogram(npz_path: str, tonic_hz: float) -> np.ndarray:
    data = np.load(npz_path)
    f0 = data["f0"]
    voiced_flag = data["voiced_flag"]

    voiced = voiced_flag & ~np.isnan(f0)
    f0_voiced = f0[voiced]

    if len(f0_voiced) == 0 or tonic_hz is None or np.isnan(tonic_hz):
        return np.zeros(N_BINS)

    relative_cents = 1200 * np.log2(f0_voiced / tonic_hz)
    folded = relative_cents % 1200

    hist, _ = np.histogram(folded, bins=N_BINS, range=(0, 1200))
    hist = hist / (hist.sum() + 1e-8)
    return hist


def build_feature_matrix(pitch_manifest_csv: Path, output_npz: Path, annotated_tonics: dict | None = None) -> np.ndarray:
    """Covers Saraga plus anything from import_recordings.py.

    annotated_tonics is {recording_id: tonic_hz} for Saraga; None uses the
    estimates for everything."""
    df, my_tonics = add_my_recordings(pd.read_csv(pitch_manifest_csv))
    if annotated_tonics is not None:
        annotated_tonics = annotated_tonics | my_tonics
        df["tonic_hz"] = [annotated_tonics[r] for r in df["recording_id"]]
    features, transitions, labels, artists, clip_paths = [], [], [], [], []

    for _, row in df.iterrows():
        hist = clip_to_histogram(row["pitch_path"], row["tonic_hz"])
        features.append(hist)
        transitions.append(clip_to_transitions(row["pitch_path"], row["tonic_hz"]))
        labels.append(row["raga"])
        artists.append(row["artist"])
        clip_paths.append(row["clip_path"])

    X = np.vstack(features)
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_npz,
        X=X,
        X_transitions=np.vstack(transitions),
        y=np.array(labels),
        artist=np.array(artists),
        clip_path=np.array(clip_paths),
        recording_id=np.array(df["recording_id"], dtype=str),
    )
    print(f"Histograms: {X.shape}, note transitions: {np.vstack(transitions).shape}")
    return X


def build_other_features(other_manifest_csv: Path, output_npz: Path):
    """Note transitions for the ragas the classifier doesn't know, from
    extract_other_ragas.py, relative to their annotated tonics."""
    df = pd.read_csv(other_manifest_csv)
    X = np.vstack([clip_to_transitions(p, t) for p, t in zip(df["pitch_path"], df["annotated_tonic_hz"])])
    np.savez(output_npz, X_transitions=X, raga=df["raga"].to_numpy(str), artist=df["artist"].to_numpy(str))
    print(f"Other ragas: {X.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build pitch histogram and note-transition features.")
    parser.add_argument("--tonic", choices=["annotated", "estimated"], default="annotated")
    args = parser.parse_args()

    tonics = load_annotated_tonics(Path("data/processed/manifest.csv")) if args.tonic == "annotated" else None
    build_feature_matrix(
        pitch_manifest_csv=Path("data/processed/pitch_manifest.csv"),
        output_npz=Path("data/features/histogram_features.npz"),
        annotated_tonics=tonics,
    )

    other_manifest = Path("data/processed/other_pitch_manifest.csv")
    if other_manifest.exists():
        build_other_features(other_manifest, Path("data/features/other_features.npz"))
