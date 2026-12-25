# src/models/evaluate_predict.py
"""
Score predict.py's method on whole recordings, leave-one-artist-out.

Models are trained on annotated tonics, then each held-out recording is
classified exactly as a new file would be. Compares annotated tonics (the best
case) with estimated ones, for different numbers of 20 s clips.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data_prep.annotated_tonic import load_annotated_tonics
from data_prep.import_recordings import add_my_recordings
from models.predict import MAX_CLIPS, MIN_SCORE, classify_pitch, pick_evenly
from models.train_baseline import load_features, make_classifier


def _evaluate_artist(X, y, df, artist, tonics, clip_counts):
    held_out = (df["artist"] == artist).values
    clf = make_classifier(balance=True, n_jobs=1).fit(X[~held_out], y[~held_out])
    rows = []
    for recording_id, rec in df[held_out].groupby("recording_id"):
        pitch = []
        for path in rec["pitch_path"]:
            d = np.load(path)
            pitch.append((d["f0"], d["voiced_flag"], d["times"]))
        for n in clip_counts:
            clips = [pitch[i] for i in pick_evenly(len(pitch), n)]
            for source, tonic in (("annotated", tonics[recording_id]), ("estimated", None)):
                scores, used = classify_pitch(clf, clips, tonic)
                if scores is None:
                    continue
                cents_off = abs((1200 * np.log2(used / tonics[recording_id]) + 600) % 1200 - 600)
                rows.append({
                    "clips": n, "tonic": source, "raga": rec["raga"].iloc[0], "artist": artist,
                    "predicted": clf.classes_[scores.argmax()], "score": scores.max(),
                    "tonic_ok": cents_off < 50,
                })
    return rows


def evaluate(feature_npz: Path, pitch_manifest_csv: Path, manifest_csv: Path):
    df, my_tonics = add_my_recordings(pd.read_csv(pitch_manifest_csv))
    X, y = load_features(feature_npz, "transitions"), np.load(feature_npz)["y"]
    tonics = load_annotated_tonics(manifest_csv) | my_tonics
    if len(df) != len(y):
        raise SystemExit("Features are out of date. Run src/features/pitch_histogram.py first.")
    counts = (1, 3, 6, 12, MAX_CLIPS)
    parts = Parallel(n_jobs=-1)(
        delayed(_evaluate_artist)(X, y, df, a, tonics, counts) for a in df["artist"].unique()
    )
    res = pd.DataFrame([r for part in parts for r in part])
    res["right"] = res["raga"] == res["predicted"]

    print("=== Recordings, by number of clips used ===")
    print(res.groupby(["clips", "tonic"])[["tonic_ok", "right"]].agg(["sum", "count"]).to_string())

    print(f"\n=== Answers scoring at least {MIN_SCORE} ===")
    sure = res[res["score"] >= MIN_SCORE]
    print(sure.groupby(["clips", "tonic"])["right"].agg(["sum", "count"]).to_string())

    final = res[(res["clips"] == MAX_CLIPS) & (res["tonic"] == "estimated")]
    print(f"\n=== Score threshold ({MAX_CLIPS} clips, estimated tonic) ===")
    for t in (0.0, 0.30, 0.35, 0.40, 0.45, 0.50):
        kept = final[final["score"] >= t]
        print(f"  score >= {t:.2f}: answers {len(kept):2d}/{len(final)}, {kept['right'].sum():2d} right")
    print(f"\n{final.sort_values('score').drop(columns=['clips', 'tonic']).to_string(index=False)}")


if __name__ == "__main__":
    evaluate(
        Path("data/features/histogram_features.npz"),
        Path("data/processed/pitch_manifest.csv"),
        Path("data/processed/manifest.csv"),
    )
