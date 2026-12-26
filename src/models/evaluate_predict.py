# src/models/evaluate_predict.py
"""
Score predict.py's method on whole recordings by singers, and for unknown
ragas also ragas, that the model was not trained on.

Models are trained on annotated tonics, then each held-out recording is
classified as a new file would be, with the tonic finder also trained without
that singer. Compares annotated tonics (the best case) with estimated ones, for
different numbers of 20 s clips.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from data_prep.annotated_tonic import load_annotated_tonics
from data_prep.import_recordings import add_my_recordings
from features.tonic import rank_tonics
from models.predict import MAX_CLIPS, MIN_MARGIN, OTHER, answer, pick_evenly
from models.train_baseline import load_features, make_classifier
from models.train_tonic import cents_off, fit_tonic_model, load_candidates

CLIP_COUNTS = (1, 3, 6, 12, MAX_CLIPS)


def _evaluate_artist(X, y, df, candidates, artist):
    held_out = (df["artist"] == artist).values
    # Also drop unknown ragas being tested: a new one won't have been trained on.
    tested_unknown = df.loc[held_out & (y == OTHER), "raga"].unique()
    train = ~held_out & ~((y == OTHER) & df["raga"].isin(tested_unknown).values)
    clf = make_classifier(balance=True, n_jobs=1).fit(X[train], y[train])
    tonic_model = fit_tonic_model(candidates, without_artist=artist)
    candidates = {rec["recording_id"]: rec["candidates"] for rec in candidates}
    rows = []
    for recording_id, rec in df[held_out].groupby("recording_id"):
        pitch = []
        for path in rec["pitch_path"]:
            d = np.load(path)
            pitch.append((d["f0"], d["voiced_flag"], d["times"]))
        true_tonic = rec["annotated_tonic_hz"].iloc[0]
        for n in CLIP_COUNTS:
            clips = [pitch[i] for i in pick_evenly(len(pitch), n)]
            tonics, features = candidates[recording_id].get(n, (None, None))
            found = rank_tonics(tonic_model, tonics, features)
            for source, ranked_tonics in (("annotated", [(true_tonic, 0.0)]), ("estimated", found)):
                result = answer(clf, clips, ranked_tonics)
                if not result["ranked"]:
                    continue
                ranked, other = result["ranked"], result["other_score"]
                rows.append({
                    "clips": n, "tonic": source, "known": rec["known"].iloc[0],
                    "raga": rec["raga"].iloc[0], "artist": artist, "predicted": ranked[0][0],
                    "margin": ranked[0][1] - other, "tonic_ok": cents_off(result["tonic_hz"], true_tonic) < 50,
                    "sa_doubt": bool(result["sa_choices"]),
                })
    return rows


def summarise(res: pd.DataFrame, margin: float) -> dict:
    sure, known = (res["margin"] >= margin) & ~(res["sa_doubt"] & (margin >= 0)), res["known"]
    right = res["predicted"] == res["raga"]
    return {
        "known: right": (known & sure & right).sum(), "wrong": (known & sure & ~right).sum(),
        "not sure": (known & ~sure).sum(), "unknown: misnamed": (~known & sure).sum(),
        "turned away": (~known & ~sure).sum(),
    }


def evaluate(feature_npz: Path, other_npz: Path, pitch_manifest_csv: Path, other_manifest_csv: Path,
             manifest_csv: Path):
    known, my_tonics = add_my_recordings(pd.read_csv(pitch_manifest_csv))
    known["annotated_tonic_hz"] = known["recording_id"].map(load_annotated_tonics(manifest_csv) | my_tonics)
    other = pd.read_csv(other_manifest_csv)
    X_known, y_known = load_features(feature_npz, "transitions"), np.load(feature_npz)["y"]
    X_other = np.load(other_npz)["X_transitions"]
    if len(known) != len(X_known) or len(other) != len(X_other):
        raise SystemExit("Features are out of date. Run src/features/pitch_histogram.py first.")

    df = pd.concat([known.assign(known=True), other.assign(known=False)], ignore_index=True)
    X = np.vstack([X_known, X_other])
    y = np.concatenate([y_known, np.full(len(X_other), OTHER)])
    candidates = load_candidates()
    parts = Parallel(n_jobs=-1)(delayed(_evaluate_artist)(X, y, df, candidates, a) for a in df["artist"].unique())
    res = pd.DataFrame([r for part in parts for r in part])

    print(f"=== Confident answers (margin >= {MIN_MARGIN}), by number of clips used ===")
    print(pd.DataFrame({k: summarise(g, MIN_MARGIN) for k, g in res.groupby(["clips", "tonic"])}).T.to_string())

    final = res[(res["clips"] == MAX_CLIPS) & (res["tonic"] == "estimated")]
    print(f"\n=== Margin over '{OTHER}' ({MAX_CLIPS} clips, estimated tonic) ===")
    print(pd.DataFrame({m: summarise(final, m) for m in (-1, 0, 0.05, 0.10, 0.15, 0.20)}).T.to_string())
    print("(-1 always answers)\n\n=== Known ragas ===")
    print(final[final["known"]].sort_values("margin").drop(columns=["clips", "tonic", "known"]).to_string(index=False))
    print("\n=== Unknown ragas confidently misnamed ===")
    bad = final[~final["known"] & (final["margin"] >= MIN_MARGIN)].sort_values("margin", ascending=False)
    print(bad[["raga", "predicted", "margin", "tonic_ok"]].to_string(index=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # raga names have letters some consoles lack
    evaluate(
        Path("data/features/histogram_features.npz"),
        Path("data/features/other_features.npz"),
        Path("data/processed/pitch_manifest.csv"),
        Path("data/processed/other_pitch_manifest.csv"),
        Path("data/processed/manifest.csv"),
    )
