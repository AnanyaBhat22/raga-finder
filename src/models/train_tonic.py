# src/models/train_tonic.py
"""
Train the tonic (Sa) finder in features/tonic.py and save it for predict.py.

It learns from Saraga's annotated tonics, in all ragas. Your own recordings
(import_recordings.py) are only used to test it. Scores come from
leave-one-artist-out: each singer is tested by a model trained on the others.

Measuring the drone needs the audio, which takes a few minutes the first time.
The results are kept in data/processed/drones/.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib
import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data_prep.annotated_tonic import load_annotated_tonics
from data_prep.extract_pitch import estimate_tonic
from data_prep.import_recordings import load_manifests
from data_prep.segment_audio import CLIP_SECONDS
from features.tonic import drone_spectrum, tonic_candidates
from models.predict import MAX_CLIPS, TONIC_MODEL_PATH, pick_evenly

DRONE_DIR = Path("data/processed/drones")
CLIP_COUNTS = (1, 3, 6, 12, MAX_CLIPS)
TRAIN_CLIP_COUNTS = (3, 6, 12, MAX_CLIPS)


def cents_off(estimate, truth):
    """Distance ignoring octave, which doesn't matter for ragas."""
    return np.abs((1200 * np.log2(estimate / truth) + 600) % 1200 - 600)


def load_clips() -> pd.DataFrame:
    """One row per clip of every recording with a known tonic: where its audio
    and pitch are, its annotated tonic, and whether it is one of your own."""
    known, my_tonics, other = load_manifests(
        Path("data/processed/pitch_manifest.csv"), Path("data/processed/other_pitch_manifest.csv"))
    known["annotated_tonic_hz"] = known["recording_id"].map(
        load_annotated_tonics(Path("data/processed/manifest.csv")) | my_tonics)
    known["mine"] = known["recording_id"].str.startswith("my_")
    # Saraga's clips are files of their own; own recordings are "file@seconds".
    parts = known["clip_path"].str.extract(r"^(?P<audio>.*?)(?:@(?P<start>\d+)s)?$")
    known["audio"], known["start"] = parts["audio"], parts["start"].fillna(0).astype(float)

    other = other.rename(columns={"audio_path": "audio"})
    other["start"] = [float(re.search(r"_(\d+)s_pitch", p)[1]) for p in other["pitch_path"]]
    other["mine"] = False
    columns = ["recording_id", "raga", "artist", "audio", "start", "pitch_path", "annotated_tonic_hz", "mine"]
    return pd.concat([known[columns], other[columns]], ignore_index=True)


def _clip_drone(audio_path: str, start: float) -> np.ndarray:
    with sf.SoundFile(audio_path) as f:
        f.seek(int(start * f.samplerate))
        audio = f.read(int(CLIP_SECONDS * f.samplerate), dtype="float32", always_2d=True).mean(axis=1)
        return drone_spectrum(audio, f.samplerate)


def extract_drones(clips: pd.DataFrame):
    """Save drone spectra, for up to MAX_CLIPS clips per recording not done yet."""
    DRONE_DIR.mkdir(parents=True, exist_ok=True)
    todo = [(rid, g) for rid, g in clips.groupby("recording_id", sort=False)
            if not (DRONE_DIR / f"{rid}.npy").exists()]
    if todo:
        print(f"Measuring the drone in {len(todo)} recordings...")
    with Parallel(n_jobs=max(1, (os.cpu_count() or 2) * 2 // 3)) as parallel:
        for rid, g in todo:
            g = g.iloc[pick_evenly(len(g), MAX_CLIPS)]
            spectra = parallel(delayed(_clip_drone)(a, s) for a, s in zip(g["audio"], g["start"]))
            np.save(DRONE_DIR / f"{rid}.npy", np.stack(spectra))


def _candidates(rid: str, g: pd.DataFrame) -> dict:
    g = g.iloc[pick_evenly(len(g), MAX_CLIPS)]
    drones = np.load(DRONE_DIR / f"{rid}.npy")
    if len(drones) != len(g):
        raise SystemExit(f"{DRONE_DIR / rid}.npy is out of date. Delete it and run train_tonic.py again.")
    pitch = []
    for path in g["pitch_path"]:
        d = np.load(path)
        pitch.append((d["f0"], d["voiced_flag"], d["times"]))
    row = g.iloc[0]
    rec = {"recording_id": rid, "raga": row["raga"], "artist": row["artist"], "mine": row["mine"],
           "truth": row["annotated_tonic_hz"], "candidates": {}, "most_held": {}}
    for n in CLIP_COUNTS:
        picked = pick_evenly(len(g), n)
        tonics, X = tonic_candidates([pitch[i] for i in picked], [drones[i] for i in picked])
        if tonics is not None:
            rec["candidates"][n] = (tonics, X)
        voiced = np.concatenate([f0[v & ~np.isnan(f0)] for f0, v, _ in (pitch[i] for i in picked)])
        rec["most_held"][n] = estimate_tonic(voiced, np.ones(len(voiced), dtype=bool))[0]
    return rec


def load_candidates() -> list:
    """Candidate tonics and features for every recording and clip count."""
    clips = load_clips()
    extract_drones(clips)
    return Parallel(n_jobs=max(1, (os.cpu_count() or 2) * 2 // 3))(
        delayed(_candidates)(rid, g) for rid, g in clips.groupby("recording_id", sort=False)
    )


def fit_tonic_model(recordings: list, without_artist: str | None = None):
    """Trains on Saraga only, optionally leaving one singer out."""
    X, y = [], []
    for rec in recordings:
        if rec["mine"] or rec["artist"] == without_artist:
            continue
        for n in TRAIN_CLIP_COUNTS:
            if n in rec["candidates"]:
                tonics, features = rec["candidates"][n]
                X.append(features)
                y.append(cents_off(tonics, rec["truth"]) < 50)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=400))
    return model.fit(np.vstack(X), np.concatenate(y))


def _evaluate_artist(recordings: list, artist: str) -> list:
    model = fit_tonic_model(recordings, without_artist=artist)
    rows = []
    for rec in recordings:
        if rec["artist"] != artist:
            continue
        for n in CLIP_COUNTS:
            held = rec["most_held"][n]
            tonics, X = rec["candidates"].get(n, (None, None))
            found = None if tonics is None else tonics[np.argmax(model.decision_function(X))]
            rows.append({
                "clips": n, "recordings": "own" if rec["mine"] else "Saraga", "raga": rec["raga"], "artist": artist,
                "truth": rec["truth"], "found": found,
                "most held note": held is not None and cents_off(held, rec["truth"]) < 50,
                "this model": found is not None and cents_off(found, rec["truth"]) < 50,
            })
    return rows


def main():
    recordings = load_candidates()
    parts = Parallel(n_jobs=max(1, (os.cpu_count() or 2) * 2 // 3))(
        delayed(_evaluate_artist)(recordings, a) for a in sorted({r["artist"] for r in recordings})
    )
    res = pd.DataFrame([row for part in parts for row in part])
    print("=== Recordings with the right tonic, by number of 20 s clips used ===")
    table = res.groupby(["recordings", "clips"])[["most held note", "this model"]].sum()
    table["of"] = res.groupby(["recordings", "clips"]).size()
    print(table.to_string())
    wrong = res[(res["clips"] == MAX_CLIPS) & ~res["this model"]]
    print(f"\n=== Still wrong with {MAX_CLIPS} clips ===")
    print(wrong[["raga", "artist", "truth", "found"]].to_string(index=False) if len(wrong) else "none")

    joblib.dump(fit_tonic_model(recordings), TONIC_MODEL_PATH, compress=3)
    print(f"\nSaved {TONIC_MODEL_PATH} ({TONIC_MODEL_PATH.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # raga names have letters some consoles lack
    main()
