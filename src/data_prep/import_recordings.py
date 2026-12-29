# src/data_prep/import_recordings.py
"""
Import your own recordings so they are used alongside Saraga.

List them in data/raw/my_recordings/recordings.csv, next to the audio files:

    file,raga,artist,tonic_hz
    song1.wav,mohanam,Singer 1,196.0

Use the same artist name for everything one person sings: evaluation keeps
artists separate by name. tonic_hz is the Sa they sang to, in Hz.

Each recording is cut into the same overlapping 20 s windows as Saraga
(segment_audio.py) and pitch-tracked. Running this again redoes everything in
the list.
"""
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from data_prep.build_metadata import EXTRA_RAGAS, TARGET_RAGAS
from data_prep.extract_pitch import estimate_tonic, extract_f0, prepare_pitch_tracking
from data_prep.segment_audio import CLIP_SECONDS, HOP_SECONDS

RECORDINGS_CSV = Path("data/raw/my_recordings/recordings.csv")
MY_PITCH_MANIFEST = Path("data/processed/my_pitch_manifest.csv")


def read_recordings(recordings_csv: Path) -> pd.DataFrame:
    """Read and check the list, reporting every problem at once."""
    df = pd.read_csv(recordings_csv, skipinitialspace=True)
    missing = {"file", "raga", "artist", "tonic_hz"} - set(df.columns)
    if missing:
        raise ValueError(f"{recordings_csv} is missing columns: {', '.join(sorted(missing))}")

    df["raga"] = df["raga"].astype(str).str.strip().str.lower()
    df["tonic_hz"] = pd.to_numeric(df["tonic_hz"], errors="coerce")
    allowed = TARGET_RAGAS | set(EXTRA_RAGAS)
    problems = []
    for row in df.itertuples():
        path = recordings_csv.parent / str(row.file)
        if not path.is_file():
            problems.append(f"{row.file}: file not found")
        elif sf.info(str(path)).duration <= CLIP_SECONDS:
            problems.append(f"{row.file}: must be longer than {CLIP_SECONDS} seconds")
        if row.raga not in allowed:
            problems.append(f"{row.file}: unknown raga '{row.raga}' (use one of {', '.join(sorted(allowed))})")
        if pd.isna(row.artist) or not str(row.artist).strip():
            problems.append(f"{row.file}: artist is empty")
        if not 20 <= row.tonic_hz <= 2000:
            problems.append(f"{row.file}: tonic_hz must be a number between 20 and 2000")
    for stem in df["file"].map(lambda f: Path(str(f)).stem).loc[lambda s: s.duplicated()]:
        problems.append(f"{stem}: listed more than once")
    if problems:
        raise ValueError("Fix these in " + str(recordings_csv) + ":\n  " + "\n  ".join(problems))
    return df


def _extract_clip(audio_path: str, start: float, npz_path: Path) -> np.ndarray:
    f0, voiced_flag, times, _audio, _sr = extract_f0(audio_path, offset=start, duration=CLIP_SECONDS)
    np.savez(npz_path, f0=f0, voiced_flag=voiced_flag, times=times)
    return f0[voiced_flag & ~np.isnan(f0)]


def import_recordings(recordings_csv: Path, output_csv: Path) -> pd.DataFrame:
    """Writes the same columns as pitch_manifest.csv, plus annotated_tonic_hz."""
    recordings = read_recordings(recordings_csv)
    pitch_dir = output_csv.parent / "my_pitch"
    pitch_dir.mkdir(parents=True, exist_ok=True)

    prepare_pitch_tracking()
    rows = []
    for rec in recordings.itertuples():
        path = recordings_csv.parent / rec.file
        recording_id = f"my_{path.stem}"
        starts = np.arange(0, sf.info(str(path)).duration - CLIP_SECONDS, HOP_SECONDS)
        npz_paths = [pitch_dir / f"{recording_id}_{i}_pitch.npz" for i in range(len(starts))]
        voiced = Parallel(n_jobs=min(len(starts), max(1, (os.cpu_count() or 2) // 2)))(
            delayed(_extract_clip)(str(path), float(s), npz) for s, npz in zip(starts, npz_paths)
        )
        pooled = np.concatenate(voiced)
        estimated, confidence = estimate_tonic(pooled, np.ones(len(pooled), dtype=bool))
        for start, npz in zip(starts, npz_paths):
            rows.append({
                "clip_path": f"{path}@{start:.0f}s", "pitch_path": str(npz),
                "raga": rec.raga, "artist": rec.artist.strip(), "recording_id": recording_id,
                "tonic_hz": estimated, "tonic_confidence": confidence,
                "annotated_tonic_hz": rec.tonic_hz,
            })
        print(f"  {rec.file}: {rec.raga}, {len(starts)} clips")

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Imported {len(recordings)} recordings, {len(df)} clips")
    return df


def add_my_recordings(saraga: pd.DataFrame, my_pitch_manifest: Path = MY_PITCH_MANIFEST):
    """Append imported recordings, if any, to Saraga's pitch manifest.

    Returns (combined manifest, {recording_id: annotated tonic} for the added ones).
    """
    if not my_pitch_manifest.exists():
        return saraga, {}
    mine = pd.read_csv(my_pitch_manifest)
    tonics = dict(zip(mine["recording_id"], mine.pop("annotated_tonic_hz")))
    return pd.concat([saraga, mine], ignore_index=True), tonics


def load_manifests(pitch_manifest: Path, other_manifest: Path, my_pitch_manifest: Path = MY_PITCH_MANIFEST):
    """Every pitch-tracked clip, split by whether the classifier knows its raga.

    If you imported recordings in one of EXTRA_RAGAS, Saraga's recordings in that
    raga count as known too, instead of as "other".

    Returns (known, {recording_id: annotated tonic} for the known ones that are
    not in pitch_manifest, other). other is None if other_manifest is missing.
    """
    known, tonics = add_my_recordings(pd.read_csv(pitch_manifest), my_pitch_manifest)
    if not other_manifest.exists():
        return known, tonics, None
    other = pd.read_csv(other_manifest)
    names = {EXTRA_RAGAS[r]: r for r in known["raga"].unique() if r in EXTRA_RAGAS}
    is_known = other["raga"].isin(names)
    if not is_known.any():
        return known, tonics, other
    moved, other = other[is_known].copy(), other[~is_known].reset_index(drop=True)
    moved["raga"] = moved["raga"].map(names)
    starts = [re.search(r"_(\d+)s_pitch", p)[1] for p in moved["pitch_path"]]
    moved["clip_path"] = [f"{audio}@{start}s" for audio, start in zip(moved["audio_path"], starts)]
    tonics = tonics | dict(zip(moved["recording_id"], moved["annotated_tonic_hz"]))
    moved = moved.drop(columns=["audio_path", "annotated_tonic_hz"])
    return pd.concat([known, moved], ignore_index=True), tonics, other


if __name__ == "__main__":
    try:
        import_recordings(RECORDINGS_CSV, MY_PITCH_MANIFEST)
    except (ValueError, FileNotFoundError) as e:
        sys.exit(str(e))
