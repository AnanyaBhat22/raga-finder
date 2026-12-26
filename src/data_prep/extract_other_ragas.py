# src/data_prep/extract_other_ragas.py
"""
Pitch-track Saraga's recordings in ragas the classifier does NOT know, so it
can learn to turn them away (see models/predict.py).

Uses the clips predict.py would: up to MAX_CLIPS, spread evenly. Ragamalikas
are left out because they move through several ragas, possibly known ones.
Finished clips are kept, so an interrupted run carries on where it stopped.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import soundfile as sf
from joblib import Parallel, delayed

from data_prep.build_metadata import RAGA_ALIASES
from data_prep.annotated_tonic import TONIC_CORRECTIONS
from data_prep.extract_pitch import estimate_tonic, extract_f0, prepare_pitch_tracking
from data_prep.segment_audio import CLIP_SECONDS
from models.predict import clip_starts

OTHER_PITCH_MANIFEST = Path("data/processed/other_pitch_manifest.csv")


def find_other_recordings(saraga_root: Path) -> pd.DataFrame:
    rows = []
    for meta_path in sorted(saraga_root.rglob("*.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        ragas = meta.get("raaga") or []
        # "name" is spelled consistently across recordings, "common_name" isn't.
        names = [(r.get("name") or r.get("common_name") or "").strip().lower() for r in ragas]
        common = [(r.get("common_name") or "").strip().lower() for r in ragas]
        if not names or not names[0] or any(n in RAGA_ALIASES for n in names + common):
            continue
        if any("rāgamālika" in n or "ragamalika" in n for n in names):
            continue
        audio = next((p for ext in (".mp3.mp3", ".mp3", ".wav")
                      if (p := meta_path.parent / f"{meta_path.stem}{ext}").exists()), None)
        tonic_files = list(meta_path.parent.glob("*.ctonic.txt"))
        if audio is None or len(tonic_files) != 1:
            continue
        artists = meta.get("album_artists") or meta.get("artists") or [{}]
        recording_id = meta.get("mbid", meta_path.stem)
        annotated = float(tonic_files[0].read_text(encoding="utf-8").split()[0])
        rows.append({
            "audio_path": str(audio), "raga": names[0], "artist": artists[0].get("name", ""),
            "recording_id": recording_id,
            "annotated_tonic_hz": TONIC_CORRECTIONS.get(recording_id, annotated),
        })
    return pd.DataFrame(rows)


def _extract_clip(audio_path: str, start: float, npz_path: Path):
    if npz_path.exists():
        return
    f0, voiced_flag, times, _audio, _sr = extract_f0(audio_path, offset=start, duration=CLIP_SECONDS)
    tmp = npz_path.with_suffix(".tmp.npz")
    np.savez(tmp, f0=f0, voiced_flag=voiced_flag, times=times)
    tmp.replace(npz_path)


def extract_other(saraga_root: Path, output_csv: Path) -> pd.DataFrame:
    recordings = find_other_recordings(saraga_root)
    pitch_dir = output_csv.parent / "other_pitch"
    pitch_dir.mkdir(parents=True, exist_ok=True)
    clips = []
    for rec in recordings.itertuples():
        for start in clip_starts(sf.info(rec.audio_path).duration):
            clips.append({**rec._asdict(), "start": float(start),
                          "pitch_path": str(pitch_dir / f"{rec.recording_id}_{start:.0f}s_pitch.npz")})
    print(f"{len(recordings)} recordings in {recordings['raga'].nunique()} other ragas, {len(clips)} clips")
    prepare_pitch_tracking()
    Parallel(n_jobs=max(1, (os.cpu_count() or 2) - 2), verbose=1)(
        delayed(_extract_clip)(c["audio_path"], c["start"], Path(c["pitch_path"])) for c in clips
    )

    df = pd.DataFrame(clips).drop(columns=["Index", "start"])
    for recording_id, rows in df.groupby("recording_id"):
        voiced = []
        for path in rows["pitch_path"]:
            d = np.load(path)
            voiced.append(d["f0"][d["voiced_flag"] & ~np.isnan(d["f0"])])
        pooled = np.concatenate(voiced)
        df.loc[rows.index, "tonic_hz"] = estimate_tonic(pooled, np.ones(len(pooled), dtype=bool))[0]
    df.to_csv(output_csv, index=False)
    print(f"Saved {output_csv}")
    return df


if __name__ == "__main__":
    extract_other(Path("data/raw/saraga_carnatic/saraga1.5_carnatic"), OTHER_PITCH_MANIFEST)
