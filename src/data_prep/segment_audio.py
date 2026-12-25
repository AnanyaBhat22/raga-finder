# src/data_prep/segment_audio.py
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path

CLIP_SECONDS = 20
HOP_SECONDS = 15  # overlap between clips, keeps more training data

def segment_recording(audio_path: str, out_dir: Path, sr_target: int = 44100):
    audio, sr = sf.read(audio_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)  # mono-mix

    clip_len = int(CLIP_SECONDS * sr)
    hop_len = int(HOP_SECONDS * sr)

    clips = []
    for start in range(0, len(audio) - clip_len, hop_len):
        clip = audio[start:start + clip_len]
        clips.append(clip)
    return clips, sr

def segment_all(manifest_csv: Path, out_dir: Path):
    df = pd.read_csv(manifest_csv)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for _, row in df.iterrows():
        clips, sr = segment_recording(row["audio_path"], out_dir)
        for i, clip in enumerate(clips):
            clip_name = f"{row['recording_id']}_{i}.wav"
            clip_path = out_dir / clip_name
            sf.write(clip_path, clip, sr)
            rows.append({
                "clip_path": str(clip_path),
                "raga": row["raga"],
                "artist": row["artist"],
                "recording_id": row["recording_id"],
            })

    clip_manifest = pd.DataFrame(rows)
    clip_manifest.to_csv(out_dir.parent / "clip_manifest.csv", index=False)
    print(f"Segmented {len(df)} recordings into {len(clip_manifest)} clips")

if __name__ == "__main__":
    segment_all(
        manifest_csv=Path("data/processed/manifest.csv"),
        out_dir=Path("data/processed/clips"),
    )