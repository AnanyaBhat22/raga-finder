# src/data_prep/annotated_tonic.py
"""
Tonic (Sa) annotations shipped with Saraga.

Each recording folder has a "*.ctonic.txt" file holding the tonic in Hz.
These are more reliable than extract_pitch.py's estimate_tonic(), which picks
the wrong scale degree on some recordings. New audio has no annotation, so
estimate_tonic() is still what prediction on unseen files has to rely on.
"""
from pathlib import Path

import pandas as pd


def load_annotated_tonics(manifest_csv: Path) -> dict:
    """Returns {recording_id: tonic_hz} for every recording in the manifest.

    Raises if a recording doesn't have exactly one annotation, rather than
    silently mixing annotated and estimated tonics.
    """
    tonics = {}
    for row in pd.read_csv(manifest_csv).itertuples():
        folder = Path(row.audio_path).parent
        files = list(folder.glob("*.ctonic.txt"))
        if len(files) != 1:
            raise FileNotFoundError(f"Expected one .ctonic.txt in {folder}, found {len(files)}")
        tonic_hz = float(files[0].read_text(encoding="utf-8").split()[0])
        if not tonic_hz > 0:
            raise ValueError(f"Invalid tonic {tonic_hz} in {files[0]}")
        tonics[row.recording_id] = tonic_hz
    return tonics
