# src/data_prep/annotated_tonic.py
"""
Tonic (Sa) annotations shipped with Saraga.

Each recording folder has a "*.ctonic.txt" file holding the tonic in Hz.
A few are wrong, and TONIC_CORRECTIONS replaces those. New audio has no
annotation, so prediction relies on features/tonic.py instead.
"""
from pathlib import Path

import pandas as pd


# Annotations that give Pa or Ma instead of Sa, by recording id. Found by
# models/train_tonic.py: each of these disagreed with the annotated Sa of the
# same singer's other recordings, and the corrected value agrees with them. On
# most, the corrected Sa also fits the raga's own notes clearly better.
TONIC_CORRECTIONS = {
    "5fa0bcfd-c71e-4d6f-940e-0cef6fbc2a32": 196.0,  # Akkarai Sisters, was 130.1
    "50c2fea1-d267-4506-a155-73bbefd5da27": 196.0,  # Akkarai Sisters, was 130.8
    "373d0719-1251-40be-983d-5a12dec2d522": 138.6,  # Ashwath Narayanan, was 207.7
    "9f5a5452-14cb-4af0-9289-4833854ee60d": 135.4,  # Cherthala Ranganatha Sharma, was 201.7
    "b2a65965-149c-4d85-81dd-e05b7f54c8db": 113.2,  # S Sundar, was 170.6
    "69dba0e8-8a49-4084-a58b-18101239df69": 113.9,  # S Sundar, was 170.6
    "cec6de46-c717-45b3-826f-58de5b935497": 113.9,  # S Sundar, was 170.6
    "d8d77082-e2f5-42bf-8598-771293a45782": 113.2,  # S Sundar, was 169.6
    "da8d9f8b-3686-45c0-a19a-4775fc5f86e4": 113.9,  # S Sundar, was 170.6
    "e8fa4a7e-a782-4ef4-a1bb-d683ae2f4afe": 113.2,  # S Sundar, was 169.6
    "423ae7db-c62f-4b1d-b18c-e2eb0d1f800d": 113.9,  # S Sundar, was 170.6
    "5768cc4b-efce-4656-be0a-b9568f929a55": 190.4,  # Mahati, was 127.1
    "cdfc4999-dcc0-4a7c-984f-0b3a4d1a482b": 190.4,  # Mahati, was 127.1
    "47099770-87c1-4810-a8d7-d2e51906fc10": 180.8,  # Srividya Janakiraman, was 266.2
    "3845625a-e186-44c3-b8f9-b47c1ca155bb": 190.4,  # Sumithra Vasudev, was 127.1
    "cd31b16b-de0c-481f-b3ae-eedcf201a055": 147.7,  # Vignesh Ishwar, was 221.3
}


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
        tonics[row.recording_id] = TONIC_CORRECTIONS.get(row.recording_id, tonic_hz)
    return tonics
