# src/data_prep/build_metadata.py
import json
from pathlib import Path
import pandas as pd

TARGET_RAGAS = {
    "mohanam", "shankarabharanam", "kalyani", "todi",
    "bhairavi", "kambhoji"
}
# Ragas the classifier also learns if you list recordings of your own in them
# (import_recordings.py), and how Saraga's metadata spells them. Saraga alone has
# too few singers in these.
EXTRA_RAGAS = {"kamas": "kamās"}

# hindolam and hamsadhwani excluded from v1: Saraga has only one artist/
# recording for each, so an artist-disjoint split is impossible for them.
# Revisit once self-recorded samples give them a second, independent artist.

# Saraga's metadata is inconsistent: some tracks only populate "common_name"
# (plain ASCII), others only "name" (IAST diacritics), and spellings vary
# across recordings. Map every observed variant of each target raga to its
# canonical name. Cousin ragas (e.g. Sindhubhairavi, Harikambhoji, Hameer
# Kalyani, Margahindolam) are deliberately excluded, not merged in.
RAGA_ALIASES = {
    "mohanam": "mohanam",
    "mōhanaṁ": "mohanam",
    "shankarabharanam": "shankarabharanam",
    "sankarabharanam": "shankarabharanam",
    "śankarābharaṇaṁ": "shankarabharanam",
    "kalyani": "kalyani",
    "kalyāṇi": "kalyani",
    "todi": "todi",
    "thodi": "todi",
    "tōḍi": "todi",
    "bhairavi": "bhairavi",
    "kambhoji": "kambhoji",
    "kāṁbhōji": "kambhoji",
}

def build_manifest(saraga_root: Path, output_csv: Path) -> pd.DataFrame:
    """
    Walk the Saraga Carnatic dataset directory, read each recording's
    metadata JSON, and build a flat manifest of (audio_path, raga, artist).
    """
    rows = []
    for meta_path in saraga_root.rglob("*.json"):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue

        raga_info = meta.get("raaga", []) or meta.get("raga", [])
        if not raga_info:
            continue

        raw_name = (raga_info[0].get("common_name") or raga_info[0].get("name", "")).strip().lower()
        raga_name = RAGA_ALIASES.get(raw_name)
        if raga_name not in TARGET_RAGAS:
            continue

        stem = meta_path.stem
        audio_path = meta_path.parent / f"{stem}.mp3.mp3"
        if not audio_path.exists():
            audio_path = meta_path.parent / f"{stem}.mp3"
        if not audio_path.exists():
            audio_path = meta_path.parent / f"{stem}.wav"
        if not audio_path.exists():
            continue

        artist = ""
        artists = meta.get("album_artists") or meta.get("artists")
        if artists:
            artist = artists[0].get("name", "")

        rows.append({
            "audio_path": str(audio_path),
            "raga": raga_name,
            "artist": artist,
            "recording_id": meta.get("mbid", meta_path.stem),
        })

    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Built manifest: {len(df)} recordings across {df['raga'].nunique()} ragas")
    print(df.groupby("raga").size())
    return df

if __name__ == "__main__":
    build_manifest(
        saraga_root=Path("data/raw/saraga_carnatic/saraga1.5_carnatic"),
        output_csv=Path("data/processed/manifest.csv"),
    )