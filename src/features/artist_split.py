# src/features/artist_split.py
"""
Artist-disjoint train/test split.

Strategy (agreed on with the caveat that this dataset is small enough that
"balanced" isn't achievable - see the printed report, not a fixed ratio):

- Sanjay Subrahmanyan appears in 4 of 6 classes and is the majority voice
  in several. He goes entirely in train - excluding him would gut multiple
  classes at once, and the constraint that actually matters is that no
  artist straddles both sets, not that train is artist-balanced.
- Every raga needs at least one non-Sanjay artist held out for test, or it
  has no test data at all. Processing ragas in a fixed order, whichever
  non-Sanjay artist has the fewest clips is assigned to test *unless* one
  of that raga's artists is already assigned (from an earlier raga, since
  several artists sing multiple ragas) - in which case the raga is already
  covered and nothing new is forced.
- Every artist not forced into test this way defaults to train, to keep as
  much training data as possible.

This can still produce uneven test-set sizes per class (an artist forced
into test by one raga carries their *other* ragas' clips into test too,
even if that raga didn't need forcing) - the report below makes this
visible rather than hiding it behind a summary number.
"""
import numpy as np
import pandas as pd
from pathlib import Path

ANCHOR_ARTIST = "Sanjay Subrahmanyan"


def compute_split(clip_manifest_csv: Path) -> dict:
    """Returns {artist_name: "train" | "test"}."""
    df = pd.read_csv(clip_manifest_csv)
    artist_split = {ANCHOR_ARTIST: "train"}

    for raga in sorted(df["raga"].unique()):
        raga_df = df[df["raga"] == raga]
        counts = raga_df.groupby("artist").size()
        non_anchor = counts.drop(index=ANCHOR_ARTIST, errors="ignore").sort_values()

        already_test = [a for a in non_anchor.index if artist_split.get(a) == "test"]
        if already_test:
            continue  # this raga already has test coverage via a shared artist

        if len(non_anchor) == 0:
            print(f"WARNING: {raga} has no non-anchor artist at all - cannot get test coverage.")
            continue

        forced_artist = non_anchor.index[0]  # fewest clips among unassigned options
        artist_split[forced_artist] = "test"

    # everyone else not yet assigned defaults to train
    for artist in df["artist"].unique():
        artist_split.setdefault(artist, "train")

    return artist_split


def apply_split(feature_npz: Path, artist_split: dict, X: np.ndarray):
    """X holds the features to split, one row per clip in feature_npz."""
    data = np.load(feature_npz, allow_pickle=True)
    y, artist = data["y"], data["artist"]

    split_labels = np.array([artist_split.get(a, "train") for a in artist])
    train_mask = split_labels == "train"
    test_mask = split_labels == "test"

    return {
        "X_train": X[train_mask], "y_train": y[train_mask], "artist_train": artist[train_mask],
        "X_test": X[test_mask], "y_test": y[test_mask], "artist_test": artist[test_mask],
    }


def print_report(clip_manifest_csv: Path, artist_split: dict):
    df = pd.read_csv(clip_manifest_csv)
    df["split"] = df["artist"].map(artist_split).fillna("train")

    print("=== Artist -> split assignment ===")
    for artist, split in sorted(artist_split.items(), key=lambda kv: (kv[1], kv[0])):
        n_clips = (df["artist"] == artist).sum()
        print(f"  {split:5s}  {artist:30s} ({n_clips} clips)")

    print("\n=== Per-raga train/test clip counts ===")
    pivot = df.groupby(["raga", "split"]).size().unstack(fill_value=0)
    for col in ("train", "test"):
        if col not in pivot.columns:
            pivot[col] = 0
    pivot["test_artists"] = df[df["split"] == "test"].groupby("raga")["artist"].nunique()
    print(pivot.to_string())


if __name__ == "__main__":
    clip_manifest = Path("data/processed/clip_manifest.csv")
    split = compute_split(clip_manifest)
    print_report(clip_manifest, split)
