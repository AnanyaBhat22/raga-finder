"""Tests for tonic estimation, features, dataset manifest and artist split.

They use made-up pitch tracks, so they don't need the Saraga data.
"""
import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from data_prep.annotated_tonic import load_annotated_tonics
from data_prep.build_metadata import build_manifest
from data_prep.extract_pitch import estimate_tonic
from features.artist_split import compute_split
from features.note_transitions import pitch_to_transitions, to_semitone_histogram
from features.pitch_histogram import N_BINS, clip_to_histogram

SA = 146.8
STEP = 0.01  # seconds per frame


def track(*notes, tonic=SA):
    """Build (f0, voiced_flag, times) from (semitones above Sa, seconds);
    None as the note is silence."""
    f0 = np.concatenate([
        np.full(round(sec / STEP), np.nan if n is None else tonic * 2 ** (n / 12)) for n, sec in notes
    ])
    return f0, ~np.isnan(f0), np.arange(len(f0)) * STEP


class TonicTest(unittest.TestCase):
    def test_most_held_note_wins(self):
        f0, voiced, _ = track((0, 5), (7, 2), (4, 2), (None, 9))
        tonic, confidence = estimate_tonic(f0, voiced)
        self.assertAlmostEqual(tonic, SA, places=3)
        self.assertAlmostEqual(confidence, 5 / 9, places=3)

    def test_no_voiced_frames(self):
        f0, voiced, _ = track((None, 1))
        self.assertEqual(estimate_tonic(f0, voiced), (None, None))


class TransitionTest(unittest.TestCase):
    def table(self, *clip, tonic=SA):
        return pitch_to_transitions(*clip, tonic).reshape(12, 12)

    def test_held_note_is_on_the_diagonal(self):
        self.assertAlmostEqual(self.table(*track((7, 2)))[7, 7], 1.0)

    def test_direction_is_kept(self):
        up = self.table(*track((0, 1), (4, 1)))
        self.assertGreater(up[0, 4], 0)
        self.assertEqual(up[4, 0], 0)
        self.assertAlmostEqual(up.sum(), 1.0)

    def test_lag_is_0_3_seconds(self):
        # 200 frames, 30-frame lag: 170 pairs, of which 30 straddle the change.
        self.assertAlmostEqual(self.table(*track((0, 1), (4, 1)))[0, 4], 30 / 170)

    def test_octave_and_small_detuning_do_not_matter(self):
        base = self.table(*track((0, 1), (4, 1)))
        np.testing.assert_allclose(self.table(*track((12, 1), (16, 1))), base)
        np.testing.assert_allclose(self.table(*track((-0.3, 1), (4.3, 1))), base)

    def test_same_melody_in_another_key(self):
        base = self.table(*track((0, 1), (7, 1)))
        np.testing.assert_allclose(self.table(*track((0, 1), (7, 1), tonic=200), tonic=200), base)

    def test_silence_gives_zeros(self):
        self.assertEqual(self.table(*track((None, 2))).sum(), 0)

    def test_semitone_histogram_drops_order(self):
        rows = np.vstack([pitch_to_transitions(*track((0, 2), (4, 2)), SA)])
        hist = to_semitone_histogram(rows)
        self.assertEqual(hist.shape, (1, 12))
        self.assertAlmostEqual(hist.sum(), 1.0)
        self.assertEqual(set(np.flatnonzero(hist[0])), {0, 4})


class FileTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def test_histogram_bins(self):
        f0, voiced, times = track((4.1, 2))  # 410 cents -> the 400-420 bin
        np.savez(self.dir / "clip.npz", f0=f0, voiced_flag=voiced, times=times)
        hist = clip_to_histogram(str(self.dir / "clip.npz"), SA)
        self.assertEqual(len(hist), N_BINS)
        self.assertAlmostEqual(hist[20], 1.0, places=5)

    def tonic_manifest(self, text):
        if text is not None:
            (self.dir / "Song.ctonic.txt").write_text(text, encoding="utf-8")
        manifest = self.dir / "manifest.csv"
        pd.DataFrame([{"audio_path": self.dir / "Song.mp3", "recording_id": "r1"}]).to_csv(manifest, index=False)
        return manifest

    def test_annotated_tonic_is_read(self):
        self.assertEqual(load_annotated_tonics(self.tonic_manifest("146.8\n")), {"r1": 146.8})

    def test_missing_annotation_is_an_error(self):
        with self.assertRaises(FileNotFoundError):
            load_annotated_tonics(self.tonic_manifest(None))

    def test_invalid_annotation_is_an_error(self):
        with self.assertRaises(ValueError):
            load_annotated_tonics(self.tonic_manifest("0"))

    def test_manifest_merges_spellings_and_skips_cousin_ragas(self):
        for i, raga in enumerate(["Thodi", "Tōḍi", "Sindhubhairavi"]):
            (self.dir / f"{i}.json").write_text(
                json.dumps({"raaga": [{"common_name": raga}], "mbid": str(i)}), encoding="utf-8")
            (self.dir / f"{i}.mp3").touch()
        with contextlib.redirect_stdout(io.StringIO()):
            df = build_manifest(self.dir, self.dir / "out.csv")
        self.assertEqual(df["raga"].tolist(), ["todi", "todi"])

    def test_split_holds_out_an_artist_for_every_raga(self):
        clips = [("todi", "Sanjay Subrahmanyan")] * 9 + [("todi", "A")] * 2 + [("todi", "B")] * 5
        clips += [("kalyani", "C")] * 3 + [("kalyani", "Sanjay Subrahmanyan")]
        path = self.dir / "clips.csv"
        pd.DataFrame(clips, columns=["raga", "artist"]).to_csv(path, index=False)
        self.assertEqual(compute_split(path), {
            "Sanjay Subrahmanyan": "train", "A": "test", "B": "train", "C": "test",
        })


if __name__ == "__main__":
    unittest.main()
