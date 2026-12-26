"""Tests for finding the tonic from melody and drone, using generated audio."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib
import numpy as np
import pandas as pd

from data_prep import annotated_tonic
from data_prep.extract_pitch import estimate_tonic
from features.tonic import GRID_HZ, drone_spectrum, rank_tonics, tonic_candidates
from models.predict import TONIC_MODEL_PATH

SR = 22050
SA = 146.8


def cents_off(a, b):
    return abs((1200 * np.log2(a / b) + 600) % 1200 - 600)


def melody(*notes, tonic=SA):
    """(f0, voiced_flag, times) from (semitones above Sa, seconds)."""
    f0 = np.concatenate([np.full(round(sec * 100), tonic * 2 ** (n / 12)) for n, sec in notes])
    return f0, np.ones(len(f0), dtype=bool), np.arange(len(f0)) * 0.01


def tanpura(tonic=SA, seconds=8):
    """Low Pa, Sa, Sa and low Sa sounding together, each with harmonics."""
    t = np.arange(SR * seconds) / SR
    strings = (tonic * 0.75, tonic, tonic * 1.001, tonic / 2)
    audio = sum(np.sin(2 * np.pi * s * h * t) / h for s in strings for h in range(1, 8))
    return 0.05 * audio + np.random.default_rng(0).normal(0, 1e-3, len(t))


class DroneTest(unittest.TestCase):
    def test_steady_tone_stands_out(self):
        t = np.arange(SR * 5) / SR
        steady = drone_spectrum(0.2 * np.sin(2 * np.pi * 220 * t), SR)[0]
        self.assertLess(cents_off(GRID_HZ[steady.argmax()], 220), 15)

    def test_passing_tone_is_not_steady(self):
        t = np.arange(SR * 10) / SR
        audio = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.2 * np.sin(2 * np.pi * 330 * t) * (t < 3)
        audio += np.random.default_rng(0).normal(0, 1e-3, len(t))
        steady = drone_spectrum(audio, SR)[0]
        at = lambda hz: steady[np.abs(GRID_HZ / hz - 1) < 0.01].max()
        self.assertGreater(at(220), at(330) + 10)

    def test_very_short_audio(self):
        self.assertEqual(drone_spectrum(np.zeros(500), SR).shape, (3, 600))


class CandidateTest(unittest.TestCase):
    drone = np.zeros((3, 600))

    def test_every_held_note_is_a_candidate(self):
        tonics, X = tonic_candidates([melody((0, 3), (4, 2), (7, 4))], [self.drone])
        self.assertEqual(X.shape, (3, 132))
        for n in (0, 4, 7):
            self.assertLess(min(cents_off(t, SA * 2 ** (n / 12)) for t in tonics), 10)

    def test_melody_features_are_relative_to_the_candidate(self):
        tonics, X = tonic_candidates([melody((0, 6), (7, 4))], [self.drone])
        sa = X[np.argmin([cents_off(t, SA) for t in tonics])]
        self.assertAlmostEqual(sa[0], 0.6, places=2)
        self.assertAlmostEqual(sa[7], 0.4, places=2)

    def test_same_features_for_any_singer(self):
        a, b = (tonic_candidates([melody((0, 6), (4, 2), (7, 4), tonic=t)], [drone_spectrum(tanpura(t), SR)])[1]
                for t in (130.0, 130.0 * 2 ** (2 / 12)))
        np.testing.assert_allclose(a[:, :24], b[:, :24], atol=0.01)

    def test_too_little_pitch(self):
        self.assertEqual(tonic_candidates([melody((0, 0.1))], [self.drone]), (None, None))
        self.assertEqual(rank_tonics(None, None, None), [])


class SavedModelTest(unittest.TestCase):
    def test_drone_beats_the_most_held_note(self):
        """A singer who stays on Pa: the most held note is wrong, the drone isn't."""
        clip = melody((7, 6), (0, 2), (4, 3), (2, 1.5), (9, 1.5), (11, 1), (0, 2))
        self.assertGreater(cents_off(estimate_tonic(clip[0], clip[1])[0], SA), 400)
        ranked = rank_tonics(joblib.load(TONIC_MODEL_PATH), *tonic_candidates([clip], [drone_spectrum(tanpura(), SR)]))
        self.assertLess(cents_off(ranked[0][0], SA), 20)
        self.assertEqual(ranked, sorted(ranked, key=lambda r: -r[1]))


class CorrectionTest(unittest.TestCase):
    def test_known_wrong_annotation_is_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = []
            for rid, hz in (("wrong", 200.0), ("fine", 150.0)):
                folder = Path(tmp) / rid
                folder.mkdir()
                (folder / "x.ctonic.txt").write_text(str(hz))
                rows.append({"recording_id": rid, "audio_path": str(folder / "x.mp3")})
            pd.DataFrame(rows).to_csv(Path(tmp) / "m.csv", index=False)
            with mock.patch.dict(annotated_tonic.TONIC_CORRECTIONS, {"wrong": 133.3}):
                self.assertEqual(annotated_tonic.load_annotated_tonics(Path(tmp) / "m.csv"),
                                 {"wrong": 133.3, "fine": 150.0})


if __name__ == "__main__":
    unittest.main()
