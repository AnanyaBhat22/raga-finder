"""Tests for predicting a file, using the saved model and generated audio."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import soundfile as sf

import main
from models import predict
from models.predict import (
    TONIC_LEAD, answer, sa_name, MAX_CLIPS, MIN_CLIPS_FOR_TONIC, MIN_SCORE, OTHER, classify_pitch, clip_starts, judge, pick_evenly, predict_file,
)

SR = 22050


class StubModel:
    """Always returns the same scores."""

    def __init__(self, top):
        self.classes_ = np.array(["kalyani", "todi"])
        self.top = top

    def predict_proba(self, X):
        return np.tile([1 - self.top, self.top], (len(X), 1))

    def decision_function(self, X):  # when standing in for the tonic finder
        return np.zeros(len(X))


def held_note(hz, frames=200):
    return np.full(frames, float(hz)), np.ones(frames, dtype=bool), np.arange(frames) * 0.01


def run_cli(*args):
    out = io.StringIO()
    with mock.patch.object(sys, "argv", ["main.py", *map(str, args)]), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = main.main()
    return code, out.getvalue()


class ClassifyTest(unittest.TestCase):
    def test_pick_evenly(self):
        self.assertEqual(pick_evenly(3, 5).tolist(), [0, 1, 2])
        self.assertEqual(pick_evenly(100, 4).tolist(), [12, 37, 62, 87])

    def test_clip_starts(self):
        self.assertEqual(clip_starts(5).tolist(), [0])
        self.assertEqual(clip_starts(50).tolist(), [0, 15, 30])
        self.assertEqual(len(clip_starts(3600)), MAX_CLIPS)

    def test_tonic_is_pooled_unless_given(self):
        clips = [held_note(150), held_note(150), held_note(200)]
        self.assertAlmostEqual(classify_pitch(StubModel(0.9), clips)[1], 150)
        self.assertEqual(classify_pitch(StubModel(0.9), clips, 200.0)[1], 200.0)

    def test_no_pitch_gives_no_scores(self):
        f0, _, times = held_note(150)
        silent = (np.full_like(f0, np.nan), np.zeros(len(f0), dtype=bool), times)
        self.assertIsNone(classify_pitch(StubModel(0.9), [silent])[0])


class JudgeTest(unittest.TestCase):
    classes = np.array(["kalyani", OTHER, "todi"])

    def test_clear_lead_over_other(self):
        ranked, other, clear = judge(self.classes, np.array([0.2, 0.3, 0.5]))
        self.assertEqual(ranked, [("todi", 0.5), ("kalyani", 0.2)])
        self.assertEqual((other, clear), (0.3, True))

    def test_small_lead_is_not_enough(self):
        self.assertFalse(judge(self.classes, np.array([0.1, 0.42, 0.48]))[2])

    def test_other_is_never_the_named_raga(self):
        ranked, _, clear = judge(self.classes, np.array([0.1, 0.7, 0.2]))
        self.assertEqual((ranked[0][0], clear), ("todi", False))

    def test_model_without_other_uses_the_score(self):
        self.assertTrue(judge(np.array(["kalyani", "todi"]), np.array([0.4, 0.6]))[2])
        self.assertFalse(judge(np.array(["a", "b", "c", "d"]), np.array([0.3, 0.3, 0.2, 0.2]))[2])


class DoubtfulSaTest(unittest.TestCase):
    """Two notes that could both be Sa, as when Pa is taken for Sa."""

    def ask(self, by_tonic, *tonics):
        """by_tonic is {tonic: (kalyani, todi, other)}."""
        clf = mock.Mock(classes_=np.array(["kalyani", "todi", OTHER]))
        with mock.patch.object(predict, "classify_pitch", side_effect=lambda _c, _p, hz: (np.array(by_tonic[hz]), hz)):
            return answer(clf, [], list(tonics))

    def test_two_clear_ragas_are_left_open(self):
        r = self.ask({292.0: (0.1, 0.6, 0.3), 196.0: (0.5, 0.2, 0.3)}, (292.0, 1.0), (196.0, 0.0))
        self.assertFalse(r["confident"])
        self.assertEqual([(c["tonic_hz"], c["ranked"][0][0]) for c in r["sa_choices"]], [(292.0, "todi"), (196.0, "kalyani")])
        self.assertIn("depends on which note is Sa", predict.verdict(r))

    def test_no_doubt_otherwise(self):
        todi, kalyani, weak = (0.1, 0.6, 0.3), (0.5, 0.2, 0.3), (0.35, 0.25, 0.4)
        for name, second, score in (("unlikely Sa", kalyani, 1.0 - TONIC_LEAD), ("same raga", todi, 0.9), ("weak raga", weak, 0.9)):
            with self.subTest(name):
                r = self.ask({292.0: todi, 196.0: second}, (292.0, 1.0), (196.0, score))
                self.assertEqual((r["confident"], r["sa_choices"], r["tonic_hz"]), (True, [], 292.0))

    def test_note_names(self):
        self.assertEqual([sa_name(hz) for hz in (196.0, 392.0, 292.0, 130.8, 207.7)], ["G", "G", "D", "C", "G#"])

    def test_command_shows_both(self):
        r = self.ask({292.0: (0.1, 0.6, 0.3), 196.0: (0.5, 0.2, 0.3)}, (292.0, 1.0), (196.0, 0.0))
        with mock.patch.object(predict, "predict_file", return_value={**r, "too_short": False, "n_clips": 11}):
            code, out = run_cli("predict", __file__)
        self.assertEqual(code, 0)
        self.assertIn("If Sa is D: todi   (--tonic 292.0)", out)
        self.assertIn("If Sa is G: kalyani   (--tonic 196.0)", out)


class ConfidenceTest(unittest.TestCase):
    """The rules for when an answer is confident, without real pitch tracking."""

    def result(self, n_clips, top, tonic=None):
        seconds = predict.CLIP_SECONDS + (n_clips - 1) * predict.HOP_SECONDS
        with mock.patch.object(predict.joblib, "load", return_value=StubModel(top)), \
                mock.patch.object(predict.sf, "info", return_value=mock.Mock(duration=seconds)), \
                mock.patch.object(predict.joblib, "Parallel", return_value=list), \
                mock.patch.object(predict.joblib, "delayed", return_value=lambda *_: (held_note(150), np.zeros((3, 600)))):
            return predict_file(Path("any.wav"), tonic_hz=tonic)

    def test_enough_audio_is_confident(self):
        r = self.result(MIN_CLIPS_FOR_TONIC, 0.9)
        self.assertEqual((r["n_clips"], r["confident"]), (MIN_CLIPS_FOR_TONIC, True))
        self.assertEqual(r["ranked"][0][0], "todi")

    def test_short_audio_needs_a_given_tonic(self):
        r = self.result(MIN_CLIPS_FOR_TONIC - 1, 0.9)
        self.assertEqual((r["too_short"], r["confident"]), (True, False))
        self.assertTrue(self.result(1, 0.9, tonic=150.0)["confident"])

    def test_pitch_tracking_is_prepared_before_going_parallel(self):
        """Otherwise a first run can leave librosa crashing from then on."""
        calls = []
        with mock.patch.object(predict, "prepare_pitch_tracking", side_effect=lambda: calls.append("prepare")), \
                mock.patch.object(predict.sf, "info", side_effect=lambda _: mock.Mock(duration=60)), \
                mock.patch.object(predict.joblib, "load", return_value=StubModel(0.9)), \
                mock.patch.object(predict.joblib, "Parallel", side_effect=lambda **_: calls.append("parallel") or list), \
                mock.patch.object(predict.joblib, "delayed", return_value=lambda *_: (held_note(150), np.zeros((3, 600)))):
            predict_file(Path("any.wav"))
        self.assertEqual(calls, ["prepare", "parallel"])

    def test_low_score_is_not_confident(self):
        with mock.patch.object(predict, "MIN_SCORE", 0.7):
            self.assertFalse(self.result(MAX_CLIPS, 0.6)["confident"])
        self.assertLess(MIN_SCORE, 0.6)

    def test_long_audio_is_capped(self):
        self.assertEqual(self.result(MAX_CLIPS * 3, 0.9)["n_clips"], MAX_CLIPS)


class CommandTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, audio):
        sf.write(self.dir / "a.wav", audio, SR)
        return self.dir / "a.wav"

    def test_saved_model_on_a_generated_melody(self):
        t = np.arange(SR) / SR
        melody = [0.3 * np.sin(2 * np.pi * 146.8 * 2 ** (n / 12) * t) for n in (0, 4, 7, 0)]
        code, out = run_cli("predict", self.write(np.concatenate(melody)))
        self.assertEqual(code, 0, out)
        self.assertIn("Not sure.", out)
        self.assertIn("Closest match:", out)
        self.assertIn("under about a minute and a half", out)
        self.assertIn("Tonic: 14", out)

    def test_unknown_raga_message(self):
        result = {"ranked": [("todi", 0.2)], "other_score": 0.7, "confident": False,
                  "too_short": False, "sa_choices": [], "tonic_hz": 196.0, "n_clips": 40}
        with mock.patch.object(predict, "predict_file", return_value=result):
            code, out = run_cli("predict", self.write(np.zeros(SR)))
        self.assertEqual(code, 0)
        self.assertIn("It may be a raga I don't know. Closest match: todi", out)

    def test_missing_tonic_finder(self):
        with mock.patch.object(predict, "TONIC_MODEL_PATH", self.dir / "none.joblib"):
            code, out = run_cli("predict", self.write(np.zeros(SR)))
        self.assertEqual(code, 1)
        self.assertIn("No saved tonic finder", out)

    def test_silence(self):
        code, out = run_cli("predict", self.write(np.zeros(SR * 2)))
        self.assertEqual(code, 1)
        self.assertIn("No clear melody", out)

    def test_not_audio(self):
        (self.dir / "bad.wav").write_text("not audio")
        code, out = run_cli("predict", self.dir / "bad.wav")
        self.assertEqual(code, 1)
        self.assertIn("Can't read this audio file", out)

    def test_missing_file(self):
        code, out = run_cli("predict", self.dir / "nope.wav")
        self.assertEqual(code, 1)
        self.assertIn("File not found", out)

    def test_silly_tonic_is_rejected(self):
        with self.assertRaises(SystemExit):
            run_cli("predict", "a.wav", "--tonic", "5")


if __name__ == "__main__":
    unittest.main()
