"""Tests for importing your own recordings, using generated audio."""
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
import soundfile as sf

from data_prep.extract_other_ragas import find_other_recordings
from data_prep.import_recordings import add_my_recordings, import_recordings, load_manifests, read_recordings

SR = 22050


class ImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def listing(self, *rows, seconds=36):
        t = np.arange(SR * seconds) / SR
        sf.write(self.dir / "a.wav", 0.3 * np.sin(2 * np.pi * 196 * t), SR)
        path = self.dir / "recordings.csv"
        path.write_text("file,raga,artist,tonic_hz\n" + "\n".join(rows), encoding="utf-8")
        return path

    def test_import_and_combine_with_saraga(self):
        out = self.dir / "my_pitch_manifest.csv"
        with contextlib.redirect_stdout(io.StringIO()):
            df = import_recordings(self.listing("a.wav,Mohanam,Singer 1,98"), out)
        self.assertEqual(len(df), 2)  # windows at 0 and 15 s
        self.assertAlmostEqual(df["tonic_hz"][0], 196, delta=2)
        self.assertTrue(all(Path(p).exists() for p in df["pitch_path"]))

        saraga = pd.DataFrame([{"recording_id": "s1", "raga": "todi"}])
        both, tonics = add_my_recordings(saraga, out)
        self.assertEqual(both["raga"].tolist(), ["todi", "mohanam", "mohanam"])
        self.assertEqual(tonics, {"my_a": 98.0})

    def test_nothing_imported_leaves_saraga_alone(self):
        saraga = pd.DataFrame([{"recording_id": "s1"}])
        both, tonics = add_my_recordings(saraga, self.dir / "none.csv")
        self.assertIs(both, saraga)
        self.assertEqual(tonics, {})

    def test_your_recordings_can_add_a_raga(self):
        def save(name, rows):
            pd.DataFrame(rows).to_csv(self.dir / name, index=False)
            return self.dir / name

        saraga = save("saraga.csv", [{"recording_id": "s1", "raga": "todi", "clip_path": "s1.wav"}])
        other = save("other.csv", [
            {"recording_id": r, "raga": raga, "audio_path": f"{r}.mp3", "pitch_path": f"{r}_30s_pitch.npz",
             "annotated_tonic_hz": 150.0} for r, raga in (("k", "kamās"), ("b", "behāg"))])
        for raga, known_ids, other_ids in (("kamas", ["s1", "my_a", "k"], ["b"]), ("todi", ["s1", "my_a"], ["k", "b"])):
            mine = save("mine.csv", [{"recording_id": "my_a", "raga": raga, "annotated_tonic_hz": 196.0}])
            known, tonics, rest = load_manifests(saraga, other, mine)
            self.assertEqual((known["recording_id"].tolist(), rest["recording_id"].tolist()), (known_ids, other_ids))
            self.assertEqual(set(tonics), set(known_ids) - {"s1"})
        known, tonics, _ = load_manifests(saraga, other, save("mine.csv", [
            {"recording_id": "my_a", "raga": "kamas", "annotated_tonic_hz": 196.0}]))
        self.assertEqual((known["raga"].iloc[2], known["clip_path"].iloc[2], tonics["k"]), ("kamas", "k.mp3@30s", 150.0))
        self.assertIsNone(load_manifests(saraga, self.dir / "none.csv", mine)[2])

    def test_all_problems_are_reported_together(self):
        path = self.listing("a.wav,mohana,Singer 1,G", "gone.wav,todi,,196", "a.wav,todi,Singer 1,196")
        with self.assertRaises(ValueError) as caught:
            read_recordings(path)
        for text in ("unknown raga 'mohana'", "tonic_hz must be", "gone.wav: file not found",
                     "gone.wav: artist is empty", "a: listed more than once"):
            self.assertIn(text, str(caught.exception))

    def test_too_short(self):
        with self.assertRaisesRegex(ValueError, "longer than 20 seconds"):
            read_recordings(self.listing("a.wav,todi,Singer 1,196", seconds=10))


class OtherRagasTest(unittest.TestCase):
    def test_known_ragas_and_ragamalikas_are_left_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            for i, (common, name) in enumerate([
                ("Thodi", "Tōḍi"), ("", "Mōhanaṁ"), ("ragamalika", "Rāgamālika"), ("Kamas", "Kamās"),
            ]):
                folder = Path(tmp) / str(i)
                folder.mkdir()
                (folder / "x.json").write_text(json.dumps(
                    {"raaga": [{"common_name": common, "name": name}], "mbid": str(i)}), encoding="utf-8")
                (folder / "x.mp3").touch()
                (folder / "x.ctonic.txt").write_text("150")
            df = find_other_recordings(Path(tmp))
        self.assertEqual(df["raga"].tolist(), ["kamās"])
        self.assertEqual(df["annotated_tonic_hz"].tolist(), [150.0])


if __name__ == "__main__":
    unittest.main()
