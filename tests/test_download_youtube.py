"""Tests for the YouTube script. Nothing is downloaded."""
import contextlib
import csv
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_prep import download_youtube as yt


class DownloadYoutubeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def run_main(self, *links, save):
        out = io.StringIO()
        with mock.patch.object(yt, "save_audio", side_effect=save) as fake, contextlib.redirect_stdout(out):
            code = yt.main([*links, "--output", str(self.dir)])
        return code, out.getvalue(), [c.args[0] for c in fake.call_args_list]

    def test_one_bad_link_does_not_stop_the_rest(self):
        def save(link, folder):
            if link == "bad":
                raise yt.Problem("video unavailable")
            return folder / f"{link}.wav", link == "new"

        code, out, tried = self.run_main("new", "bad", "old", "new", save=save)
        self.assertEqual((code, tried), (1, ["new", "bad", "old"]))
        for text in ("Saved: new.wav", "Failed: video unavailable", "Already have: old.wav", "2 of 3 ready"):
            self.assertIn(text, out)

    def test_pasted_links(self):
        with mock.patch("builtins.input", side_effect=["a ", "b c", ""]):
            code, _, tried = self.run_main(save=lambda link, folder: (folder / link, True))
        self.assertEqual((code, tried), (0, ["a", "b", "c"]))

    def test_no_links(self):
        with mock.patch("builtins.input", side_effect=EOFError):
            self.assertEqual(self.run_main(save=None)[0], 1)

    def test_finds_a_saved_video_by_its_id(self):
        song = self.dir / "Song [a-B_1].wav"
        song.touch()
        self.assertEqual(yt.find_saved(self.dir, "a-B_1"), song)
        self.assertIsNone(yt.find_saved(self.dir, "B_1"))

    def test_list_of_downloads(self):
        row = dict.fromkeys(yt.FIELDS, "x")
        yt.note_download(self.dir, {**row, "title": "கமாஸ்"})
        yt.note_download(self.dir, row)
        with (self.dir / "downloads.csv").open(encoding="utf-8-sig", newline="") as f:
            self.assertEqual([r["title"] for r in csv.DictReader(f)], ["கமாஸ்", "x"])

    def test_titles(self):
        for title, raga, fits in (
            ("Brochevarevarura | Khamas | Adi", "kamas", True),
            ("Sujana Jeevana - Raga Kamās", "Khamas", True),
            ("Mate - Khamach daru varnam", "kamas", True),
            ("Raga Khamaj Thumri", "kamas", False),
            ("Khamas on violin", "kamas", False),
            ("Bala Gopala | Bhairavi", "bhairavi", True),
            ("Sindhu Bhairavi thillana", "bhairavi", False),
            ("Anandabhairavi", "bhairavi", False),
            ("Raag Bhairavi", "bhairavi", False),
            ("Bhairavi Raagam", "bhairavi", True),
            ("Endaro Mahanubhavulu", "kamas", False),
            ("Endukani - Sankarabharanam", "shankarabharanam", True),
            ("Kaddanuvariki - Thodi", "todi", True),
            ("O Rangasayee | Kambodhi", "kambhoji", True),
            ("Hari Kambhoji", "kambhoji", False),
            ("Dinamani Vamsa | Hari Kambhoji", "hari kambhoji", True),
        ):
            with self.subTest(title):
                self.assertEqual(yt.title_fits(title, raga), fits)

    def test_choice(self):
        self.assertEqual(yt.read_choice("1, 3 5-7 3", 8), [1, 3, 5, 6, 7])
        self.assertEqual(yt.read_choice("", 8), [])
        for bad in ("0", "9", "x", "3-1"):
            with self.assertRaises(ValueError):
                yt.read_choice(bad, 8)

    def test_search_then_choose(self):
        videos = [{"id": i, "title": i, "duration": 300} for i in ("aa", "bb")]
        with mock.patch.object(yt, "search", return_value=videos), mock.patch("builtins.input", side_effect=["7", "2"]):
            code, out, tried = self.run_main("--raga", "kamas", save=lambda link, folder: (folder / "x", True))
        self.assertEqual((code, tried), (0, ["https://www.youtube.com/watch?v=bb"]))
        self.assertIn("'7' is not a number from 1 to 2", out)


if __name__ == "__main__":
    unittest.main()
