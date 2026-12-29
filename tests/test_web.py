"""Tests for the web page's server. Predictions are faked."""
import http.client
import json
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import soundfile as sf

from models import predict
from web import server as web

RESULT = {"ranked": [("todi", 0.6), ("kalyani", 0.1)], "other_score": 0.2, "confident": True,
          "too_short": False, "sa_choices": [], "tonic_hz": 196.0, "n_clips": 40}


class WebTest(unittest.TestCase):
    def setUp(self):
        self.server = web.make_server(0)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.seen = []
        patch = mock.patch.object(predict, "predict_file", side_effect=self.fake_predict)
        self.predict = patch.start()
        self.addCleanup(patch.stop)
        self.outcome = RESULT

    def fake_predict(self, path, tonic_hz=None):
        self.seen.append((path, path.read_bytes(), tonic_hz))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome

    def request(self, method, path, body=None, **headers):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(connection.close)
        connection.request(method, path, body, headers)
        response = connection.getresponse()
        return response, response.read()

    def post(self, path="/predict?type=.mp3", body=b"audio", **headers):
        response, data = self.request("POST", path, body, **headers)
        return response.status, json.loads(data)

    def test_only_this_computer_can_connect(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_page(self):
        response, body = self.request("GET", "/")
        self.assertEqual(response.status, 200)
        self.assertIn(b"Raga finder", body)
        self.assertIn(b"mohanam, shankarabharanam and todi.", body)
        self.assertIn("connect-src 'self'", response.getheader("Content-Security-Policy"))
        self.assertEqual(self.request("GET", "/../main.py")[0].status, 404)

    def test_prediction(self):
        status, body = self.post("/predict?type=.mp3&tonic=196")
        self.assertEqual(status, 200)
        self.assertEqual((body["verdict"], body["tonic_given"]), ("Raga: todi", True))
        self.assertEqual(body["ranked"][0], ["todi", 0.6])
        path, audio, tonic_hz = self.seen[0]
        self.assertEqual((path.suffix, audio, tonic_hz), (".mp3", b"audio", 196.0))
        self.assertFalse(path.exists(), "the upload should be deleted")

    def test_sa_is_worked_out_when_not_given(self):
        self.assertFalse(self.post("/predict?type=.wav&tonic=")[1]["tonic_given"])
        self.assertIsNone(self.seen[0][2])

    def test_strange_file_type_is_not_used(self):
        self.post("/predict?type=.exe")
        self.assertEqual(self.seen[0][0].suffix, ".wav")

    def test_bad_requests(self):
        self.assertEqual(self.post("/predict?tonic=5")[1]["error"], "bad_tonic")
        self.assertEqual(self.post("/predict?tonic=nan")[1]["error"], "bad_tonic")
        self.assertEqual(self.post(body=b"")[1]["error"], "empty")
        self.assertEqual(self.post("/other")[0], 404)
        with mock.patch.object(web, "MAX_UPLOAD_BYTES", 3):
            self.assertEqual(self.post()[0], 413)
        self.assertEqual(self.seen, [])

    def test_other_websites_are_turned_away(self):
        self.assertEqual(self.post(Origin="https://example.com")[0], 403)
        self.assertEqual(self.post(Host="example.com")[0], 403)
        self.assertEqual(self.request("GET", "/", Host="example.com")[0].status, 403)
        self.assertEqual(self.seen, [])
        self.assertEqual(self.post(Origin=f"http://127.0.0.1:{self.port}")[0], 200)

    def test_failures_are_explained_and_cleaned_up(self):
        for outcome, status, error in (
            (sf.LibsndfileError(1), 415, "unreadable"),
            ({**RESULT, "ranked": []}, 422, "no_melody"),
            (RuntimeError("boom"), 500, "failed"),
        ):
            self.outcome = outcome
            with mock.patch.object(web.Handler, "log_error"):
                code, body = self.post()
            self.assertEqual((code, body["error"]), (status, error))
            self.assertNotIn("boom", body["message"])
            self.assertFalse(self.seen[-1][0].exists())


if __name__ == "__main__":
    unittest.main()
