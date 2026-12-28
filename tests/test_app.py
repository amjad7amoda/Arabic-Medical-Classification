import http.client
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest

from medical_question_classifier import Classifier, Prediction, Score, __version__
from medical_question_classifier.app import create_server
from medical_question_classifier.classifier import LABELS, MODELS, light_clean


class ClassifierTests(unittest.TestCase):
    def test_clean(self):
        self.assertEqual(light_clean("  أَلــــم   ١٢٫٣ https://example.org "), "ألم 12.3")

    def test_invalid_input_and_absent_weights(self):
        with TemporaryDirectory() as folder:
            classifier = Classifier(folder)
            for value in ("  ", "x" * 2001):
                with self.assertRaises(ValueError):
                    classifier.predict(value)
            with self.assertRaises(FileNotFoundError):
                classifier.predict("test")
            for spec in MODELS:
                (Path(folder) / f"{spec.tag}_best.pt").write_bytes(b"test")
            self.assertFalse(classifier.missing_models)
            (Path(folder) / "bundled").touch()
            self.assertEqual(len(classifier.missing_models), 3)


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = type("Fake", (), {"device": "cpu", "missing_models": ()})()
        cls.classifier.predict = lambda text: Prediction(tuple(
            Score(i, label, 0.1) for i, label in enumerate(LABELS)))
        cls.server = create_server(cls.classifier)
        cls.thread = Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def request(self, path, status=200, payload=None):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request("GET" if payload is None else "POST", path,
                         None if payload is None else json.dumps(payload))
            resp = conn.getresponse()
            self.assertEqual(resp.status, status)
            return resp.read().decode()
        finally:
            conn.close()

    def test_assets_and_status(self):
        self.assertIn("v" + __version__, self.request("/"))
        for path in ("/style.css", "/app.js"):
            self.assertTrue(self.request(path))
        self.assertTrue(json.loads(self.request("/api/status"))["ready"])

    def test_predict(self):
        for text in ("", " ", "a" * 2001, None, 1):
            self.request("/api/predict", 400, {"text": text})
        result = json.loads(self.request("/api/predict", 200, {"text": "سؤال"}))
        self.assertEqual(len(result["scores"]), 10)

    def test_missing(self):
        self.classifier.missing_models = ("missing",)
        try:
            self.assertFalse(json.loads(self.request("/api/status"))["ready"])
            self.request("/api/predict", 503, {"text": "test"})
        finally:
            self.classifier.missing_models = ()


if __name__ == "__main__":
    unittest.main()
