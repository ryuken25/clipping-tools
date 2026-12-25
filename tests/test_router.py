"""The AI connection against a fake OpenAI-style server.  python -m unittest discover tests"""
import base64
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="clipper-test-"))
os.environ["CLIPPER_SETTINGS"] = str(TMP / "settings.json")
os.environ["CLIPPER_DB"] = str(TMP / "clipper.db")
for k in ("AI_BASE_URL", "AI_API_KEY", "AI_TEXT_MODEL", "AI_VIDEO_MODEL"):
    os.environ.pop(k, None)
sys.path[:0] = [str(ROOT), str(ROOT / "clipper")]
import model_router as R  # noqa: E402

R.OUT, R.CAPS_FILE, R.COST_LOG = TMP, TMP / "caps.json", TMP / "cost.jsonl"
R.time.sleep = lambda s: None


class Fake(http.server.BaseHTTPRequestHandler):
    rules: list = []          # functions (body) -> None | (status, dict)
    seen: list = []

    def log_message(self, *a):
        pass

    def _send(self, status, obj, headers=()):
        raw = json.dumps(obj).encode()
        self.send_response(status)
        for k, v in headers:
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200, {"data": [{"id": "b"}, {"id": "models/a"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append((body, dict(self.headers)))
        for rule in Fake.rules:
            r = rule(body)
            if r:
                return self._send(*r)
        self._send(200, reply('{"ok": true}'))


def reply(text, finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}], "usage": {"prompt_tokens": 5, "completion_tokens": 3}}


def kinds(body):
    return [p["type"] for m in body["messages"] if isinstance(m["content"], list) for p in m["content"]]


def fail(msg, status=400):
    return status, {"error": {"message": msg}}


class RouterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Fake)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.srv.server_port}/v1"
        v = TMP / "v.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=d=6:s=320x180:r=10", "-pix_fmt", "yuv420p", str(v)], check=True)
        cls.video = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(v.read_bytes()).decode()}, "fps": 2.0, "media_resolution": "default"}

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def setUp(self):
        Fake.rules, Fake.seen = [], []
        R.CAPS_FILE.unlink(missing_ok=True)
        self.conf()

    def conf(self, **kw):
        R.save_settings({"base_url": self.url, "api_key": "secret-key-123", "model": "main", **kw})

    def ask(self, content="hi", task="text_json", **kw):
        return R.call_with_fallback(task, lambda m: R.chat_body([{"role": "user", "content": content}], 1000), lambda js, m: R.parse_json_obj(R.content_of(js)), **kw)

    def test_base_url(self):
        self.assertEqual(R.clean_base_url(" https://x.com/v1/chat/completions "), "https://x.com/v1")
        self.assertEqual(R.clean_base_url("http://192.168.1.5:11434/v1/"), "http://192.168.1.5:11434/v1")
        for bad in ("http://x.com/v1", "x.com", "", "ftp://x", "https://u:p@x.com", "file:///c:/x"):
            with self.assertRaises(ValueError):
                R.clean_base_url(bad)

    def test_plain_call_and_models(self):
        val, meta = self.ask()
        self.assertEqual(val, {"ok": True})
        self.assertEqual(meta["model"], "main")
        self.assertEqual(Fake.seen[0][1]["Authorization"], "Bearer secret-key-123")
        self.assertEqual(R.list_models(), ["a", "b"])

    def test_learns_parameters(self):
        Fake.rules = [lambda b: fail("Unknown parameter: 'thinking'.") if "thinking" in b else None,
                      lambda b: fail("Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead.") if "max_tokens" in b else None,
                      lambda b: fail("Unsupported value: 'temperature' does not support 0.2") if "temperature" in b else None,
                      lambda b: fail("max_completion_tokens is too large: 7000. This model supports at most 4096") if b["max_completion_tokens"] > 4096 else None]
        self.ask()
        Fake.seen.clear()
        self.ask()
        self.assertEqual(len(Fake.seen), 1)          # remembered: no second round of errors
        self.assertEqual(Fake.seen[0][0]["max_completion_tokens"], 4096)
        self.assertNotIn("temperature", Fake.seen[0][0])

    def test_backup_model_and_retry(self):
        self.conf(backup_model="second")
        Fake.rules = [lambda b: fail("overloaded", 503) if b["model"] == "main" else None]
        _, meta = self.ask()
        self.assertEqual(meta["model"], "second")
        self.assertEqual(meta["fallback"]["from"], "main")
        self.assertEqual(sum(b["model"] == "main" for b, _ in Fake.seen), 2)

    def test_rejected_key_stops(self):
        self.conf(backup_model="second")
        Fake.rules = [lambda b: fail("bad key secret-key-123", 401)]
        with self.assertRaises(R.RouterAuthError) as e:
            self.ask()
        self.assertNotIn("secret-key-123", str(e.exception))
        self.assertEqual(len(Fake.seen), 1)

    def test_video_native(self):
        Fake.rules = [lambda b: (200, reply("Green.")) if "video_url" in kinds(b) and "colour" in json.dumps(b) else None]
        self.ask([self.video, {"type": "text", "text": "judge"}], "video_review")
        self.assertIn("video_url", kinds(Fake.seen[-1][0]))

    def test_video_as_frames(self):
        Fake.rules = [lambda b: fail("video is not supported") if "video_url" in kinds(b) else None,
                      lambda b: (200, reply("green")) if "colour" in json.dumps(b) else None]
        self.ask([self.video, {"type": "text", "text": "judge"}], "video_review")
        k = kinds(Fake.seen[-1][0])
        self.assertGreaterEqual(k.count("image_url"), 5)
        self.assertNotIn("video_url", k)

    def test_model_that_pretends_to_see(self):
        Fake.rules = [lambda b: (200, reply("none")) if "colour" in json.dumps(b) else None]
        with self.assertRaises(RuntimeError):
            self.ask([self.video], "video_review")

    def test_probe_is_not_remembered_after_a_quota_error(self):
        Fake.rules = [lambda b: fail("rate limit", 429)]
        with self.assertRaises(RuntimeError):
            R.sees("main", "video")
        self.assertIsNone(R.caps("main").get("video"))

    def test_key_does_not_follow_a_new_address(self):
        import app
        c = app.app.test_client()
        h = {"X-Clipper": "1"}
        r = c.post("/api/settings", json={"base_url": "https://other.example/v1", "model": "m"}, headers=h, base_url="http://127.0.0.1:8765")
        self.assertEqual(r.status_code, 400)
        self.assertEqual(R.load_settings()["base_url"], self.url)
        g = c.get("/api/settings", base_url="http://127.0.0.1:8765")
        self.assertNotIn("secret-key-123", g.get_data(as_text=True))
        self.assertTrue(g.get_json()["data"]["has_key"])
        self.assertEqual(c.get("/api/settings", base_url="http://evil.example").status_code, 403)
        self.assertEqual(c.post("/api/settings", json={}, base_url="http://127.0.0.1:8765").status_code, 403)

    def test_redirect_does_not_leak_key(self):
        Fake.rules = [lambda b: (302, {}, [("Location", self.url + "/elsewhere")])]
        with self.assertRaises(RuntimeError):
            self.ask()
        self.assertEqual({r[0]["model"] for r in Fake.seen}, {"main"})


class CaptionTiming(unittest.TestCase):
    def test_words_without_aligner_can_be_saved(self):
        import json
        import numpy as np
        import caption_asr
        audio = np.random.default_rng(1).normal(0, 0.1, 32000).astype("float32")
        words = caption_asr._dtw_only(audio, [{"t": "halo", "s": np.float64(0.5), "e": np.float64(0.9)}], 0.0)
        self.assertEqual(words[0]["ts_src"], "whisper_dtw")
        json.dumps({"flag": words[0]["ragu_timing"]})


if __name__ == "__main__":
    unittest.main()
