"""End-to-end test of vq.py against a local mock of the OpenRouter API.

The mock returns post-bias logprobs and draws the A-B logit gap from a few
discrete values, mimicking distinct reduction paths. Run: python -m unittest
"""
import contextlib
import io
import json
import math
import os
import random
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

ID = {"1": 16, "0": 15}
PATHS = [(0.75, 0.4), (1.0, 0.4), (1.25, 0.2)]  # as seen on gpt-4o-mini  # (gap, occupancy)
rng = random.Random(1)


def f32_text(x):
    """Shortest decimal that round-trips the float32 nearest x."""
    import struct
    pack = lambda v: struct.unpack("<f", struct.pack("<f", v))[0]
    f = pack(x)
    for n in range(1, 10):
        if pack(float(f"{f:.{n}g}")) == f:
            return float(f"{f:.{n}g}")
    return f


def logsoftmax(logits):
    m = max(logits.values())
    z = math.log(sum(math.exp(v - m) for v in logits.values())) + m
    return {k: v - z for k, v in logits.items()}


class Mock(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        sp = ["temperature", "logprobs", "top_logprobs", "logit_bias", "max_tokens"]
        if self.path.startswith("/models?"):
            self.send({"data": [
                {"id": "mock/cheap", "pricing": {"prompt": "0.00000002", "completion": "0.00000004"},
                 "supported_parameters": sp},
                {"id": "mock/nolp", "pricing": {"prompt": "0", "completion": "0"},
                 "supported_parameters": ["temperature"]}]})
        elif self.path.endswith("/endpoints"):
            self.send({"data": {"endpoints": [
                {"provider_name": "MockInfra", "tag": "mockinfra", "quantization": "bf16",
                 "pricing": {"prompt": "0.00000002", "completion": "0.00000004"},
                 "supported_parameters": sp}]}})
        else:
            self.send({"error": {"message": "nope"}}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["temperature"] == 0 and body["max_tokens"] == 1
        gap = rng.choices([g for g, _ in PATHS], [w for _, w in PATHS])[0]
        logits = {"1": 5.0 + gap, "0": 5.0, " 1": 1.0, "Sure": 0.5}
        biased = dict(logits)
        for k, v in (body.get("logit_bias") or {}).items():
            for tok, tid in ID.items():
                if int(k) == tid:
                    biased[tok] += float(v)
        out = max(biased, key=biased.get)  # greedy choice uses biased logits
        lp = logsoftmax(logits)  # reported logprobs are pre-bias, as observed on OpenAI
        top = sorted(lp.items(), key=lambda kv: -kv[1])
        top = [(t, f32_text(v)) for t, v in top if v > -50]  # genuine float32 values
        self.send({"id": "gen-1", "model": body["model"], "provider": "MockInfra",
                   "choices": [{"message": {"content": out}, "logprobs": {"content": [
                       {"token": out, "logprob": top[0][1],
                        "top_logprobs": [{"token": t, "logprob": v} for t, v in top]}]}}]})


class T(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        os.environ["OPENROUTER_BASE_URL"] = f"http://127.0.0.1:{cls.srv.server_port}"
        os.environ["OPENROUTER_API_KEY"] = "test"
        import importlib
        import vq
        cls.vq = importlib.reload(vq)
        cls.tmp = tempfile.mkdtemp()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def run_cli(self, *args):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.vq.main(list(args))
        return buf.getvalue()

    def test_models(self):
        out = self.run_cli("models")
        self.assertIn("mock/cheap", out)
        self.assertNotIn("mock/nolp", out)
        self.assertIn("mockinfra", self.run_cli("models", "--endpoints", "mock/cheap"))

    def test_probe(self):
        out = self.run_cli("probe", "--model", "mock/cheap", "--id-a", "16", "--id-b", "15")
        self.assertIn("ID 16 -> '1': CONFIRMED", out)
        self.assertIn("ID 15 -> '0': CONFIRMED", out)
        self.assertIn("looks float32-rounded: True", out)
        self.assertIn("PRE-bias", out)
        self.assertIn("6/6 match", out)

    def test_collect_analyse(self):
        db = os.path.join(self.tmp, "t.sqlite")
        exp = os.path.join(self.tmp, "bits.bin")
        self.run_cli("collect", "--model", "mock/cheap", "--n", "300", "--concurrency", "6",
                     "--db", db, "--run", "r1")
        out = self.run_cli("analyse", "--db", db, "--export", exp)
        self.assertIn("usable 300", out)
        self.assertIn("3 distinct", out)
        self.assertIn("output disagrees with sign of diff + bias: 0/300", out)
        with open(exp, "rb") as f:
            bits = f.read()
        self.assertEqual(len(bits), 300)
        self.assertEqual(sum(bits), 300)  # unbiased: gap always > 0

    def test_biased_boundary(self):
        db = os.path.join(self.tmp, "b.sqlite")
        self.run_cli("collect", "--model", "mock/cheap", "--n", "200", "--concurrency", "4",
                     "--db", db, "--id-a", "16", "--bias-a", "-0.875")
        out = self.run_cli("analyse", "--db", db)
        self.assertIn("disagrees with sign of diff + bias: 0/200", out)
        self.assertNotIn("binary samples 200  P(1)=1.0000", out)


if __name__ == "__main__":
    unittest.main()
