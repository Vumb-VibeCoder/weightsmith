"""End-to-end verification and HTTP benchmark for Weightsmith Runtime Plug-in Host & App Shell.

Run from repo root:
    python3 examples/app_shell_benchmark.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from examples.emotion_benchmark import DEV_DATA, TRAIN_DATA, make_teacher_probs
from weightsmith.app import make_app_server
from weightsmith.emotion import EmotionNet
from weightsmith.runtime import PluginHost, list_registered_formats
from weightsmith.spec_compile import build_and_release_spec


def _http_get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return r.status, r.read().decode("utf-8")


def _http_post(url: str, payload: dict):
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=raw, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def main():
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)

        # 1. Build 2 different model families on the fly:
        #    (a) extremum_triage via spec_compile (.tokenized.safetensors + .onnx)
        #    (b) bilingual EmotionNet v2 + KD (.safetensors)
        spec = json.loads(Path("examples/extremum_triage.spec.json").read_text(encoding="utf-8"))
        rel_dir = td_p / "rel_extremum"
        build_and_release_spec(spec, str(rel_dir), require_full_mutation=True)

        emo_path = td_p / "emotion_vi_en.safetensors"
        emo = EmotionNet.train(TRAIN_DATA, teacher_probs=make_teacher_probs(TRAIN_DATA), alpha_kd=0.5, steps=240)
        emo.calibrate_refusal(DEV_DATA, target_acc=0.98, min_coverage=0.95, min_known=0.25)
        emo.save(str(emo_path))

        # 2. Mount 3 plugins simultaneously into PluginHost
        host = PluginHost()
        host.mount("extremum", str(rel_dir / "extremum_triage.tokenized.safetensors"))
        host.mount("extremum_onnx", str(rel_dir / "extremum_triage.onnx"))
        host.mount("emotion", str(emo_path))

        print(f"Registered formats: {list_registered_formats()}")
        print(f"Mounted plugins   : {sorted(host.models.keys())}")

        # 3. Test Small-Model -> Fallback Cascade directly
        escalated = 0
        def fake_llm_fallback(text):
            nonlocal escalated
            escalated += 1
            return f"LLM_ESCALATED({text[:18]}...)"

        r_local = host.predict("emotion", "Phim quay đẹp nhưng cốt truyện quá chán", fallback=fake_llm_fallback)
        r_esc = host.predict("emotion", "My phone rang at 3 AM from the emergency room", fallback=fake_llm_fallback)
        assert r_local["handled_by"] == "local_plugin" and r_local["output"] == "sadness"
        assert r_esc["handled_by"] == "fallback_cascade" and escalated == 1
        print(f"Cascade check     : local={r_local['output']} ({r_local['handled_by']}) | implicit={r_esc['output']} ({r_esc['handled_by']})")

        # 4. Start live HTTP App Shell on ephemeral port 0
        srv = make_app_server(host, bind="127.0.0.1", port=0)
        port = srv.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()

        try:
            st, html = _http_get(f"{base}/")
            assert st == 200 and "Weightsmith Runtime App Shell" in html

            st, health_raw = _http_get(f"{base}/health")
            health = json.loads(health_raw)
            assert st == 200 and health["status"] == "ok" and len(health["mounted_models"]) == 3

            st, models_raw = _http_get(f"{base}/models")
            assert st == 200 and set(json.loads(models_raw).keys()) == {"extremum", "extremum_onnx", "emotion"}

            # Functional /predict across all 3 plugins
            st, r1 = _http_post(f"{base}/predict", {"model": "extremum", "input": "P1 P5 P3 P5 P0"})
            assert st == 200 and r1["output"] == ["MID", "MAX", "MID", "MAX", "MIN"] and not r1["refused"]

            st, r2 = _http_post(f"{base}/predict", {"model": "extremum_onnx", "input": [1, 5, 3, 5, 0]})
            assert st == 200 and r2["output"] == [0, 1, 0, 1, 2]

            st, r3 = _http_post(f"{base}/predict", {"model": "emotion", "input": "Great design, but the terrible crashes make me furious"})
            assert st == 200 and r3["output"] == "anger" and not r3["refused"]

            st, r4 = _http_post(f"{base}/predict", {"model": "emotion", "input": "asdf qwer zxcv"})
            assert st == 200 and r4["output"] is None and r4["refused"] is True

            # Batch endpoint
            st, rb = _http_post(f"{base}/batch", {"model": "extremum", "inputs": ["P4 P4 P4", "P0 P5"]})
            assert st == 200 and rb["count"] == 2 and rb["results"][0]["output"] == ["FLAT", "FLAT", "FLAT"]

            # Error handling (400 on invalid input)
            st, re_bad = _http_post(f"{base}/predict", {"model": "extremum", "input": "P9"})
            assert st == 400 and "ValueError" in re_bad["error"]

            # HTTP Latency & Throughput Benchmark (200 live requests)
            lats = []
            t0 = time.perf_counter()
            for i in range(200):
                ts = time.perf_counter()
                if i % 2 == 0:
                    _http_post(f"{base}/predict", {"model": "extremum", "input": "P1 P5 P3 P5 P0"})
                else:
                    _http_post(f"{base}/predict", {"model": "emotion", "input": "Hôm nay tôi rất vui vẻ và hạnh phúc"})
                lats.append((time.perf_counter() - ts) * 1000.0)
            dt = time.perf_counter() - t0
            arr = np.array(lats)
            print(
                f"HTTP Benchmark    : 200 live /predict requests | {200/dt:,.1f} req/s "
                f"| p50={np.percentile(arr, 50):.2f} ms, p95={np.percentile(arr, 95):.2f} ms"
            )
        finally:
            srv.shutdown()
            srv.server_close()

        # 5. CLI inspect + REPL smoke check
        insp = subprocess.run(
            [sys.executable, "-m", "weightsmith.app", "inspect", str(emo_path)],
            capture_output=True, text=True, check=True,
        )
        assert "weightsmith-emotion-v2" in insp.stdout
        repl = subprocess.run(
            [sys.executable, "-m", "weightsmith.app", "repl", "--model", f"extremum={rel_dir / 'extremum_triage.tokenized.safetensors'}"],
            input="P1 P5 P3 P5 P0\n:quit\n",
            capture_output=True, text=True, check=True,
        )
        assert '["MID", "MAX", "MID", "MAX", "MIN"]' in repl.stdout
        print("CLI inspect/REPL  : PASS")


if __name__ == "__main__":
    main()
