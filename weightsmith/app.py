"""Zero-dependency Weightsmith App Shell (HTTP JSON API + Built-in Web Playground + CLI REPL).

Usage:
  # Serve one or more models over HTTP with built-in interactive web UI:
  python3 -m weightsmith.app serve \
      --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors \
      --model emotion=models/emotion_vi_en.safetensors \
      --port 8080

  # Interactive terminal REPL:
  python3 -m weightsmith.app repl --model extremum=release_extremum_triage/extremum_triage.tokenized.safetensors

  # Inspect a model file's plugin metadata:
  python3 -m weightsmith.app inspect release_extremum_triage/extremum_triage.tokenized.safetensors
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from .runtime import PluginHost, list_registered_formats, load_plugin

_HTML_SHELL = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Weightsmith App Shell</title>
<style>
  :root { --bg:#0b1020; --card:#131a2e; --border:#253050; --text:#e8eefc; --muted:#8b9bc0; --accent:#58a6ff; --ok:#3fb950; --warn:#d29922; }
  * { box-sizing:border-box; font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; }
  body { margin:0; background:var(--bg); color:var(--text); padding:24px; }
  .wrap { max-width:860px; margin:0 auto; }
  h1 { margin:0 0 6px; font-size:24px; }
  .sub { color:var(--muted); margin-bottom:20px; font-size:14px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:16px; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:6px; text-transform:uppercase; letter-spacing:.05em; }
  select, textarea, button { width:100%; border-radius:8px; border:1px solid var(--border); background:#0d1324; color:var(--text); padding:10px 12px; font-size:14px; }
  textarea { min-height:84px; resize:vertical; font-family: ui-monospace, SFMono-Regular, monospace; }
  button { background:var(--accent); color:#07111f; font-weight:700; border:none; cursor:pointer; margin-top:12px; }
  button:hover { opacity:.92; }
  pre { margin:0; background:#090d1a; border:1px solid var(--border); border-radius:8px; padding:14px; overflow:auto; font-size:13px; color:#b9d4ff; }
  .pill { display:inline-block; padding:3px 9px; border-radius:999px; font-size:12px; font-weight:600; margin-right:8px; }
  .ok { background:rgba(63,185,80,.15); color:var(--ok); }
  .warn { background:rgba(210,153,34,.18); color:var(--warn); }
</style>
</head>
<body>
<div class="wrap">
  <h1>Weightsmith Runtime App Shell</h1>
  <div class="sub">Zero-dependency local inference host for verified .safetensors &amp; .onnx model plugins</div>
  <div class="card">
    <label for="model">Mounted Plugin</label>
    <select id="model"></select>
    <div id="meta" class="sub" style="margin-top:8px;margin-bottom:14px;"></div>
    <label for="inp">Input (text, space-separated tokens, or JSON)</label>
    <textarea id="inp" placeholder="e.g. P1 P5 P3 P5 P0  or  Phim quay đẹp nhưng cốt truyện quá chán"></textarea>
    <button id="run">Run Inference</button>
  </div>
  <div class="card">
    <div id="badges" style="margin-bottom:10px;"></div>
    <pre id="out">{}</pre>
  </div>
</div>
<script>
let catalog = {};
async function init() {
  const r = await fetch('/models');
  catalog = await r.json();
  const sel = document.getElementById('model');
  for (const name of Object.keys(catalog)) {
    const opt = document.createElement('option');
    opt.value = name; opt.textContent = `${name} (${catalog[name].format})`;
    sel.appendChild(opt);
  }
  const updateMeta = () => {
    const m = catalog[sel.value];
    document.getElementById('meta').textContent = m ? JSON.stringify(m) : '';
  };
  sel.onchange = updateMeta;
  updateMeta();
}
document.getElementById('run').onclick = async () => {
  const model = document.getElementById('model').value;
  let raw = document.getElementById('inp').value.trim();
  let input = raw;
  if ((raw.startsWith('{') && raw.endsWith('}')) || (raw.startsWith('[') && raw.endsWith(']'))) {
    try { input = JSON.parse(raw); } catch (_) {}
  }
  const r = await fetch('/predict', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({model, input})
  });
  const data = await r.json();
  const badges = document.getElementById('badges');
  badges.innerHTML = data.error
    ? `<span class="pill warn">ERROR</span>`
    : `<span class="pill ${data.refused ? 'warn' : 'ok'}">${data.refused ? 'REFUSED (ESCALATE)' : 'ANSWERED'}</span>`
      + `<span class="pill ok">${data.latency_ms} ms</span>`;
  document.getElementById('out').textContent = JSON.stringify(data, null, 2);
};
init();
</script>
</body>
</html>
"""


def make_app_server(host_mgr: PluginHost, bind: str = "127.0.0.1", port: int = 8080) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP JSON API + Web Playground server backed by `host_mgr`."""
    started_at = time.time()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # quiet by default in tests
            return

        def _send_json(self, code: int, obj: Any) -> None:
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_html(self, html: str) -> None:
            raw = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                self._send_html(_HTML_SHELL)
            elif self.path == "/health":
                self._send_json(200, {
                    "status": "ok",
                    "uptime_s": round(time.time() - started_at, 2),
                    "mounted_models": sorted(host_mgr.models.keys()),
                    "registered_formats": list_registered_formats(),
                })
            elif self.path == "/models":
                self._send_json(200, host_mgr.catalog())
            else:
                self._send_json(404, {"error": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8") if length else "{}"
            try:
                data = json.loads(body)
            except json.JSONDecodeError as e:
                self._send_json(400, {"error": f"Invalid JSON: {e}"})
                return

            if self.path == "/predict":
                try:
                    name = data.get("model") or next(iter(host_mgr.models))
                    res = host_mgr.predict(name, data["input"])
                    self._send_json(200, res)
                except Exception as e:
                    self._send_json(400, {"error": f"{type(e).__name__}: {e}"})
            elif self.path == "/batch":
                try:
                    name = data.get("model") or next(iter(host_mgr.models))
                    inputs = data["inputs"]
                    results = [host_mgr.predict(name, x) for x in inputs]
                    self._send_json(200, {"model": name, "count": len(results), "results": results})
                except Exception as e:
                    self._send_json(400, {"error": f"{type(e).__name__}: {e}"})
            else:
                self._send_json(404, {"error": f"Unknown route: {self.path}"})

    return ThreadingHTTPServer((bind, int(port)), Handler)


def _mount_from_args(model_specs: list[str]) -> PluginHost:
    host = PluginHost()
    for spec in model_specs:
        if "=" in spec:
            name, path = spec.split("=", 1)
        else:
            path = spec
            name = spec.rsplit("/", 1)[-1].split(".")[0]
        host.mount(name, path)
    return host


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="weightsmith.app", description="Weightsmith Runtime Plug-in App Shell")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_serve = sub.add_parser("serve", help="Start HTTP JSON API + Web Playground server")
    p_serve.add_argument("--model", action="append", required=True, help="name=path/to/model.safetensors")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8080)

    p_repl = sub.add_parser("repl", help="Interactive CLI shell")
    p_repl.add_argument("--model", action="append", required=True, help="name=path/to/model.safetensors")

    p_insp = sub.add_parser("inspect", help="Inspect model plugin metadata")
    p_insp.add_argument("path")

    args = parser.parse_args(argv)

    if args.cmd == "inspect":
        plugin = load_plugin(args.path)
        print(json.dumps(plugin.info(), indent=2, ensure_ascii=False))
        return 0

    host = _mount_from_args(args.model)

    if args.cmd == "serve":
        srv = make_app_server(host, bind=args.host, port=args.port)
        print(f"Weightsmith App Shell listening on http://{args.host}:{args.port} | models={sorted(host.models)}")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.server_close()
        return 0

    if args.cmd == "repl":
        current = next(iter(host.models))
        print(f"Weightsmith REPL | mounted={sorted(host.models)} | active={current} (type ':use <name>' or ':quit')")
        for line in sys.stdin:
            s = line.strip()
            if not s or s == ":quit":
                if s == ":quit":
                    break
                continue
            if s.startswith(":use "):
                cand = s[5:].strip()
                if cand in host.models:
                    current = cand
                    print(f"active={current}")
                else:
                    print(f"unknown model {cand!r}; mounted={sorted(host.models)}")
                continue
            try:
                print(json.dumps(host.predict(current, s), ensure_ascii=False))
            except Exception as e:
                print(json.dumps({"error": f"{type(e).__name__}: {e}"}))
        return 0

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
