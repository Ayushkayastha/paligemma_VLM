"""
Chat UI server for the from-scratch PaliGemma implementation.

It does NOT change any of the model code: it imports `load_hf_model`,
`PaliGemmaProcessor` and `test_inference` from the project root and wraps them
in a tiny HTTP server, measuring how long each inference takes.

Run from the project root:
    .venv/bin/python UI/server.py
then open http://localhost:8000
"""
import argparse
import base64
import contextlib
import io
import json
import mimetypes
import os
import sys
import tempfile
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UI_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(UI_DIR)
STATIC_DIR = os.path.join(UI_DIR, "static")

import torch  # noqa: E402
from PIL import Image  # noqa: E402

from paligemma.device import DTYPES, pick_device, synchronize  # noqa: E402
from paligemma.generation import test_inference  # noqa: E402
from paligemma.loading import load_model_and_processor  # noqa: E402

MAX_BODY_BYTES = 25 * 1024 * 1024  # 25 MB upload limit

# Shared state, filled in by the background loader thread
STATE = {
    "status": "loading",  # loading | ready | error
    "error": None,
    "device": None,
    "dtype": None,
    "model_path": None,
    "load_seconds": None,
}
MODEL = {}
# The model and KV-cache code are not thread-safe: run one inference at a time.
INFERENCE_LOCK = threading.Lock()


def load_model(model_path: str, only_cpu: bool, dtype: str):
    try:
        start = time.perf_counter()
        device = pick_device(only_cpu)
        STATE["device"] = device
        STATE["dtype"] = dtype
        print(f"Loading model from {model_path} on {device} ({dtype})…", flush=True)
        model, processor = load_model_and_processor(model_path, device, dtype)
        MODEL.update(model=model, processor=processor, device=device)
        STATE["load_seconds"] = round(time.perf_counter() - start, 2)
        STATE["status"] = "ready"
        print(f"Model ready in {STATE['load_seconds']} s", flush=True)
    except Exception as e:  # surfaced in the UI
        traceback.print_exc()
        STATE["status"] = "error"
        STATE["error"] = f"{type(e).__name__}: {e}"


def run_inference(image_bytes: bytes, prompt: str, opts: dict) -> dict:
    model, processor, device = MODEL["model"], MODEL["processor"], MODEL["device"]

    # The processor expects 3-channel RGB, so normalise PNG/WebP/GIF etc. first
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        image.save(tmp, format="PNG")
        image_path = tmp.name

    try:
        captured = io.StringIO()
        with INFERENCE_LOCK, torch.no_grad(), contextlib.redirect_stdout(captured):
            synchronize(device)
            start = time.perf_counter()
            test_inference(
                model,
                processor,
                device,
                prompt,
                image_path,
                opts["max_tokens"],
                opts["temperature"],
                opts["top_p"],
                opts["do_sample"],
            )
            synchronize(device)
            elapsed = time.perf_counter() - start
    finally:
        os.remove(image_path)

    # test_inference prints `prompt + decoded`; strip the prompt back off
    printed = captured.getvalue()
    if printed.endswith("\n"):
        printed = printed[:-1]
    reply = printed[len(prompt):] if printed.startswith(prompt) else printed
    reply = reply.strip()

    num_tokens = len(processor.tokenizer.encode(reply, add_special_tokens=False)) if reply else 0
    return {
        "reply": reply,
        "seconds": round(elapsed, 3),
        "tokens": num_tokens,
        "tokens_per_second": round(num_tokens / elapsed, 2) if elapsed > 0 else None,
        "device": device,
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "PaliGemmaUI/1.0"

    def log_message(self, fmt, *args):
        if self.path.startswith("/api/status"):
            return  # the UI polls this; keep the console readable
        sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def _send_json(self, code: int, payload: dict):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: str):
        real = os.path.realpath(path)
        if not real.startswith(os.path.realpath(STATIC_DIR) + os.sep) or not os.path.isfile(real):
            self._send_json(404, {"error": "Not found"})
            return
        ctype = mimetypes.guess_type(real)[0] or "application/octet-stream"
        with open(real, "rb") as f:
            body = f.read()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send_file(os.path.join(STATIC_DIR, "index.html"))
        elif path == "/api/status":
            self._send_json(200, STATE)
        elif path.startswith("/static/"):
            self._send_file(os.path.join(STATIC_DIR, path[len("/static/"):]))
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self):
        if self.path.split("?", 1)[0] != "/api/chat":
            self._send_json(404, {"error": "Not found"})
            return
        if STATE["status"] != "ready":
            msg = "The model is still loading." if STATE["status"] == "loading" else STATE["error"]
            self._send_json(503, {"error": msg})
            return

        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "Request is empty or larger than 25 MB."})
            return
        try:
            data = json.loads(self.rfile.read(length))
            image_data = data.get("image") or ""
            if "," in image_data:  # strip "data:image/png;base64,"
                image_data = image_data.split(",", 1)[1]
            image_bytes = base64.b64decode(image_data)
            if not image_bytes:
                raise ValueError("Attach an image first.")
            prompt = (data.get("prompt") or "").strip() or "caption en"
            opts = {
                "max_tokens": max(1, min(int(data.get("max_tokens", 100)), 512)),
                "temperature": max(0.01, float(data.get("temperature", 0.8))),
                "top_p": min(max(float(data.get("top_p", 0.9)), 0.01), 1.0),
                "do_sample": bool(data.get("do_sample", False)),
            }
        except Exception as e:
            self._send_json(400, {"error": f"Bad request: {e}"})
            return

        try:
            result = run_inference(image_bytes, prompt, opts)
            result["prompt"] = prompt
            self._send_json(200, result)
        except Exception as e:
            traceback.print_exc()
            self._send_json(500, {"error": f"{type(e).__name__}: {e}"})


def main():
    parser = argparse.ArgumentParser(description="Chat UI for PaliGemma")
    parser.add_argument("--model_path", default=os.path.join(PROJECT_ROOT, "checkpoints", "paligemma-3b-pt-224"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--only_cpu", action="store_true")
    parser.add_argument(
        "--dtype",
        choices=list(DTYPES),
        default="bfloat16",
        help="Weight precision. bfloat16 halves memory (~6 GB instead of ~12 GB); "
        "use float32 for exact results if you have the RAM.",
    )
    args = parser.parse_args()

    STATE["model_path"] = os.path.basename(os.path.normpath(args.model_path))
    threading.Thread(target=load_model, args=(args.model_path, args.only_cpu, args.dtype), daemon=True).start()

    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"UI running at http://{args.host}:{args.port}  (model loads in the background)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
