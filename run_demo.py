"""Open the local DQN and fixed-spread market-making demo."""
import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from threading import Lock, Thread
from urllib.parse import parse_qs, urlsplit
import webbrowser

from demo.replay import build_episode, load_model


ASSETS = Path(__file__).resolve().parent / "demo"
STATIC_FILES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
    "/charts.js": ("charts.js", "text/javascript"),
}
DEFAULT_SEED = 4_000_000
MAX_SEED = 2**32 - 1
SEED_ERROR = f"Market seed must be an integer between 0 and {MAX_SEED}."


def parse_seed(text):
    if not text.isascii() or not text.isdecimal() or len(text) > 10:
        raise ValueError(SEED_ERROR)
    seed = int(text)
    if seed > MAX_SEED:
        raise ValueError(SEED_ERROR)
    return seed


def make_handler(episode_for_seed, default_seed):
    # Browsers may pre-open connections. Serve the assets concurrently and run one episode at a time.
    replay_lock = Lock()

    class DemoHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.respond()

        def do_HEAD(self):
            self.respond(head_only=True)

        def respond(self, head_only=False):
            target = urlsplit(self.path)
            if target.path == "/api/episode":
                try:
                    query = parse_qs(target.query, keep_blank_values=True, strict_parsing=True, max_num_fields=1)
                    if query and set(query) != {"seed"}:
                        raise ValueError(SEED_ERROR)
                    seed = parse_seed(query["seed"][0]) if query else default_seed
                except ValueError:
                    status, data = 400, {"error": SEED_ERROR}
                else:
                    try:
                        with replay_lock:
                            data = episode_for_seed(seed)
                        status = 200
                    except (ValueError, RuntimeError) as exc:
                        self.log_error("Episode generation failed: %s", exc)
                        status, data = 500, {"error": "The paired market replay could not be generated."}
                body = json.dumps(data, allow_nan=False, separators=(",", ":")).encode()
                content_type = "application/json"
            elif target.path in STATIC_FILES:
                filename, content_type = STATIC_FILES[target.path]
                body = (ASSETS / filename).read_bytes()
                status = 200
            else:
                self.send_error(404, "Resource not found")
                return

            self.send_response(status)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if not head_only:
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # The browser navigated away during a response.

    return DemoHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", default=str(DEFAULT_SEED), help=f"initial market seed (default {DEFAULT_SEED})")
    parser.add_argument("--port", type=int, default=0, help="local port (default: choose a free port)")
    parser.add_argument("--no-browser", action="store_true", help="print the address without opening a browser")
    args = parser.parse_args()
    try:
        seed = parse_seed(args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")

    model, params = load_model()
    handler = make_handler(partial(build_episode, model, params), seed)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    except OSError as exc:
        parser.exit(1, f"Cannot start demo on local port {args.port}: {exc}\n")
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Market-making demo: {url}", flush=True)
        print("Press Ctrl+C to stop.", flush=True)
        if not args.no_browser:
            Thread(target=webbrowser.open, args=(url, 2), daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
