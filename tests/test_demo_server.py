"""Exercise the local demo's HTTP interface without opening a network port."""
from io import BytesIO
import json
import sys
from unittest.mock import MagicMock, Mock

import pytest

import run_demo
from run_demo import MAX_SEED, make_handler


def request(handler, path, method="GET"):
    # BaseHTTPRequestHandler reads from a socket file and writes through sendall.
    socket = Mock()
    socket.makefile.return_value = BytesIO(f"{method} {path} HTTP/1.0\r\n\r\n".encode())
    output = BytesIO()
    socket.sendall.side_effect = output.write
    handler(socket, ("127.0.0.1", 1234), Mock())
    headers, body = output.getvalue().split(b"\r\n\r\n", 1)
    return headers.decode(), body


def test_market_seed_default_override_and_head():
    build = Mock(side_effect=lambda seed: {"seed": seed})
    handler = make_handler(build, 81)
    for path, expected in (("/api/episode", 81), ("/api/episode?seed=0", 0),
                           (f"/api/episode?seed={MAX_SEED}", MAX_SEED)):
        headers, body = request(handler, path)
        assert "200 OK" in headers and "application/json" in headers
        assert json.loads(body) == {"seed": expected}
    headers, body = request(handler, "/api/episode", method="HEAD")
    assert body == b"" and 'Content-Length: 11' in headers
    assert [args.args[0] for args in build.call_args_list] == [81, 0, MAX_SEED, 81]


@pytest.mark.parametrize("query", ["seed=-1", "seed=", "seed=1.5", f"seed={MAX_SEED + 1}",
                                   "seed=2&seed=3", "other=2", "seed"])
def test_invalid_seed_does_not_run_an_episode(query):
    build = Mock()
    headers, body = request(make_handler(build, 1), "/api/episode?" + query)
    assert "400 Bad Request" in headers and "error" in json.loads(body)
    build.assert_not_called()


def test_static_routes_hide_other_project_files():
    build = Mock()
    handler = make_handler(build, 1)
    for path, mime in (("/", "text/html"), ("/charts.js", "text/javascript"), ("/style.css", "text/css"),
                       ("/app.js", "text/javascript")):
        headers, body = request(handler, path)
        assert "200 OK" in headers and mime in headers and body
    for path in ("/README.md", "/../market_making/dqn.py", "/experiments/dqn/runs.zip"):
        headers, _ = request(handler, path)
        assert "404 Resource not found" in headers
    build.assert_not_called()


@pytest.mark.parametrize("extra_args,opens_browser", [([], True), (["--no-browser"], False)])
def test_cli_binds_localhost_chooses_free_port_and_prints_address(monkeypatch, capsys, extra_args, opens_browser):
    server = MagicMock()
    server.server_port = 40110
    factory = Mock(return_value=server)
    thread = Mock()
    monkeypatch.setattr(sys, "argv", ["run_demo.py", *extra_args])
    monkeypatch.setattr(run_demo, "load_model", Mock(return_value=(object(), object())))
    monkeypatch.setattr(run_demo, "ThreadingHTTPServer", factory)
    monkeypatch.setattr(run_demo, "Thread", thread)
    run_demo.main()
    assert factory.call_args.args[0] == ("127.0.0.1", 0)
    url = "http://127.0.0.1:40110/"
    assert url in capsys.readouterr().out
    if opens_browser:
        thread.assert_called_once_with(target=run_demo.webbrowser.open, args=(url, 2), daemon=True)
        thread.return_value.start.assert_called_once()
    else:
        thread.assert_not_called()
    server.serve_forever.assert_called_once()
