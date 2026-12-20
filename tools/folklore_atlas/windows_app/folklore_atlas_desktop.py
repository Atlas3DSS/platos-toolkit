#!/usr/bin/env python3
"""Serve the Folklore Atlas and its local Windows desktop proxy.

Build the executable with build_windows_exe.bat. The loopback server
opens the workbench, forwards optional requests to the selected provider
and records the quote checks in FolkloreAtlas_ThesisAuditLedger.jsonl.
"""

from __future__ import annotations

import json
import pathlib
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict


def resource_dir() -> pathlib.Path:
    """Locate assets beside the script or inside a frozen bundle."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return pathlib.Path(sys._MEIPASS)
    return pathlib.Path(__file__).resolve().parent


def call_provider(
    provider: str,
    api_key: str,
    model: str,
    system: str,
    prompt: str,
    context: str,
) -> str:
    """Submit the prompt and corpus to the selected provider."""
    full_user = f"LOADED CORPUS:\n{context}\n\nRESEARCH QUESTION:\n{prompt}"
    if provider == "google":
        url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": full_user}]}],
        }
        headers = {"Content-Type": "application/json"}
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 2048,
            "system": system,
            "messages": [{"role": "user", "content": full_user}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
    elif provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": full_user},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
    else:
        raise ValueError(f"Unsupported provider: {provider}")

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    if provider == "google":
        return "".join(
            p.get("text", "")
            for p in data["candidates"][0]["content"]["parts"]
        )
    if provider == "anthropic":
        return "".join(
            b.get("text", "")
            for b in data["content"]
            if b.get("type") == "text"
        )
    return data["choices"][0]["message"]["content"]


def monkey_ball_verify_server(reply: str, context: str) -> Dict[str, Any]:
    """Check normalized quotations and look for counterexample language."""

    def norm(s: str) -> str:
        """Normalize case, punctuation and spacing for quote matching."""
        return re.sub(
            r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())
        ).strip()

    norm_ctx = norm(context)
    quotes = re.findall(r'"([^"]{14,220})"', reply)
    verified, flagged = [], []
    for q in quotes:
        if norm(q) in norm_ctx:
            verified.append(q)
        else:
            flagged.append(q)
    has_counter = bool(
        re.search(
            r"counter-?example|exception|however|absent|limitation|caution|"
            r"overclaim|only in europe",
            reply,
            re.I,
        )
    )
    return {
        "quotes_checked": len(quotes),
        "quotes_verified": len(verified),
        "quotes_unverified_flagged": len(flagged),
        "flagged_quotes": flagged,
        "counter_example_discipline_ok": has_counter,
        "monkey_ball_passed": len(flagged) == 0 and has_counter,
    }


def make_handler(html_path: pathlib.Path, audit_log: pathlib.Path):
    """Bind the workbench and audit log paths to a request handler."""

    class Handler(BaseHTTPRequestHandler):
        """Serve the local workbench and its verification endpoints."""

        def log_message(self, fmt: str, *args: Any) -> None:
            """Suppress default request logging in the desktop app."""
            pass

        def _send_json(self, code: int, obj: Dict[str, Any]) -> None:
            """Send a UTF-8 JSON response with the given status."""
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            """Serve the workbench or its health status."""
            if self.path == "/api/health":
                self._send_json(
                    200, {"status": "ok", "monkey_ball_collar": True}
                )
                return
            if self.path in ("/", "/index.html"):
                raw = html_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            self.send_error(404)

        def do_POST(self) -> None:
            """Request a reply and audit it against the supplied text."""
            if self.path != "/api/monkeyball_agent":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                reply = call_provider(
                    provider=body["provider"],
                    api_key=body["api_key"],
                    model=body["model"],
                    system=body["system"],
                    prompt=body["prompt"],
                    context=body["context"],
                )
                audit = monkey_ball_verify_server(reply, body["context"])
                rec = {
                    "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "provider": body["provider"],
                    "model": body["model"],
                    "prompt_preview": body["prompt"][:140],
                    "audit": audit,
                }
                with audit_log.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec) + "\n")
                self._send_json(200, {"reply": reply, "server_audit": audit})
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")[:400]
                self._send_json(
                    502, {"error": f"Provider HTTP {e.code}: {detail}"}
                )
            except Exception as e:
                self._send_json(500, {"error": str(e)})

    return Handler


def main() -> None:
    """Start the loopback server and open the workbench in a browser."""
    base = resource_dir()
    html_path = base / "Folklore_Atlas_Workbench.html"
    if not html_path.exists():
        html_path = base.parent / "Folklore_Atlas_Workbench.html"
    audit_log = pathlib.Path.home() / "FolkloreAtlas_ThesisAuditLedger.jsonl"
    server = ThreadingHTTPServer(
        ("127.0.0.1", 0), make_handler(html_path, audit_log)
    )
    port = server.server_address[1]
    url = f"http://127.0.0.1:{port}/"
    print(
        f"Folklore Atlas Workbench running at {url} (Close this window to "
        "exit)",
        flush=True,
    )
    threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
