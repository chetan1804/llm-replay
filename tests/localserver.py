"""A real HTTP server on 127.0.0.1 that streams Server-Sent Events.

Used to prove that recording passes a stream through chunk by chunk over a
real socket (no buffering), with httpx's default transport.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


@dataclass
class ServerState:
    gate: threading.Event = field(default_factory=threading.Event)
    gate_opened_in_time: bool | None = None
    requests: int = 0


@contextmanager
def sse_server() -> Iterator[tuple[str, ServerState]]:
    state = ServerState()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("content-length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            state.requests += 1
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            words = body.get("words", ["one", "two", "three"])
            for index, word in enumerate(words):
                chunk = {"choices": [{"index": 0, "delta": {"content": word}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                if index == 0 and body.get("wait_for_client"):
                    # The client must read the first event before we send more.
                    state.gate_opened_in_time = state.gate.wait(timeout=5)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()
