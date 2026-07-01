#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

from adame_backend.jsonrpc import error_response, notification, success_response, RpcError
from adame_backend.server_core import AdameBackend


# Methods handled inline on the reader thread because they must run even while a
# long turn occupies a worker thread (interrupt) or must stop the loop (shutdown).
INLINE_METHODS = {"shutdown", "chat/interrupt"}


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


class Server:
    """Concurrent JSON-RPC server over stdio.

    A single reader thread owns stdin: it resolves responses to our outgoing
    main-process requests, handles a couple of fast methods inline, and dispatches
    every other request to a daemon worker thread. This keeps the reader free to
    deliver an interrupt (or a main-process permission response) while a chat turn
    runs on a worker.
    """

    def __init__(self) -> None:
        data_dir = Path(os.environ.get("ADAME_DATA_DIR", "")).expanduser()
        if not str(data_dir):
            data_dir = Path.home() / ".adame"
        self.running = True
        self._write_lock = threading.Lock()
        self._id_lock = threading.Lock()
        self._pending_lock = threading.Lock()
        self._next_outgoing_id = 1_000_000
        self._pending_main: dict[int, "queue.Queue[tuple[bool, Any]]"] = {}
        self.backend = AdameBackend(data_dir=data_dir, notify=self.notify, main_request=self.call_main)
        self.backend.start_scheduler()

    # --- output -----------------------------------------------------------
    def write_frame(self, frame: dict[str, Any]) -> None:
        with self._write_lock:
            sys.stdout.write(json.dumps(frame, separators=(",", ":")) + "\n")
            sys.stdout.flush()

    def notify(self, method: str, params: Any = None) -> None:
        self.write_frame(notification(method, params))

    # --- backend -> main round-trip --------------------------------------
    def call_main(self, method: str, params: Any = None, timeout_seconds: float = 120.0) -> Any:
        with self._id_lock:
            request_id = self._next_outgoing_id
            self._next_outgoing_id += 1

        result_queue: "queue.Queue[tuple[bool, Any]]" = queue.Queue(maxsize=1)
        with self._pending_lock:
            self._pending_main[request_id] = result_queue

        self.write_frame({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
        try:
            ok, payload = result_queue.get(timeout=timeout_seconds)
        except queue.Empty as error:
            raise TimeoutError(f"Timed out waiting for main process response to {method}") from error
        finally:
            with self._pending_lock:
                self._pending_main.pop(request_id, None)

        if not ok:
            raise RuntimeError(payload or "main process request failed")
        return payload

    def _resolve_main(self, request_id: int, message: dict[str, Any]) -> None:
        with self._pending_lock:
            result_queue = self._pending_main.get(request_id)
        if result_queue is None:
            return
        if message.get("error"):
            result_queue.put((False, message["error"].get("message") or "main process request failed"))
        else:
            result_queue.put((True, message.get("result")))

    # --- request handling -------------------------------------------------
    def handle_message(self, message: dict[str, Any]) -> None:
        request_id = message.get("id")
        method = message.get("method")
        if method is None:
            return
        try:
            result = self.backend.handle(method, message.get("params"))
            if request_id is not None:
                self.write_frame(success_response(request_id, result))
        except RpcError as error:
            if request_id is not None:
                self.write_frame(error_response(request_id, error.code, error.message, error.data))
        except Exception as error:  # noqa: BLE001 - report unexpected failures to the client
            log(traceback.format_exc())
            if request_id is not None:
                self.write_frame(error_response(request_id, -32603, str(error)))

    def run(self) -> int:
        while self.running:
            line = sys.stdin.readline()
            if not line:
                break
            raw = line.strip()
            if not raw:
                continue
            try:
                message = json.loads(raw)
            except json.JSONDecodeError as error:
                self.write_frame(error_response(None, -32700, f"Parse error: {error}"))
                continue
            if not isinstance(message, dict):
                self.write_frame(error_response(None, -32600, "Invalid request"))
                continue

            request_id = message.get("id")
            method = message.get("method")

            # Response to one of our outgoing main-process requests.
            if request_id is not None and method is None and ("result" in message or "error" in message):
                self._resolve_main(request_id, message)
                continue

            if method is None:
                continue

            if method == "shutdown":
                self.write_frame(success_response(request_id, {"ok": True}))
                self.running = False
                break

            if method in INLINE_METHODS:
                # Fast, must not be blocked behind a running turn.
                self.handle_message(message)
                continue

            worker = threading.Thread(target=self.handle_message, args=(message,), daemon=True)
            worker.start()
        return 0


def main() -> int:
    return Server().run()


if __name__ == "__main__":
    raise SystemExit(main())
