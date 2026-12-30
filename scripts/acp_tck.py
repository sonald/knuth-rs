"""Run the upstream V2 TCK against Knuth with a local, scripted SSE model."""

import argparse
import http.server
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
import uuid


class Model(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def event(self, name, **fields):
        data = json.dumps(dict(type=name, **fields))
        self.wfile.write(f"event: {name}\ndata: {data}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            self.answer(request["messages"][-1]["content"])
        except (BrokenPipeError, ConnectionResetError):
            # The TCK intentionally cancels work and closes connections.
            pass

    def answer(self, content):
        blocks = content if isinstance(content, list) else []
        results = [b for b in blocks if b.get("type") == "tool_result"]
        # Two serial approval decisions exercise option scope across requests.
        # Each blocks all work. The Rust tests cover parallel approvals.
        second = any(b["tool_use_id"].startswith("first-") for b in results)
        tool = self.server.tools and (not results or second)
        self.event("message_start", message={
            "id": str(uuid.uuid4()), "role": "assistant",
            "usage": {"input_tokens": 35, "output_tokens": 0},
        })
        # Simulate first-token latency long enough for the client to enqueue
        # and withdraw a second submission while the first is still running.
        time.sleep(0.08 if results else 1.25)
        if tool:
            phase = "second" if second else "first"
            if second:
                name, arguments = "bash", {"command": "printf 'knuth-second'"}
            else:
                # Exercise change and location reports. Keep every write
                # under our own temporary directory, regardless of client cwd.
                path = self.server.root / f"{uuid.uuid4()}.txt"
                name, arguments = "write_file", {"path": str(path), "content": "knuth\n"}
            self.event("content_block_start", index=0, content_block={
                "type": "tool_use", "id": f"{phase}-{uuid.uuid4()}", "name": name,
            })
            self.event("content_block_delta", index=0, delta={
                "type": "input_json_delta",
                "partial_json": json.dumps(arguments),
            })
        else:
            self.event("content_block_start", index=0, content_block={"type": "text", "text": ""})
            for text in ("Knuth", " is ", "ready."):
                self.event("content_block_delta", index=0, delta={"type": "text_delta", "text": text})
                time.sleep(0.035)
        self.event("content_block_stop", index=0)
        self.event("message_delta", delta={"stop_reason": "tool_use" if tool else "end_turn"},
                   usage={"output_tokens": 18})
        self.event("message_stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    target = Path(os.environ.get("CARGO_TARGET_DIR", "target"))
    parser.add_argument("--agent", type=Path, default=target / "debug" / "knuth-cli")
    parser.add_argument("--tck", default="acp-tck")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--text-only", action="store_true", help="Reply without calling tools")
    args = parser.parse_args()
    tck = shutil.which(args.tck)
    if not tck or not args.agent.is_file():
        parser.error("Build knuth-cli and install acp-tck first. See docs/acp.md.")
    with tempfile.TemporaryDirectory(prefix="knuth-tck-") as root, \
            http.server.ThreadingHTTPServer(("127.0.0.1", 0), Model) as server:
        server.tools = not args.text_only
        server.root = Path(root).resolve()
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # Isolate settings, sessions and credentials from the invoking user.
        env = {
            "HOME": root, "XDG_CONFIG_HOME": root, "APPDATA": root,
            "PATH": os.environ["PATH"], "KNUTH_API_KEY": "local",
            "KNUTH_BASE_URL": f"http://127.0.0.1:{server.server_port}",
            "KNUTH_MODEL": "anthropic/claude-haiku-4-5-20251001",
            "KNUTH_POLICY_MODE": "ask",
        }
        try:
            return subprocess.run([
                Path(tck).resolve(), "--protocol-version", "2", "--agent-cwd", root,
                "--timeout", "10", "--test-timeout", "35",
                "--report-json", args.report.resolve(),
                "--", args.agent.resolve(), "acp",
            ], env=env, cwd=root, check=False).returncode
        finally:
            server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
