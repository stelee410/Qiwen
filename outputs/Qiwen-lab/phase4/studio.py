"""Loopback learning sandbox. Uses a fresh private folder on each start."""

import argparse
import os
import signal
import tempfile

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Qiwen"))
from server import Handler, ThreadingHTTPServer

from study import HERE, Study, training


class Page(Handler):
    def do_GET(self):
        if self.path == "/" and self.headers.get("Host") == self.server.host:
            return self.send_data((HERE / "studio.html").read_bytes())
        if self.path == "/examples" and self.allowed():
            return self.send_data(training())
        super().do_GET()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18766)
    ap.add_argument("--nine", action="store_true")
    args = ap.parse_args()
    os.umask(0o077)
    with (
        tempfile.TemporaryDirectory() as root,
        ThreadingHTTPServer(("127.0.0.1", args.port), Page) as srv,
    ):
        srv.host = "127.0.0.1:" + str(srv.server_port)
        srv.engine = Study(root, four=not args.nine)
        for sig in (signal.SIGHUP, signal.SIGTERM):
            signal.signal(sig, signal.default_int_handler)
        print(
            "栖问 · 权重实验室  http://" + srv.host + "/  关闭终端或按 Ctrl+C 结束实验",
            flush=True,
        )
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.engine.shutdown()


if __name__ == "__main__":
    main()
