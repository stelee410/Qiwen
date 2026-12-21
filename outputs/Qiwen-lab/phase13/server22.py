"""Serve the growth experiment through the same local inference queue and journal."""

import fcntl
import json
import time

import mlx.core as mx
import server20 as old
import server21 as lab
from capture22 import read
from compact21 import Compact, Scoped
from dataset22 import ROOT, digest
from plastic22 import Delta, restore

PORT = 18772 if lab.TEST_DB else 18770
ASSETS = {
    "/growth": ("growth.html", "text/html"),
    "/growth.js": ("growth.js", "text/javascript"),
    "/growth.css": ("growth.css", "text/css"),
    "/growth.json": ("report.json", "application/json"),
}


def contrast(m, body, progress):
    q = old.short(body.get("q"))
    question = old.short(body.get("question"))
    info = json.loads((ROOT / "manifest.json").read_text())
    weights = restore(
        ROOT / "consolidated.npz", info["checksum"], digest(read()), info["selected"]
    )

    def pair():
        return m.probe(question, q)["pair"].tolist()

    progress("正在计算出厂分数")
    origin = pair()
    previous = m.patch.op
    try:
        progress("正在临时加载已巩固的专家增量")
        delta = Delta(m)
        delta.a = mx.array(weights)
        m.prefix = None
        m.patch.op = delta
        after = pair()
    finally:
        m.patch.op = previous
        m.prefix = None
    progress("已卸载增量，正在复核原始分数")
    if pair() != origin:
        raise RuntimeError("rollback mismatch")
    return {
        "before": origin,
        "after": after,
        "round": info["selected"],
        "restored": True,
    }


class Classroom(lab.Lab):
    def handle(self, path, body, progress):
        if path != "/contrast22":
            return super().handle(path, body, progress)
        if not isinstance(body, dict):
            raise ValueError("请填写短句。")  # noqa: TRY004
        old.short(body.get("q"))
        old.short(body.get("question"))
        try:
            if self.model is None:
                progress("正在加载本机千问")
                self.p = lab.approved()
                self.model = Compact()
                self.overlay = Scoped(self.model)
            if self.overlay.current:
                raise RuntimeError("nested update")
            return contrast(self.model, body, progress)
        except ValueError:
            raise
        except Exception:
            self.idle(True)
            raise
        finally:
            self.last = time.monotonic()


class Handler(lab.Handler):
    def do_POST(self):
        if (
            self.path
            in {
                "/learn",
                "/judge",
                "/expert",
                "/chat",
                "/study",
                "/probe",
                "/ask",
                "/contrast22",
                "/classify",
            }
            and not lab.TEST_DB
        ):
            lock = ROOT.parents[2] / "work/night/pilot.lock"
            if lock.exists():
                with lock.open("r") as session:
                    try:
                        fcntl.flock(session, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        return self.send(
                            {
                                "error": "本机正在进行单路夜间实验。可先查看夜研报告，结束后自动恢复课堂推理。"
                            }
                        )
                    return super().do_POST()
        return super().do_POST()

    def do_GET(self):
        if self.headers.get("Host") != old.HOST:
            return self.send({}, 403)
        if self.path in ("/night", "/night.css"):
            report = ROOT.parent / "night/night.html"
            if not report.is_file():
                return self.send({}, 404)
            before, rest = report.read_text().split("<style>", 1)
            css, after = rest.split("</style>", 1)
            if self.path == "/night.css":
                return self.send(css.encode(), mime="text/css")
            html = before + '<link rel="stylesheet" href="/night.css">' + after
            return self.send(html.encode(), mime="text/html")
        if self.path == "/health":
            return self.send(
                {
                    "service": "qiwen22",
                    "loaded": old.room.model is not None,
                    "testing": bool(lab.TEST_DB),
                }
            )
        if self.path in ASSETS:
            name, mime = ASSETS[self.path]
            return self.send((ROOT / name).read_bytes(), mime=mime)
        if self.path == "/":
            page = (
                (lab.ROOT / "index.html")
                .read_text()
                .replace("v0.21", "v0.22")
                .replace(
                    '<a href="/intro">',
                    '<a href="/growth">第 03 课 · 持续学习</a><a href="/intro">',
                )
            )
            return self.send(page.encode(), mime="text/html")
        return super().do_GET()


if __name__ == "__main__":
    old.HOST = f"127.0.0.1:{PORT}"
    old.Engine = Compact
    old.Overlay = Scoped
    lab.PATHS = (*lab.PATHS, "/contrast22")
    old.room = Classroom()
    with old.Local(("127.0.0.1", PORT), Handler) as http:
        print("http://" + old.HOST + "/growth")
        try:
            http.serve_forever(poll_interval=2)
        except KeyboardInterrupt:
            pass
        finally:
            old.worker.submit(old.room.idle, True).result()
            old.worker.shutdown()
