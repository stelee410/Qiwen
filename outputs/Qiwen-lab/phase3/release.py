"""Unload the owned server, then recall a stored synthetic fact after reloading."""

import sys
import time

from live import APP, save

sys.path.insert(0, str(APP))
from engine import Engine
from local_runtime import LocalRuntime


def run():
    rt = LocalRuntime()
    e = Engine(":memory:", "qwen3.5:9b", runtime=rt)
    data = {}
    try:
        e.action("auto", {"enabled": False})
        mid = e.action("remember", {"text": "紫藤项目代号是 X31。", "kind": "事实"})[
            "id"
        ]
        for key in ("before", "after"):
            cid = e.action("new", {})["chat"]
            start = time.monotonic()
            e.action("ask", {"id": cid, "text": "紫藤项目代号是什么？只回答代号。"})
            with e.cv:
                assert e.cv.wait_for(lambda: not e.live and not e.fg, timeout=180)
            t = e.state(cid)["turns"][-1]
            assert "X31" in t["answer"] and mid in t["meta"]["memories"], t
            data[key] = dict(
                rt.snapshot(),
                answer=t["answer"],
                seconds=round(time.monotonic() - start, 2),
            )
            print(data[key], flush=True)
            if key == "before":
                process = rt.proc
                e.action("release", {})
                data["released"] = rt.snapshot()
                assert (
                    process.poll() is not None
                    and rt.proc is None
                    and not data["released"]["current"]
                )
        assert data["after"]["starts"] == 2
    finally:
        e.shutdown()
    assert rt.proc is None
    save("release.json", data)


if __name__ == "__main__":
    run()
