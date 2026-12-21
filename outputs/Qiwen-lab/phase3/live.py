"""Drive real v0.12 through its HTTP API, using only a temporary database."""

import http.client
import json
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

APP = Path(__file__).resolve().parents[2] / "Qiwen"


def save(name, data):
    Path(name).write_text(json.dumps(data, ensure_ascii=False, indent=2))


def run(backend="local9", report_path="live.json"):
    with tempfile.TemporaryDirectory() as td:
        p = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "server.py",
                "--backend",
                backend,
                "--port",
                "0",
                "--db",
                td + "/test.sqlite",
            ],
            cwd=APP,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            line = p.stdout.readline()
            port = int(re.search(r"127.0.0.1:(\d+)", line)[1])
            print(line, flush=True)

            def api(op="", **args):
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
                try:
                    c.request(
                        "POST" if op else "GET",
                        "/api/" + op
                        if op
                        else "/state?chat=" + str(args.get("chat", 1)),
                        json.dumps(args) if op else None,
                        {"Content-Type": "application/json"},
                    )
                    r = c.getresponse()
                    d = json.load(r)
                    assert r.status == 200, d
                    return d
                finally:
                    c.close()

            def wait(pred, cid=1, timeout=300):
                start = time.monotonic()
                while time.monotonic() - start < timeout:
                    s = api(chat=cid)
                    if pred(s):
                        return s
                    time.sleep(0.08)
                raise TimeoutError(s["runtime"], s["live"])

            report = {"checks": []}

            def ask(cid, text):
                tid = api("ask", id=cid, text=text)["id"]
                s = wait(
                    lambda d: (
                        d["turns"]
                        and d["turns"][-1]["id"] == tid
                        and d["turns"][-1]["status"] not in ["排队", "生成中"]
                    ),
                    cid,
                )
                turn = s["turns"][-1]
                assert turn["status"] == "完成", turn
                print(text, turn["answer"][:80], s["runtime"], flush=True)
                report["checks"].append(turn)
                return turn

            ask(1, "我喜欢用中文交流。青苔项目的代号是 C90。")
            s = wait(lambda s: any("C90" in m["body"] for m in s["proposals"]))
            proposal = next(m for m in s["proposals"] if "C90" in m["body"])
            mid = api(
                "remember",
                text=proposal["body"],
                kind=proposal["kind"],
                proposal=proposal["id"],
            )["id"]
            for j in range(5):
                api(
                    "job",
                    text=f"为第{j + 1}个图书室拟一份周末读书会计划，列出人数限制和备用方案。每阶段控制在80字以内。",
                )
            for i in range(3):
                wait(lambda s: s["live"] and s["live"][0] == "bg")
                time.sleep(0.38)
                cid = api("new")["chat"]
                if i == 0:
                    t = ask(cid, "请用计算器算一下 (172+321)*28")
                    assert "13804" in t["answer"].replace(",", "") and any(
                        x["name"] == "calculate" and x["ok"] for x in t["meta"]["tools"]
                    )
                elif i == 1:
                    t = ask(cid, "青苔项目的代号是什么？")
                    assert "C90" in t["answer"] and mid in t["meta"]["memories"]
                else:
                    t = ask(cid, "请调用时钟，告诉我今天是星期几。")
                    assert any(
                        x["name"] == "clock" and x["ok"] for x in t["meta"]["tools"]
                    )
            s = wait(
                lambda s: (
                    all(j["status"] in ("完成", "出错") for j in s["jobs"])
                    and not s["live"]
                ),
                timeout=800,
            )
            report.update(jobs=s["jobs"], runtime=s["runtime"])
            save(report_path, report)
            assert len(s["jobs"]) == 5 and all(
                j["status"] == "完成" and len(j["stages"]) == 3 for j in s["jobs"]
            )
            assert sum(j["interrupts"] for j in s["jobs"]) >= 3
            assert s["runtime"]["peak"] < s["runtime"]["budget"] and s["runtime"]["starts"] == 1
            print("passed", s["runtime"], flush=True)
        finally:
            p.terminate()
            p.wait(20)


if __name__ == "__main__":
    run()
