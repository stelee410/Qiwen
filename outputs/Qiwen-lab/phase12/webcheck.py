"""Integration check, uses a disposable classroom. Does not touch a browser tab."""

import json
import urllib.error
import urllib.request as req


def call(path, body=None, origin="http://127.0.0.1:18771"):
    request = req.Request(
        "http://127.0.0.1:18771/" + path,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json", "Origin": origin},
    )
    with req.urlopen(request, timeout=180) as r:
        if r.headers.get_content_type() == "application/json":
            return json.load(r)
        for line in r:
            event = json.loads(line)
            if "progress" in event:
                print(event["progress"])
            if "error" in event:
                raise ValueError(event["error"])
            if "result" in event:
                return event["result"]
    raise AssertionError("empty response")


def run():
    assert call("health")["service"] == "qiwen21" and call("health")["testing"]
    assert call("lesson")["lesson"]
    try:
        call("classify", {}, "https://example.org")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    else:
        raise AssertionError("origin")
    data = call("courses")
    rows = data["items"]["B"]["rows"]
    assert (
        call("study", {"key": "B", "rows": rows[:2]})["decision"]["decision"] == "wait"
    )
    assert not call("health")["loaded"]
    assert call("performance")["fast128"]["peak"] > 0
    for key in ["B", "C", "A", "D"]:
        res = call("study", {"key": key, "rows": data["items"][key]["rows"]})
        rec = res["decision"]
        expected = call("records")["study"][key]
        print(key, rec["decision"], rec.get("reverse"), rec.get("changes"))
        assert rec == expected["decision"]
        assert res["test"] == expected["test"]
        if key == "B":
            assert not call("release", {})["loaded"]
        probe = call("probe", {"token": res["token"], "q": res["exam"][-1]["q"]})
        print(probe)
        assert probe["final"] == res["test"]["selected"]["pred"][-1]
        call("discard", {"token": res["token"]})
        try:
            call("probe", {"token": res["token"], "q": "测试"})
        except ValueError:
            pass
        else:
            raise AssertionError("invalidated token")
    e = []
    for kind, text in zip("MKST", data["examples"], strict=True):
        r = call("classify", {"q": text})
        assert r["kind"] == kind
        if r["save"]:
            e.append(r)
    assert r["output"] == "432"
    assert call("apply", {"id": e[-1]["id"], "q": "Z,B,Z,A"})["trace"][-1][
        "values"
    ] == ["A", "B", "Z"]
    assert len(call("journal", {})["notes"]) == 3
    assert (
        call("lookup", {"q": "这个项目叫什么？"})["matches"][0]["source"]
        == data["examples"][0]
    )
    assert (
        call("lookup", {"q": "一小时有几分钟？"})["matches"][0]["source"]
        == data["examples"][1]
    )
    r = call("ask", {"q": "这个项目叫什么？"})
    print(r)
    assert r["sources"][0]["source"] == data["examples"][0]
    call("forget", {"id": e[0]["id"]})
    assert not call("lookup", {"q": "这个项目叫什么？"})["matches"]
    print("webcheck OK")


if __name__ == "__main__":
    import os
    import subprocess
    import sys
    import tempfile
    import time

    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.Popen(
            [sys.executable, "-Bu", "server21.py"],
            env=dict(os.environ, QIWEN_TEST_DB=d + "/test.db"),
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("test server failed")
                try:
                    call("health")
                except OSError:
                    time.sleep(0.2)
                else:
                    break
            run()
        finally:
            proc.terminate()
            proc.wait()
