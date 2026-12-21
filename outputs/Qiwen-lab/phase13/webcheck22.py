"""Integration check, uses a disposable classroom. Does not touch a browser tab."""

import json
import urllib.error
import urllib.request as req
from pathlib import Path


def call(path, body=None, origin="http://127.0.0.1:18772"):
    request = req.Request(
        "http://127.0.0.1:18772/" + path,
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
    assert call("health")["service"] == "qiwen22" and call("health")["testing"]
    assert call("lesson")["lesson"]
    try:
        call("classify", {}, "https://example.org")
    except urllib.error.HTTPError as e:
        assert e.code == 403
    else:
        raise AssertionError("origin")
    data = call("growth.json")
    assert call("courses")["items"]["B"]["rows"]
    assert len(call("journal", {})["notes"]) == 0
    live = json.loads(Path("live.json").read_text())
    for k, i in [("transfer", 3), ("transfer", 23), ("guard", 27), ("final", 16)]:
        row = data["examples"][k][i]
        r = call("contrast22", {"q": row["q"], "question": row["question"]})
        assert r["restored"] and r["before"] == live["endpoints"]["A"][k]["scores"][i]
        assert r["after"] == live["endpoints"]["C"][k]["scores"][i]
        print(k, i, r)
    assert len(call("journal", {})["notes"]) == 0
    assert not call("release", {})["loaded"]
    print("webcheck22 OK")


if __name__ == "__main__":
    import os
    import subprocess
    import sys
    import tempfile
    import time

    with tempfile.TemporaryDirectory() as d:
        proc = subprocess.Popen(
            [sys.executable, "-Bu", "server22.py"],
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
