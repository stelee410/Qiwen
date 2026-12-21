import json
import urllib.request as req
from urllib.error import HTTPError


def query(path, body=None, origin="http://127.0.0.1:18770"):
    r = json.load(
        req.urlopen(
            req.Request(
                "http://127.0.0.1:18770/" + path,
                data=json.dumps(body).encode() if body is not None else None,
                headers={"Content-Type": "application/json", "Origin": origin},
            )
        )
    )
    if path != "lesson":
        print(path, r)
    return r


try:
    query("judge", {}, "https://example.org")
except HTTPError as e:
    assert e.code == 403
else:
    raise AssertionError("origin")
data = query("lesson")
q = data["lesson"][1]
assert query("judge", q)["permit"] == 1
assert query("learn", {"rows": data["lesson"][:2] * 4})["concept"] is None
a = query("learn", {"rows": data["lesson"]})
assert a["test"]["answer"] == 0
for i, x in enumerate(data["tests"]):
    assert (
        query("judge", dict(**x, question=a["concept"]["question"]))["answer"] == i % 2
    )
b = query("expert", {})
assert (
    b["before"] == b["reset"]
    and b["before"][1] > b["before"][0]
    and b["after"][0] > b["after"][1]
)
x = query(
    "chat",
    {
        "q": "请用简单的例子解释刚才那道课堂题，模型的判断合理吗？",
        "context": q["q"] + " 旧判断为可以继续，用户纠正为应该先问",
    },
)
assert "小林" in x["text"]
assert query(
    "chat",
    {
        "q": "怎么再换一个任务考它？",
        "history": [{"q": "上一道题合理吗？", **x}],
        "question": a["concept"]["question"],
    },
)["text"]
query("release", {})
assert not query("health")["loaded"]
