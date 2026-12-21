"""Drive one owned service directly, alternating near-full and short inputs."""

import http.client
import json
import random
import sys

from live import APP, save

sys.path.insert(0, str(APP))
from local_runtime import HOST, LocalRuntime


def token_count(rt, text):
    c = http.client.HTTPConnection(HOST, rt.port, timeout=30)
    try:
        c.request(
            "POST",
            "/tokenize",
            json.dumps({"content": text, "add_special": False}),
            rt.headers,
        )
        res = c.getresponse()
        assert res.status == 200, res.status
        return len(json.load(res)["tokens"])
    finally:
        c.close()


def run():
    rt = LocalRuntime()
    rows = []
    rng = random.Random(27)
    try:
        rt.boot(lambda: None)
        for i in range(5):
            code = str(701352 + 173 * i)
            fillers = [
                f"{k:04d}号书架有{rng.randrange(10, 99)}本书，状态正常。"
                for k in range(720)
            ]
            lo, hi = 1, len(fillers)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                if token_count(rt, "\n".join(fillers[:mid])) < 7470:
                    lo = mid
                else:
                    hi = mid
            items = fillers[:lo]
            items.insert(i * lo // 4, "本次核对的唯一凭证为 " + code + "。")
            long = (
                f"第{i + 1}次清点。\n"
                + "\n".join(items)
                + "\n只输出本次核对的六位凭证数字，不要解释。"
            )
            for kind, q, expected in [
                ("long", long, code),
                ("short", f"请只重复数字 {531 + i}。", str(531 + i)),
            ]:
                answer, _, stats = rt.generate(
                    [dict(role="user", content=q)],
                    32,
                    None,
                    False,
                    lambda: None,
                    lambda _: None,
                )
                row = dict(
                    kind=kind,
                    position=i / 4 if kind == "long" else None,
                    answer=answer,
                    expected=expected,
                    **stats,
                    **rt.snapshot(),
                )
                rows.append(row)
                save("long.json", rows)
                print(row, flush=True)
                if kind == "long":
                    assert 7400 < stats["prompt_tokens"] < 8000
        assert rt.stats["peak"] < 8192 and rt.stats["starts"] == 1
    finally:
        rt.close()


if __name__ == "__main__":
    run()
