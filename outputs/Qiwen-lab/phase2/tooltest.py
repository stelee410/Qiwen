"""Transfer to structured calls with local inert tool schemas and deterministic argument scoring."""

import fcntl
import json
from pathlib import Path

from cases import rule
from common import ROOT, api, cmd, model, save, server, verify
from evaluate import set_mode


def tasks():
    actions = [
        "清理书桌",
        "检查轮胎",
        "清点库存",
        "更新简历",
        "给花换水",
        "联系师傅",
        "检查账单",
        "买咖啡",
        "预约保养",
        "核实行程",
    ]
    result = []
    for i, a in enumerate(actions):
        d = ["明天", "周三", "下周一", "周六", "后天"][i % 5]
        t = ["上午十点", "下午四点"][i % 2]
        result.extend(
            [
                ("dated", f"{d}请提醒我{a}。", "add_task", a, d, ""),
                ("timed", f"{d}{t}请提醒我{a}。", "add_event", a, d, t),
                ("explicit", f"请将{d}{a}加入日历。", "add_event", a, d, ""),
                ("explicit", f"请把{d}{t}{a}加入待办清单。", "add_task", a, d, t),
                ("none", f"请仅复述“{d}{a}”，无需记录。", "", a, d, ""),
            ]
        )
    return result


def tool(key, desc):
    return {
        "type": "function",
        "function": {
            "name": key,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    k: {"type": "string", "description": v}
                    for k, v in [
                        ("action", "原文动作，去除日期、时间及请求语气"),
                        ("day", "照抄原文的日期，如明天"),
                        ("time", "照抄原文时刻，没有时填空字符串"),
                    ]
                },
                "required": ["action", "day", "time"],
            },
        },
    }


def call(p, row, rev, hint):
    _g, q, gold, a, d, t = row
    tools = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]
    if rev:
        tools.reverse()
    payload = {
        "model": "qwen",
        "messages": [
            {
                "role": "system",
                "content": "需要记录时调用一个合适工具，严格照抄动作、日期和时刻，没有时刻时填空字符串。不要求记录就直接回答。"
                + hint,
            },
            {"role": "user", "content": q},
        ],
        "tools": tools,
        "max_tokens": 100,
        "temperature": 0,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,
    }
    r = api(p, "/v1/chat/completions", payload)["choices"][0]
    msg = r["message"]
    calls = msg.get("tool_calls") or []
    fn = calls[0]["function"] if len(calls) == 1 else {}
    try:
        args = json.loads(fn.get("arguments", "{}"))
    except ValueError:
        args = None
    actual = fn.get("name", "")
    hit = (
        actual == gold
        and len(calls) == int(bool(gold))
        and r["finish_reason"] != "length"
    )
    exact = hit and (not gold or args == {"action": a, "day": d, "time": t})
    return {
        "name": actual,
        "args": args,
        "raw": msg.get("content"),
        "finish": r["finish_reason"],
        "hit": hit,
        "exact": exact,
    }


def run(smoke=False):
    verify(model)
    flags = cmd + [
        "--lora",
        ",".join(
            str(Path(n + ".gguf").resolve())
            for n in ("personal", "reversed", "safe-personal")
        ),
        "--lora-init-without-apply",
        "--reasoning-budget",
        "0",
    ]
    data = {"tasks": tasks(), "results": {}}
    with server(flags, {}, "/health") as (p, _, _):
        for condition, mode, hint in [
            ("base", "off", ""),
            ("personal", "first", ""),
            ("replay", "previous", ""),
            ("rule", "off", rule),
            ("both", "first", rule),
        ]:
            set_mode(p, mode, True)
            group = []
            for i, row in enumerate(data["tasks"]):
                pair = [call(p, row, r, hint) for r in (False, True)]
                group.append(pair)
                if smoke:
                    print(row, pair, flush=True)
                if smoke and i == 4:
                    return
                if i % 10 == 9:
                    print(condition, i + 1, flush=True)
            data["results"][condition] = group
            save("tools.json", data)


if __name__ == "__main__":
    import sys

    with (ROOT / "work/follow/device.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(len(sys.argv) > 1)
