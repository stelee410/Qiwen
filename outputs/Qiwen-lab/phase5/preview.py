"""Preview tool arguments for the selected expert. No tool is executed."""

import json, re
from native import api, cmd, model, verify, server, read_memory, test, load, save
from study import clocks, DATE
from bench import tool, messages


def fill(p, q, name):
    spec = tool(name, {"add_task": "加入待办清单", "add_event": "加入日历"}[name])
    payload = dict(
        model="qwen",
        messages=messages(q),
        tools=[spec],
        temperature=0,
        stream=False,
        max_tokens=100,
        cache_prompt=False,
        chat_template_kwargs=dict(enable_thinking=False),
    )
    res = api(p, "/v1/chat/completions", payload)["choices"][0]
    calls = res["message"].get("tool_calls") or []
    if len(calls) != 1 or res["finish_reason"] == "length":
        return None
    fn = calls[0]["function"]
    if fn["name"] != name:
        return None
    try:
        args = json.loads(fn["arguments"])
    except (ValueError, TypeError):
        return None
    return args if isinstance(args, dict) else None


def as_written(q, args):
    days = DATE.findall(q)
    times = clocks(q)
    if (
        not args
        or set(args) != {"action", "day", "time"}
        or len(days) != 1
        or len(times) > 1
    ):
        return None
    if (
        not all(type(x) == str for x in args.values())
        or not args["action"]
        or args["action"] not in q
    ):
        return None
    return dict(args, day=days[0], time=times[0] if times else "")


def run():
    verify(model)
    raw = load("native")
    safe = load("safe")["rows"]
    rows = []
    with server(
        cmd + ["--load-mode", "none", "--reasoning-budget", "0", "-lv", "5"],
        {},
        "/health",
    ) as (p, log, pid):
        for i, (t, r) in enumerate(zip(test(), safe)):
            q = t["q"]
            assert q == r["q"]
            key = r["selected"]
            a, b = raw["runs"][key]["pairs"][i] if key else (None, None)
            name = "add" + a if a == b and a in ("_task", "_event") else None
            args = fill(p, q, name) if name else None
            candidate = as_written(q, args)
            gold = {k: t[k] for k in ["day", "action", "time"]}
            match = name == t["want"]
            rows.append(
                dict(
                    q=q,
                    expert=key,
                    name=name,
                    args=args,
                    candidate=candidate,
                    tool=match,
                    exact=match and args == gold,
                    copy=match and candidate == gold,
                )
            )
            save("preview.json", dict(rows=rows, peak=read_memory(pid)))
        lines = [
            s
            for s in log.read_text().splitlines()
            if re.search("offloaded|Metal[0-9]|GPU name|offloading|Apple M5", s, re.I)
            and "/" not in s.split("layers")[0].replace("33/33", "")
        ][:40]
        save("metal.json", lines)
        print({k: sum(x[k] for x in rows) for k in ("tool", "exact", "copy")})


if __name__ == "__main__":
    run()
