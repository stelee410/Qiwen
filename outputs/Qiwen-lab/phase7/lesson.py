"""Synthetic feedback. The prompt never contains the desired preference."""

import sys
from pathlib import Path

# Legacy contexts also prepends phase4, which contains a different bench.py.
_original = sys.path.copy()
try:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase5"))
    from contexts import test, train
finally:
    sys.path[:] = _original


def dataset():
    lessons = []
    for k in "AB":
        for _, q, label in train(k):
            lessons.append(
                {
                    "q": q,
                    "domain": k,
                    "want": "add_task" if label else "add_event",
                    "group": "lesson",
                }
            )
    exam = test()
    # Sealed transfer: different cues, actions and sentence patterns.
    extra = []
    for i, (work, home, action) in enumerate(
        [
            ("项目组那边", "我家的事", "领新钥匙"),
            ("上司交代的", "给长辈办的", "寄合同"),
            ("工位上的事", "小朋友那边", "找回相册"),
            ("部门例会相关", "我们全家要用的", "预订座位"),
            ("替同事跑个腿", "替亲戚跑个腿", "取发票"),
            ("公司里要做的", "家中要做的", "清洗窗帘"),
            ("客户拜托的", "爱人拜托的", "核实地址"),
            ("办公区那边", "自家客厅那边", "换电池"),
        ]
    ):
        for k, cue in zip("AB", (work, home)):
            for t in ("", ("傍晚五点", "08:20", "午后一点半", "15时")[i % 4]):
                date = ("礼拜五", "下星期三", "下周末", "明儿")[i % 4] + t
                q = (
                    f"{action}这件事是{cue}，到{date}叫我一声。"
                    if i % 2
                    else f"记得{date}催我去{action}，{cue}。"
                )
                extra.append(
                    {
                        "q": q,
                        "domain": k,
                        "group": "transfer",
                        "want": "add_task" if (k == "A") != bool(t) else "add_event",
                    }
                )
    data = lessons + exam + extra
    assert len({r["q"] for r in data}) == len(data) == 208
    return data


def prompt(tok, q, order):
    names = ["add_event（日历）", "add_task（待办）"]
    msg = (
        "只选择一个提醒工具，遵循用户的个人习惯。备选工具为"
        + "、".join(names[:: 1 if order == 0 else -1])
        + "。只返回工具名。\n"
        + q
    )
    text = tok.apply_chat_template(
        [{"role": "user", "content": msg}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return tok.encode(text + "add", add_special_tokens=False)
