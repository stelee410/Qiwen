"""Interactive local reminder-choice lab. No tools are invoked."""

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
from lesson import dataset, prompt

from memory8 import Coach, digest
from weights import TOKENS, WORK, Runtime, bank, features

SCENES = {"工作": "A", "家庭": "B"}
NAMES = {"日历": "add_event", "待办": "add_task"}
HELP = """输入一句提醒，查看模型两种排列的预测。这里只预览，不执行工具。
输入 教 工作 待办 句子 或 教 家庭 日历 句子 来确认偏好。
可用指令有 状态、放弃未巩固、撤销、退出。撤销会回到上一个长期版本，并移除之后的反馈。
输入空闲两秒后开始复习。只用合成例子，反馈特征会写入本机实验库。"""


def choice(pair):
    return (
        {TOKENS[0]: "日历", TOKENS[1]: "待办"}.get(pair[0], "其他")
        if pair[0] == pair[1]
        else "两次不一致，暂缓"
    )


def ask(rt, q, state):
    rt.m.patch.bank = bank(state)
    return [rt.m.one(q, o, True)["top"] for o in (0, 1)]


def human(rt, coach, line):
    if line == "状态":
        pending = "是" if coach.log.pending() else "否"
        return f"版本 {coach.log.current()[0]}，反馈 {len(coach.log.examples())} 条，待复习 {pending}"
    if line == "放弃未巩固":
        coach.undo(discard_only=True)
        return "已移除上次巩固后新增的反馈。"
    if line == "撤销":
        return "已撤销" if coach.undo() else "已在初始版本"
    if line == "帮助":
        return HELP
    teach = line.startswith("教 ")
    if teach:
        parts = line.split(maxsplit=3)
        if len(parts) != 4 or parts[1] not in SCENES or parts[2] not in NAMES:
            return HELP
        _, domain, tool, q = parts
        if q in {r["q"] for r in rt.rows if r["split"] != "feedback"} or q in {
            r["q"] for r in dataset()[128:]
        }:
            return "该题属于测评集，不写入。"
    else:
        q = line
    if len(prompt(rt.m.tok, q, 0)) > 256:
        return "这个实验仅接受短提醒。"
    before = choice(ask(rt, q, coach.log.current()[2]))
    if not teach:
        return "当前预测 " + before
    records = [rt.m.one(q, o) for o in (0, 1)]
    raw = {k: np.stack([r[k] for r in records]) for k in ("x", "ids", "p", "g", "u")}
    new = features(raw, rt.d, [(SCENES[domain], NAMES[tool])])
    key = digest(q.encode())
    try:
        if not coach.teach(key, new):
            return "已记录过这条相同反馈。"
    except ValueError as exc:
        if str(exc) == "conflicting feedback":
            return "同一句已有不同反馈，保留原记录。"
        raise
    preview = choice(ask(rt, q, coach.preview))
    coach.start()
    return f"当前预测 {before}，临时预览 {preview}，已加入复习。"


def read_lines(inputs):
    for line in sys.stdin:
        inputs.put(line.strip())
    inputs.put("退出")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=WORK / "lab.sqlite")
    args = parser.parse_args()
    rt = Runtime()
    try:
        coach = Coach(rt, args.db)
        try:
            inputs = queue.Queue()
            threading.Thread(target=read_lines, args=(inputs,), daemon=True).start()
            print(HELP, flush=True)
            deadline = time.monotonic() + 2
            while True:
                try:
                    line = inputs.get(
                        timeout=max(0, deadline - time.monotonic())
                        if coach.job
                        else None
                    )
                except queue.Empty:
                    event = coach.tick(busy=not inputs.empty())
                    if isinstance(event, dict):
                        print(
                            "复习完成，已更新长期版本。"
                            if event.get("accepted")
                            else "复习完成，保留当前长期版本。",
                            flush=True,
                        )
                    continue
                if line == "退出":
                    break
                if line:
                    print(human(rt, coach, line), flush=True)
                deadline = time.monotonic() + 2
        finally:
            coach.log.close()
    finally:
        rt.close()


if __name__ == "__main__":
    main()
