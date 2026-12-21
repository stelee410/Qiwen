"""Local session-only teaching sandbox. No user data or checkpoint writes."""

import numpy as np
from lesson import dataset, prompt
from native7 import Experiment
from weights import TOKENS, bank

from challenge import challenge, probe
from clock_lesson import course
from consolidate import approved, train_lessons
from hierarchy import START, TOOLS, adapters, describe, observation
from restart import respond
from syllabus import syllabus

SCENES = ["工作", "家庭"]
LABELS = ["日历", "待办"]
KINDS = {
    "constant": "固定",
    "scene": "按场景",
    "time": "按时刻",
    "interaction": "场景和时刻联合判断",
}
HELP = """当前只预测日历和待办，工具不会执行。直接输入一句短提醒即可。
「规律」查看证据，「对照 句子」同时查看 v0.17。
「新课」从空白课程开始，用「教 工作 待办 句子」或「教 家庭 日历 句子」等组合教学。
「撤销」移除最近一条新课示教，「复原」丢弃本次新课，载入通过验证的 v0.18。
新课仅保存在本次进程中，未通过长期验证。可输入「帮助」或「退出」。"""


def answer(pair):
    return (
        LABELS[TOKENS.index(pair[0])]
        if pair[0] == pair[1] and pair[0] in TOKENS
        else "不确定，暂缓"
    )


def title(key):
    return SCENES[key // 2] + ("有时刻" if key % 2 == 0 else "无时刻")


class Session:
    def __init__(self, m):
        self.m = m
        self.base = [bank(START)] * 4
        self.tests = {r["q"] for r in syllabus() if r["split"] != "feedback"} | {
            r["q"] for r in challenge() + course()[16:] + dataset()[128:]
        }
        self.notes = {}
        self.reset()

    def reset(self):
        self.head, self.model = approved()
        self.options = adapters(self.model)
        self.notes.clear()
        self.custom = False

    def refit(self):
        self.custom = True
        if not self.notes:
            self.head, self.model, self.options = None, None, self.base
            return
        features, examples = zip(*self.notes.values())
        self.head, self.model = train_lessons(features, examples)
        self.options = adapters(self.model)

    def show(self):
        if self.model is None:
            return "新课暂无证据，回退 v0.17。"
        lines = [
            ("新课预览" if self.custom else "已验证的 v0.18")
            + " · "
            + KINDS[self.model[0]["kind"]]
        ]
        for leaf, counts in enumerate(self.model[0]["counts"]):
            keys = [k for k, v in enumerate(self.model[0]["mapping"]) if v == leaf]
            result = describe(self.model, keys[0])["majority"]
            name = LABELS[TOOLS.index(result)] if result else "证据不足，回退 v0.17"
            lines.append(
                "、".join(map(title, keys))
                + f" → {name}（日历 {counts[0]}，待办 {counts[1]}）"
            )
        return "\n".join(lines)

    def handle(self, line):
        if line == "帮助":
            return HELP
        if line == "复原":
            self.reset()
            return self.show()
        if line == "新课":
            if self.custom and self.notes:
                return "正在教学，清空请先输入「复原」。"
            self.refit()
            return self.show()
        if line == "撤销":
            if not self.notes:
                return "暂无可撤销的示教。"
            self.notes.popitem()
            self.refit()
            return self.show()
        if line == "规律":
            return self.show()
        q = line
        teach = line.split()[0] == "教"
        compare = line.split()[0] == "对照"
        if teach:
            fields = line.split(maxsplit=3)
            if len(fields) != 4 or fields[1] not in SCENES or fields[2] not in LABELS:
                return HELP
            if not self.custom:
                return "先输入「新课」以隔离本次教学。"
            _, scene, tool, q = fields
            if q in self.tests:
                return "测评集原题不参与示教。"
            if q in self.notes:
                return "已有相同问题，未重复计数。"
            if len(self.notes) >= 96:
                return "本次新课已达到 96 条。"
        elif compare:
            if len(line.split()) < 2:
                return HELP
            q = line.split(maxsplit=1)[1]
        if len(prompt(self.m.tok, q, 0)) > 256:
            return "仅支持短提醒。"
        key, h, raw = probe(self.m, q, self.head)
        if teach:
            records = [self.m.one(q, o) for o in (0, 1)]
            feats = {
                k: np.stack([r[k] for r in records])
                for k in ("x", "ids", "p", "g", "u")
            }
            cell = 2 * SCENES.index(scene) + raw % 2
            self.notes[q] = (
                h[0],
                observation(
                    cell, TOOLS[LABELS.index(tool)], feats, self.m.d.astype("d")
                ),
            )
            self.refit()
            return f"已记录第 {len(self.notes)} 条，{title(cell)}。\n" + self.show()
        pair = respond(self.m, q, self.options, key)
        fallback = self.model is None or not describe(self.model, key)["learned"]
        label = "回退 v0.17" if fallback else "新课" if self.custom else "v0.18"
        result = f"{title(key)} · {label} 预测 {answer(pair)}"
        if compare:
            result += " · v0.17 预测 " + answer(respond(self.m, q, self.base, key))
        return result


def main():
    print(HELP)
    m = Experiment(146)
    try:
        s = Session(m)
        while True:
            line = input("栖问 > ").strip()
            if line == "退出":
                break
            if line:
                print(s.handle(line))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        m.close()


if __name__ == "__main__":
    main()
