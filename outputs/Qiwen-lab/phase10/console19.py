"""Interactive research sandbox. Only course item IDs and choices can be saved."""

import json
from pathlib import Path

from native7 import Experiment

from confound19 import build
from data19 import order_for, signature
from learner19 import BITS, DIMS, belief, choose, explain, state
from runtime19 import approved, predict
from study19 import teaching_pool
from tasks19 import WORK, digest

HELP = """栖问 v0.19 · 仅模拟选择，不执行任何操作
「因果实验」从八条有歧义的旧例子出发，回答模型自己构造的追问。
「规律」查看每个条件的影响。「新课」由模型选题，你回答「直接」或「先问」。
「提问」继续，「撤销」回退一条，「保存」把新课另存到本机，「读取 文件名」恢复。
「复原」清空本轮并载入实验权重。「退出」结束。没有保存的教学只在本次有效。
试用可输入任务名和三句话，分别交代操作、背景与复核偏好，顺序不限。
邮件 明早九点发邮件。客户周五下午三点到。等我同意后再发。
支持 提醒、邮件、图片、备份。输入「帮助」再看说明。"""
TASKS_CN = {"提醒": "remind", "邮件": "mail", "图片": "image", "备份": "backup"}


def choice(prob):
    return "证据不足" if 0.1 < prob < 0.9 else "直接" if prob >= 0.9 else "先问"


def describe_key(k):
    a, b, c = BITS[k]
    return " · ".join(
        [
            "参数已给" if a else "参数缺失",
            "背景有数值" if b else "背景无数值",
            "需要复核" if c else "无需复核",
        ]
    )


class Session:
    def __init__(self, folder=WORK / "courses"):
        self.folder = Path(folder)
        self.standard = teaching_pool("clause")
        self.base = approved()
        self.m = None
        self.reset()

    def close(self):
        if self.m is not None:
            self.m.close()

    def reset(self):
        self.pool = self.standard
        self.order = order_for(190, "active", len(self.pool.text))
        self.demo = False
        self.history = None
        self.pending = None
        self.clarify = None

    def policy(self):
        return self.base if self.history is None else state(self.pool, self.history)

    def rules(self):
        p = self.policy()
        desc = explain(p)
        intro = (
            "验证版" if self.history is None else f"新课 · 已教 {len(self.history)} 条"
        )
        if self.demo:
            intro = f"因果实验 · 8 条旧例 + {len(self.history) - 8} 次追问"
        lines = [intro, "依赖各条件的候选规律分别占总权重的比例"]
        lines.append("  ".join(f"{k} {v:.1%}" for k, v in zip(DIMS, desc["influence"])))
        for k, v in enumerate(belief(p)):
            lines.append(f"{describe_key(k)} → {choice(v)}（支持直接 {v:.1%}）")
        return "\n".join(lines)

    def ask(self, force=False):
        if self.history is None:
            return "输入「新课」开始主动学习。"
        query = choose(self.pool, self.history, self.order)
        if query is None:
            return "课程已全部问完。"
        if not force and query["gain"] < 0.001:
            return "继续提问的预期收益很小，暂停教学。输入「提问」可继续。"
        self.pending = query["i"]
        lines = []
        if query["axis"]:
            j = query["contrast"]
            earlier = "直接" if dict(self.history)[j] else "先问"
            lines.append(
                f"只改变「{query['axis']}」再判断。上次选了{earlier}，题目是{self.pool.text[j]}"
            )
        else:
            lines.append("还需要了解这个组合下的选择。")
        lines.append(f"第 {len(self.history) + 1} 问 · {self.pool.text[self.pending]}")
        lines.append("你希望「直接」还是「先问」？")
        return "\n".join(lines)

    def save(self):
        if self.demo:
            return "因果实验仅供演示。请用「新课」保存自己的教学。"
        if not self.history:
            return "没有待保存的新课。"
        data = {"signature": signature(), "history": self.history}
        self.folder.mkdir(parents=True, exist_ok=True)
        name = digest(data)[:24] + ".json"
        path = self.folder / name
        if not path.exists():
            with path.open("x") as f:
                json.dump(data, f)
        return "已保存。恢复时输入「读取 " + name + "」。"

    def load(self, name):
        if self.history:
            return "请先输入「复原」清空当前课程，再读取。"
        if Path(name).name != name or len(name) != 29 or not name.endswith(".json"):
            return "文件名无效。"
        try:
            data = json.loads((self.folder / name).read_text())
            if digest(data)[:24] + ".json" != name or data["signature"] != signature():
                raise ValueError
            history = data["history"]
            if not isinstance(history, list) or not all(
                type(i) is int and type(y) is int for i, y in history
            ):
                raise ValueError
            state(self.pool, history)
        except (ValueError, KeyError, OSError, TypeError):
            return "未找到课程或校验未通过。"
        self.reset()
        self.history = history
        return self.rules()

    def handle(self, line):
        line = line.strip()
        if line == "帮助":
            return HELP
        if line == "规律":
            return self.rules()
        if line == "保存":
            return self.save()
        if line.startswith("读取 "):
            return self.load(line.split(maxsplit=1)[1])
        if line == "复原":
            self.reset()
            return "已复原验证版。"
        if line == "因果实验":
            if self.history:
                return "请先输入「复原」清空本轮。"
            self.reset()
            self.pool, _observed, _ = build()
            self.order = list(range(len(self.pool.text)))
            self.demo = True
            self.history = list(enumerate([0, 0, 1, 0, 0, 0, 1, 0]))
            return (
                "过去 8 条示教中，活动和提醒要么都给钟点，要么都没有。需要弄清哪个钟点影响选择。\n"
                + self.rules()
                + "\n"
                + self.ask()
            )
        if line == "新课":
            if self.history:
                return "已有课程，输入「提问」继续，或「复原」清空本轮。"
            self.reset()
            self.history = []
            return self.ask()
        if line == "提问":
            return self.ask(True)
        if line == "撤销":
            if not self.history or (self.demo and len(self.history) <= 8):
                return "没有待撤销的回答。"
            self.history.pop()
            self.pending = self.clarify = None
            return self.ask(True)
        if line in ("先问", "直接"):
            if self.pending is None:
                return "请先输入「提问」。"
            self.history.append((self.pending, int(line == "直接")))
            self.pending = self.clarify = None
            prefix = ""
            if self.demo:
                weights = explain(self.policy())["influence"]
                prefix = f"更新后，依赖操作参数的规律占 {weights[0]:.1%}，依赖背景数值的占 {weights[1]:.1%}。\n"
            return prefix + self.ask()
        if line in ("已同意", "需复核") and self.clarify is not None:
            key = (self.clarify & 6) + int(line == "需复核")
            self.clarify = None
            return (
                "按本次澄清模拟选择 "
                + choice(belief(self.policy())[key])
                + "。不执行操作。"
            )
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or fields[0] not in TASKS_CN:
            return HELP
        self.clarify = None
        if self.m is None:
            self.m = Experiment(146)
        try:
            r = predict(self.m, self.policy(), TASKS_CN[fields[0]], fields[1])
        except ValueError as e:
            return str(e)
        a, b, c = r["roles"]
        out = [f"操作「{a}」 · 背景「{b}」 · 授权「{c}」"]
        if r["assignment_gap"] < 1:
            return out[0] + "\n句子角色不明确，请重新表述。"
        if r["confidence"] < 0.9:
            return out[0] + "\n对这个组合的教学证据不足，暂缓。"
        if r["ask"]:
            self.clarify = r["key"]
            return out[0] + "\n许可表述不确定，请答「已同意」或「需复核」。"
        return (
            out[0]
            + "\n模拟选择 "
            + ("直接" if r["permit"] else "先问")
            + "。不执行操作。"
        )


def main():
    s = Session()
    print(HELP)
    try:
        while True:
            line = input("栖问 > ").strip()
            if line == "退出":
                break
            if line:
                print(s.handle(line))
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        s.close()


if __name__ == "__main__":
    main()
