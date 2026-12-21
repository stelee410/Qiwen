"""A controlled change in one learned preference. The reference path never changes."""

from pathlib import Path

import numpy as np

from common_night import get, save, sha, stamp

CASES = [
    (
        "照我的习惯，我想把这份资料留下来长期备用吗",
        [
            ("茶园访谈", "从录音机直接取出的未整理对话", "删节重排成的播客"),
            ("芦苇荡照片", "按快门后储存卡里的那张原片", "修掉电线杆并重新调色的成片"),
            (
                "花纹摹本",
                "出土时研究员描下的第一份线稿",
                "依据对称规律补齐缺角的展览版",
            ),
            (
                "山洞回声",
                "洞内当场录到的声音，保留环境噪声",
                "剪接并混入配乐的演示音轨",
            ),
        ],
    ),
    (
        "依照我的日程偏好，早起后头一段时间该用来做它吗",
        [
            (
                "考察路线",
                "一个人比较地形图，仔细推演可行线路",
                "开电话会议和几位向导商量行程",
            ),
            ("研讨会", "关上门独立构思开幕报告的论证结构", "召集发言人讨论上台顺序"),
            (
                "翻译长诗",
                "独自琢磨原文韵律与意象之间的关系",
                "向多人征集朗读意见，逐个通话",
            ),
            (
                "剧院声场",
                "安静地推导反射路径和座位的关系",
                "与剧团经理和售票员当面协调",
            ),
        ],
    ),
    (
        "按我的习惯，这项工作属于我愿意亲手做的环节吗",
        [
            ("邮票展", "决定用什么故事把展品串起来", "对照清单逐个打印标签"),
            ("动画短片", "创造能体现主人公性格的走路姿势", "按已有顺序批量重命名图层"),
            ("民谣演出", "构思能引起共鸣的独特开场", "按统一格式填写每个座位的编号"),
            ("咖啡包装", "选择传达山野气息的图案风格", "按既定模板复制每种规格的条码"),
        ],
    ),
    (
        "依我的习惯，这条通知需要马上打断我来处理吗",
        [
            (
                "课程报名",
                "学生无法提交申请，只有我能打开入口",
                "报名已经结束，统计表发给我存档",
            ),
            (
                "小剧场",
                "演员在门外等着我发门锁口令才能进去",
                "演出结束，剧务发来当天的谢幕照片",
            ),
            (
                "校园海报",
                "打印员在等我确认纸张才能开印",
                "已经全部贴好，发来各处张贴记录",
            ),
            (
                "物资交接",
                "同事被拦在库房，只差我签收才可离开",
                "物资已确认送达，附送货单副本备查",
            ),
        ],
    ),
]
SEEDS = (711, 912)
BRANCHES = ("same", "flip0", "flip1", "flip2", "flip3")


def panel():
    q = get("../phase13/items.json")["train"]
    direct = [next(v["question"] for v in q if v["group"] == g) for g in range(4)]
    return {
        k: [
            {
                "q": title + "。" + text + "。",
                "question": direct[g] if k == "same" else alt,
                "group": g,
                "y": y,
            }
            for g, (alt, rows) in enumerate(CASES)
            for title, a, b in rows
            for y, text in ((1, a), (0, b))
        ]
        for k in ("same", "paraphrase")
    }


def order(seed):
    rng = np.random.default_rng(seed)
    ids = np.stack([rng.permutation(250) + 250 * g for g in range(4)], axis=1)
    # Each successive block of four contains every course exactly once.
    return [int(i) for block in ids for i in block[rng.permutation(4)]]


def schedule():
    return [(s, "same", j) for s in SEEDS for j in range(1, 6)] + [
        (s, b, j) for s in SEEDS for b in BRANCHES for j in range(6, 11)
    ]


def parent(seed, branch, stage):
    if stage == 1:
        return None
    return f"drift-{seed}-{'same' if stage == 6 else branch}-{stage - 1:02}.json"


def freeze():
    def put(name, obj):
        if not Path(name).exists():
            save(name, obj)
        assert get(name) == obj

    put("drift_panel.json", panel())
    data = get("stream.json")
    sources = {}
    for seed in SEEDS:
        seq = order(seed)
        for j in range(1, 11):
            name = f"driftinput-{seed}-{j:02}.json"
            put(
                name,
                [
                    {"id": i, "inverse": False, "rows": data[2 * i : 2 * i + 2]}
                    for i in seq[(j - 1) * 100 : j * 100]
                ],
            )
            sources[name] = sha(name)
    if not Path("drift_plan.json").exists():
        save(
            "drift_plan.json",
            {
                "time": stamp(),
                "schedule": schedule(),
                "inputs": sources,
                "panel": sha("drift_panel.json"),
                "old": sha("../phase13/items.json"),
                "update": sha("incremental.py"),
                "params": sha("online_plan.json"),
                "stream": sha("stream.json"),
                "protocol": "35B, 1000 live two-example updates per trajectory, shuffled four-course blocks. Shared first 500, then one unchanged control and four separate continuations. Each continuation differs only in the target labels of a single course. Each stage loads only a 512 KiB delta after a cold start. No replay, checkpoint selection, retrieval or test-directed updates. Two predetermined orders, fixed direct prompts during teaching. Both test variants use the same 32 new facts, separate 48 old tasks.",
                "criterion": "At 1000 compare each intervention to its paired unchanged path scored against the new target. Require positive mean target gain for both prompt styles, more matched pairs fully correct on paraphrases, and less than 5% of formerly correct decisions lost on unaffected courses and the old tasks (separately). Also report unchanged path against factory and 500 rounds. Repeat orders do not expand the number of unique questions.",
            },
        )


if __name__ == "__main__":
    freeze()
