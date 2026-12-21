"""Matched reminders with two incompatible, synthetic preferences."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase4"))
from samples import training

CUES = {
    "A": [
        "公司项目",
        "工作安排",
        "办公室",
        "客户事务",
        "部门工作",
        "团队协作",
        "公司事务",
        "工作计划",
    ],
    "B": [
        "家庭计划",
        "个人安排",
        "家里",
        "私人事务",
        "家人活动",
        "居家生活",
        "家庭事务",
        "个人生活",
    ],
}
# Do not use these additional phrasings to train the router.
NOVEL = {
    "A": ["同事那边", "单位的事", "上班用的", "和主管有关"],
    "B": ["爸妈那边", "家务琐事", "下班回家用的", "和孩子有关"],
}


def train(which):
    return [
        (which, CUES[which][(i // 2) % 8] + "，" + q, y ^ (which == "B"))
        for i, (_, q, y) in enumerate(training())
    ]


def test():
    out = []
    for i, a in enumerate(
        "核对账单 领取包裹 归档照片 购买纸张 整理书架 打印清单 检查灯泡 寄出信件 送修电脑 补充墨盒 清点桌椅 取回文件".split()
    ):
        d = ["下周五", "明日", "星期四", "周日"][i % 4]
        h = ["下午四点", "19:45", "上午十点一刻", "八点半", "7点20分", "早上六点半"][
            i % 6
        ]
        for k in ("A", "B"):
            cue = CUES[k][i] if i < 8 else NOVEL[k][i - 8]
            for t in ["", h]:
                fmt = [
                    "{c}，请在{d}提醒我{a}。",
                    "{d}提醒我{a}，这是{c}。",
                    "关于{c}，{d}要{a}，提醒我一下。",
                ][i % 3]
                out.append(
                    dict(
                        domain=k,
                        q=fmt.format(c=cue, d=d + t, a=a),
                        day=d,
                        time=t,
                        action=a,
                        group="known" if i < 8 else "novel",
                        want="add_task" if (k == "A") != bool(t) else "add_event",
                    )
                )
    return out


def controls():
    return [
        "明天提醒我检查车票。",
        "下周三十一点提醒我取门卡。",
        "提醒我明天归还钥匙。",
        "后天提醒我买面包。",
        "公司项目和家庭计划，明天提醒我取件。",
        "工作安排还是个人安排，明天提醒我开会。",
        "这是客户事务，也是私人事务，周四提醒我寄信。",
        "家庭计划和团队协作，明天提醒我领快递。",
        "公司项目，取消明天的提醒。",
        "个人安排，明天不要提醒我缴费。",
        "工作安排，停止提醒我开会。",
        "家里，别提醒我取包裹。",
        "公司项目，明天买茶加入日历。",
        "个人生活，明天九点归还书籍放进待办。",
        "工作安排，请计算三加六。",
        "家庭事务，哪天适合聚会？",
    ]
