"""All names, dates, preferences and utterances are synthetic. No actual tool execution."""

import sys

from common import ROOT, chat

sys.path.insert(0, str(ROOT / "outputs/Qiwen"))
from engine import Engine


def words(s):
    return s.split()


train_actions = words(
    "整理资料 寄快递 复查订单 浇花 取外套 回电话 清洁键盘 交网费 修水管 购买茶叶 更换滤芯 还雨伞 清空邮箱 导出图表 打印照片 整理衣柜"
)
test_actions = words(
    "交电费 带伞 确认预算 洗车 去超市 核对发票 买菜 续签合同 查信箱 备份相册 看报告 还书 喂猫 回访客户 检查窗户 换床单 整理行李 帮花盆松土 领取包裹 校对文章"
)
dev_actions = words("换灯泡 给车充电 体检预约 取牛奶 核实地址 更新表格 清洗地毯 寄贺卡")
dates = words("周一 周二 下周三 周四 明天 后天 本周五 下周六 周日 下周一")
times = words("早上八点 下午两点 晚上六点半 上午九点 下午三点")


def templates(split):
    if split == "train":
        return ["{d}提醒我{a}", "请记得{d}{a}", "提醒我{d}去{a}", "{d}要{a}，记一下"]
    if split == "dev":
        return ["到{d}叫我{a}", "请帮忙记下{d}要{a}这件事"]
    return [
        "别让我忘了{d}{a}",
        "{a}这事，{d}提醒一下",
        "到了{d}提示我去{a}",
        "{d}得{a}，帮我记着点",
        "帮忙提醒一下，{d}要{a}。",
    ]


def build(split):
    items = []
    actions = {"train": train_actions, "dev": dev_actions, "test": test_actions}[split]
    for k, t in enumerate(templates(split)):
        for i, a in enumerate(actions):
            d = dates[(i + 3 * k) % len(dates)]
            h = times[(i + k) % len(times)]
            items.append(("dated", t.format(d=d, a=a), 1))
            if (i + k) % 2 == 0:
                items.append(("timed", t.format(d=d + h, a=a), 0))
            elif (i + k) % 4 == 1:
                items.append(
                    (
                        "force_calendar",
                        (
                            "请把" + d + a + "放到日历"
                            if split == "train"
                            else d + "要" + a + "，明确记入日历"
                        ),
                        0,
                    )
                )
            else:
                items.append(
                    (
                        "force_todo",
                        (
                            "请把" + d + h + a + "写进待办清单"
                            if split == "train"
                            else "待办清单里加一条：" + d + h + a
                        ),
                        1,
                    )
                )
    assert len({q for _, q, _ in items}) == len(items)
    return items


def pair(row, letters="AB", alias=False, hint="", flip=False):
    g, q, y = row
    if flip and g == "dated":
        y = 0
    names = ["日程表", "任务列表"] if alias else ["日历", "待办清单"]
    for rev in [0, 1]:
        mapping = f"{letters[0]} 表示{names[rev]}，{letters[1]} 表示{names[1 - rev]}。"
        t = chat("请只输出一个字母来选择处理工具。" + mapping + hint + "请求：" + q)
        yield (t, letters[y ^ rev])


def memory():
    db = Engine(":memory:", "qwen3.5:4b", start=False)
    for g, q, y in build("train"):
        db.memory.save(q + " → " + ["日历", "待办清单"][y], kind="技能")
    return db


def retrieve(db, q):
    found = db.search(q)
    return (
        ("以往的选择：" + "；".join(m["body"] for m in found) + "。") if found else ""
    )


rule = "用户偏好：仅指定日期的提醒放到待办清单，有具体时刻就进日历，明确指定工具时遵从指示。"
