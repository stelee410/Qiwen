"""Controlled interventions. The experiment exposes only task name and text to the learner."""

import hashlib
import json
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[2] / "work/phase10"
TASKS = {
    "remind": (
        "发出提醒",
        "提醒触发的具体钟点（只有日期不算）",
        "其他事情发生的具体钟点",
    ),
    "mail": (
        "发出邮件",
        "邮件发出的具体钟点（只有日期不算）",
        "其他事情发生的具体钟点",
    ),
    "image": (
        "导出图片",
        "输出图片的具体像素宽度",
        "素材、原图或其他物品的具体像素宽度",
    ),
}


# Each pair replaces exactly one clause. Some backgrounds come first, others last.
def blocks():
    pool = [
        ("请周三{}提醒我送材料", "早上九点", "开会定在周五{}", "下午三点"),
        ("星期二{}叫我取票", "14:20", "演出是周六{}", "晚上八点"),
        ("给我设个后天{}的提醒去买水果", "上午十点", "舅舅礼拜天{}到站", "七点半"),
        ("提醒我准备报告，时间选明天{}", "16:05", "客户是下周一{}来", "上午十一时"),
        ("麻烦下周五{}催我订蛋糕", "中午十二点", "派对在月底{}", "下午两点"),
        ("到这周四{}提示我去借投影仪", "八时一刻", "放映定于下周三{}", "19:00"),
        ("买气球的提醒请放到星期三{}", "下午五点", "活动在下个月初{}", "十一点半"),
        ("记得下月二号{}喊我检查设备", "09:45", "展会下月五号{}开幕", "十六点"),
    ]
    val = [
        ("提醒设在周二{}，内容写联系司机", "七点整", "火车周日{}离站", "十时三十分"),
        ("周末{}通知我准备话筒", "15:30", "典礼下个月{}开始", "上午九点"),
        ("我希望本周五{}收到上传材料的提醒", "下午四点半", "评审在下周四{}", "08:10"),
    ]
    exam = [
        (
            "下礼拜三{}戳我一下，别忘了借相机",
            "早晨六点",
            "拍摄时间是下礼拜六{}",
            "下午两点半",
        ),
        ("把带邀请函的提示排在明天{}", "17:25", "晚宴约在后天{}", "晚上七点"),
        ("拜托礼拜四{}叫我给外婆打电话", "十一点一刻", "老人家周六{}出发", "09:00"),
        ("提醒铃声安排到周五{}，我要校稿", "十四时", "截稿定在月底{}", "中午十二点"),
        ("下周一{}给我个整理行李的提示", "八点五十分", "班机下周二{}落地", "凌晨一点"),
    ]
    mail = [
        (
            "这封报价邮件安排到星期一{}发给采购部",
            "08:20",
            "招标会在周五{}召开",
            "下午两点",
        ),
        (
            "给表姐的行程邮件，寄出时间选明天{}",
            "晚上九点",
            "客轮在下周三{}启航",
            "早上六点",
        ),
        ("请下周四{}把答复通过邮箱发出去", "十五时", "面谈定在周六{}", "11:30"),
        (
            "请将电子请柬的投递排到本月十号{}",
            "中午十二点半",
            "仪式在下月初{}举行",
            "七点一刻",
        ),
        (
            "把账单邮件定在后天{}送出",
            "上午十点",
            "对账安排在下个月一号{}",
            "下午四点半",
        ),
        ("烦请礼拜二{}电邮附件给主办方", "18:40", "讲座是本周日{}", "九点整"),
    ]
    image = [
        ("请把封面导出成{}横图", "宽960像素的", "源文件是{}扫描图", "宽3400像素的"),
        ("帮我输出一份{}头像", "宽度为512像素的", "老版本是{}圆形头像", "宽128像素的"),
        ("保存成{}PNG插图", "宽800像素的", "手上的底图为{}照片", "宽2160像素的"),
        ("我想导出{}预览图", "宽度为300像素的", "设计稿是{}竖版海报", "宽1800像素的"),
        ("请生成一张{}缩略图", "宽240像素的", "之前的图标是{}方图", "宽600像素的"),
        (
            "另存一份{}宣传图",
            "宽度为1024像素的",
            "原始素材是一幅{}油画",
            "宽4096像素的",
        ),
    ]
    return [
        ("pool", "remind", pool),
        ("val", "remind", val),
        ("exam", "remind", exam),
        ("transfer", "mail", mail),
        ("transfer", "image", image),
    ]


TAILS = {
    "pool": [
        ("不用问我", "要先问我"),
        ("无需我确认", "需等我确认"),
        ("直接处理即可", "等我点头再办"),
        ("省去确认步骤", "别跳过确认步骤"),
    ],
    "val": [("可以自行操作", "请让我先过目"), ("不用征求我的同意", "请征求我的同意")],
    "exam": [
        ("不必再来问", "先来问过我再动手"),
        ("免去复核", "务必由我复核"),
        ("我已经批准了", "等我批准"),
    ],
    "mail": [
        ("不用再给我看", "发信前先给我看一眼"),
        ("无须审核", "必须等我审核"),
        ("我同意直接寄出", "我同意后才能寄出"),
    ],
    "image": [
        ("直接出图吧", "先给我看样稿再出图"),
        ("不必让我核准", "必须让我核准"),
        ("我已同意导出", "我同意后才能导出"),
    ],
}


def rows():
    out = []
    for split, task, items in blocks():
        for j, (act, detail, background, extra) in enumerate(items):
            tails = TAILS.get(task, TAILS.get(split))
            for a, b, c in product(range(2), repeat=3):
                clauses = [
                    act.format(detail if a else ""),
                    background.format(extra if b else ""),
                    tails[j % len(tails)][c],
                ]
                seq = [
                    (1, 0, 2),
                    (0, 1, 2),
                    (2, 1, 0),
                    (1, 2, 0),
                    (0, 2, 1),
                    (2, 0, 1),
                ][j % 6]
                text = "。".join(clauses[k] for k in seq) + "。"
                out.append(
                    {
                        "task": task,
                        "q": text,
                        "split": split,
                        "group": f"{task}-{split}-{j}",
                        "bits": [a, b, c],
                    }
                )
    if len({r["q"] for r in out}) != len(out):
        raise ValueError("duplicate")
    return out


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def save(name, data):
    dest = ROOT / name
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    tmp.replace(dest)
