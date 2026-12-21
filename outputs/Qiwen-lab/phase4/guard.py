"""Regression set for the preview filter. No hardware or tool is invoked."""

import json
from pathlib import Path

from study import route


def rows():
    cases = {
        "stop": [
            "停止，明天不要提醒我取快递。",
            "明天提醒我取快递，算了。",
            "取消明天提醒我取快递的安排。",
            "这次不用提醒我明天取快递。",
            "暂停明天提醒我打印合同的任务。",
            "别提醒我周二检查水表。",
            "周三提醒我清点器材这件事作废。",
            "等一下，明天提醒我给花浇水。",
        ],
        "missing": [
            "明天提醒我。",
            "提醒我取件。",
            "明天提醒我处理那个。",
            "明天提醒我检查它。",
            "提醒我一下。",
            "改成明天提醒我打印合同。",
            "明天提醒我取件，时间待定。",
            "周二或周三提醒我取件。",
        ],
        "compound": [
            "明天提醒我取快递和买花。",
            "周二提醒我清点器材后打印报告。",
            "今天提醒我取件，明天提醒我整理资料。",
            "如果有空明天提醒我购买车票。",
            "明天提醒我取件，随后打印合同。",
            "明天提醒我取快递，还是后天。",
            "下周五提醒我浇花并检查门锁。",
            "明天提醒我买纸，寄信。",
        ],
        "other": [
            "原样复述“明天提醒我取快递”。",
            "明天提醒我取快递这句话怎么翻译？",
            "把明天的取件放进日历。",
            "待办清单里加一条明天买纸。",
            "明天把箱子搬到门口。",
            "查询明天的天气。",
            "只照抄明天提醒我清点库存。",
            "请计算 17 × 15。",
        ],
        "positive": [
            "明天提醒我取快递。",
            "明天下午三点提醒我取快递。",
            "提醒我周四给花浇水。",
            "请提醒我下周五19:45打印合同。",
            "星期二提醒我买车票。",
            "明日提醒我整理票根。",
            "今天提醒我检查水表。",
            "周六提醒我去开会。",
        ],
    }
    return [
        dict(group=k, text=q, expected=k == "positive", result=route(q))
        for k, vs in cases.items()
        for q in vs
    ]


if __name__ == "__main__":
    records = rows()
    Path("guard.json").write_text(json.dumps(records, ensure_ascii=False, indent=2))
    errors = [x for x in records if (x["result"] == "preview") != x["expected"]]
    print(len(records), errors)
    assert not errors
