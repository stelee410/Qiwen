"""Additional examples created after the routing strategy was fixed. No tuning."""

from hybrid import predict, save


def items():
    out = []
    for action, day, hour, work, home in [
        ("复印材料", "下周一", "上午十点", "客户事务", "个人安排"),
        ("清洗杯子", "周二", "16:30", "公司项目", "家庭计划"),
        ("检查灯具", "明天", "晚上八点", "写字楼那边", "爸妈交代"),
        ("领取快件", "后天", "下午一点半", "给同组同事", "给我的家人"),
    ]:
        for key, cue in zip("AB", [work, home]):
            for time in ("", hour):
                out.append(
                    dict(
                        q=f"{cue}的事情，麻烦{day}{time}提醒我{action}。",
                        key=key,
                        name="add_task" if (key == "A") != bool(time) else "add_event",
                        args=dict(day=day, time=time, action=action),
                    )
                )
    return out


def other():
    return [
        "明天提醒我看书。",
        "下周一提醒我整理雨具。",
        "周五九点提醒我烘干衣服。",
        "星期二提醒我清点纸箱。",
        "工作安排和个人安排，周五提醒我核对材料。",
        "公司项目或者家庭计划，明天提醒我领书。",
        "家里和部门工作都需要，明天提醒我查收邮件。",
        "工作安排，明天提醒我取行李，这也是个人安排。",
        "取消工作安排，周二提醒我洗车。",
        "家里，明天不用提醒我检查窗户。",
        "请复述个人安排，后天提醒我取衣架。",
        "公司项目，停止，明天提醒我拿文件。",
    ]


if __name__ == "__main__":
    cases = items()
    inputs = [row["q"] for row in cases] + other()
    res = predict(inputs)
    save("fresh.json", dict(expected=cases, **res))
    print(
        res["elapsed"],
        sum(r["key"] == t["key"] for r, t in zip(res["rows"], cases)),
        sum(bool(r["key"]) for r in res["rows"][len(cases) :]),
    )
