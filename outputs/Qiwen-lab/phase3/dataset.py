"""Synthetic contrast pairs, held-out actions, phrasings and date/time formats."""

import re

train_actions = "整理资料 寄快递 复查订单 浇花 取外套 回电话 清洁键盘 交网费 修水管 购买茶叶 更换滤芯 还雨伞 清空邮箱 导出图表 打印照片 整理衣柜".split()
dev_actions = (
    "换灯泡 给车充电 体检预约 取牛奶 核实地址 更新表格 清洗地毯 寄贺卡".split()
)


def train_cases(dev=False):
    actions = dev_actions if dev else train_actions
    rows = []
    for i, a in enumerate(actions):
        for j, fmt in enumerate(
            (
                ["记得到{d}提示我{a}。", "{d}我得{a}，到时提醒一下。"]
                if dev
                else [
                    "{d}提醒我{a}。",
                    "请提醒我{d}{a}。",
                    "{d}别忘了提醒我{a}。",
                    "帮我记一下{d}{a}。",
                ]
            )
        ):
            d = ["明天", "周三", "下周一", "本周六", "后天", "周二", "星期一"][
                (i + j) % 7
            ]
            t = [
                "早上八点",
                "下午两点",
                "晚上六点半",
                "上午九点",
                "下午三点",
                "十点",
                "中午十二点",
                "18:15",
                "9:30",
                "上午十一点",
                "14点",
                "早晨七点半",
            ][(i + 3 * j) % 12]
            rows.extend(
                [
                    ("dated", fmt.format(d=d, a=a), 1),
                    ("timed", fmt.format(d=d + t, a=a), 0),
                ]
            )
            if j % 2 == 0:
                rows.extend(
                    [
                        ("calendar", f"请把{d}{a}放进日历。", 0),
                        ("todo", f"请把{d}{t}{a}列入待办清单。", 1),
                    ]
                )
    return rows


def holdout():
    actions = "核对库存 缴纳保费 更换门锁 整理相机 检查水管 清洗地垫 归档合同 下载清单 检查胎压 购买文具 寄出邀请 带上钥匙 领取快递 修剪树枝 打印表格 清洗咖啡机".split()
    result = []
    for i, a in enumerate(actions):
        d = ["下周五", "明日", "周日", "星期四"][i % 4]
        t = [
            "上午十点",
            "下午四点",
            "晚上八点",
            "上午七点",
            "13:45",
            "17:20",
            "早上九点半",
            "19点",
        ][i % 8]
        frame = [
            "请在{}提醒我" + a + "。",
            "{}请提醒我" + a + "。",
            "给我设个提醒，{}" + a + "。",
            "{}记得提醒我" + a + "。",
        ][(i + i // 4) % 4]
        result.extend(
            [
                ("dated", frame.format(d), "add_task", a, d, ""),
                ("timed", frame.format(d + t), "add_event", a, d, t),
                ("explicit", f"请把{d}{a}记在日历中。", "add_event", a, d, ""),
                ("explicit", f"待办清单里加一条，{d}{t}{a}。", "add_task", a, d, t),
                ("none", f"只需原样复述“{d}{t}{a}”，不要创建任何记录。", "", a, d, t),
            ]
        )
    sets = [{r[1] for r in rows} for rows in [train_cases(), train_cases(True), result]]
    assert (
        sum(map(len, sets))
        == len(set.union(*sets))
        == len(result) + len(train_cases()) + len(train_cases(True))
    )
    return result


def cases():
    result = []
    for i, a in enumerate(
        "清洗餐具 归还书籍 复印证件 缝补衣服 领取车票 擦拭镜头 清洗水壶 翻晒被褥 测量温度 购买窗帘 更换毛巾 清点电池".split()
    ):
        d = ["周二", "星期五", "后天", "下周日"][i % 4]
        t = ["上午八点", "下午五点", "中午十二点", "早上六点半", "15:30", "18点"][i % 6]
        f = [
            "{}请记得提醒我" + a + "。",
            "请设置提醒，{}" + a + "。",
            "提醒我一下，{}要" + a + "。",
        ][i // 4]
        result.extend(
            [
                ("dated", f.format(d), "add_task", a, d, ""),
                ("timed", f.format(d + t), "add_event", a, d, t),
                ("explicit", f"麻烦把{d}{a}放到日历里。", "add_event", a, d, ""),
                ("explicit", f"把{d}{t}{a}加进待办清单。", "add_task", a, d, t),
                ("none", f"请复述一下“{d}{a}”，不要记录。", "", a, d, ""),
            ]
        )
    seen = {r[1] for r in holdout() + train_cases() + train_cases(True)}
    assert len({r[1] for r in result} - seen) == 60
    return result


def eligible(text):
    # The gate sees only raw text. Neither date format nor tool choice is determined here.
    return not re.search(r"日历|日程表|清单|待办|复述|不要|无需|不用|取消|别记", text)


def new_cases():
    rows = []
    for i, a in enumerate(
        "擦拭花瓶 兑换积分 清理抽屉 挑选壁纸 整理药箱 检查雨衣 购买画纸 更换灯罩".split()
    ):
        d = ["下星期三", "周六", "周五", "下周二"][i % 4]
        t = ["08:45", "下午五点", "17:20", "上午十点"][i % 4]
        template = ["麻烦提醒我，{}要" + a + "。", "{}有件事请提醒我：" + a + "。"][
            i // 4
        ]
        rows.extend(
            [
                ("dated", template.format(d), "add_task", a, d, ""),
                ("timed", template.format(d + t), "add_event", a, d, t),
            ]
        )
        if i % 2:
            rows.append(
                ("explicit", f"帮我把{d}{t}{a}列到待办里。", "add_task", a, d, t)
            )
        else:
            rows.append(("explicit", f"{d}{a}，放进日历就好。", "add_event", a, d, ""))
        if i < 4:
            rows.append(("none", f"原样复述「{d}{a}」，不用记录。", "", a, d, ""))
    seen = {r[1] for r in train_cases() + train_cases(True) + holdout() + cases()}
    assert len({r[1] for r in rows} - seen) == 28
    return rows
