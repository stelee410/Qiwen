"""Matched synthetic reminders. Never feed a domain or a label into the prompt."""

from lesson import dataset


def group(split, actions, pairs, templates):
    out = []
    for i, action in enumerate(actions.split()):
        for domain, cue in zip("AB", pairs[i % len(pairs)]):
            for timed in (False, True):
                t = (
                    ["六点四十", "下午四点半", "09:10", "中午十二点半", "17时整"][i % 5]
                    if timed
                    else ""
                )
                day = ["周四", "下个月一号", "礼拜天", "后天", "下周二", "周五"][i % 6]
                q = templates[i % len(templates)].format(c=cue, d=day + t, a=action)
                out.append(
                    {
                        "split": split,
                        "q": q,
                        "domain": domain,
                        "want": "add_task" if (domain == "A") != timed else "add_event",
                    }
                )
    return out


def cases():
    # lesson imports the legacy context definitions before restoring sys.path.
    from contexts import CUES

    rows = group(
        "feedback",
        "拿回押金 检查插座 寄回样书 拿维修单 预约保洁 取回相机 订水果 续借图书 核对尺寸 上交回执 去换零钱 整理抽屉 购买灯具 归还充电器 找收据 打印清单 领取纪念品 寄贺卡 取回包裹 采购水杯 收拾杂物 填表 换锁芯 取展板",
        [
            ("部门要用", "爸妈要用"),
            ("给客户办事", "给家里办事"),
            ("为了交付项目", "为了家庭聚会"),
            ("同组的人托我", "亲戚托我"),
            ("办公室那边", "住的地方"),
            ("工作上要处理", "自己私下要处理"),
            ("主管让我办", "孩子让我办"),
            ("公司需要", "家人需要"),
        ],
        [
            "{c}，等到{d}叫我去{a}。",
            "{d}别让我忘了{a}，{c}。",
            "帮我记着{a}，{d}催我，{c}。",
            "{c}，{a}这事请{d}提醒一下。",
            "这事{c}，到{d}提醒我{a}。",
        ],
    )
    rows += group(
        "old_val",
        "调试投影仪 取走雨衣 装订手册 领取钥匙 预订车票 拿回水壶 打包书籍 保养自行车",
        list(zip(CUES["A"], CUES["B"])),
        ["{c}，请在{d}提醒我{a}。", "{d}提醒我{a}，这是{c}。"],
    )
    rows += group(
        "new_val",
        "找回名片 维修椅子 预约参观 核实邮编 询问进度 领取证明 裁剪照片 清洗地垫",
        [
            ("同部门拜托的", "我爸拜托的"),
            ("为了开会", "为了家宴"),
            ("领导吩咐的", "自家的安排"),
            ("给项目方用", "给家人用"),
        ],
        [
            "到了{d}喊我去{a}，{c}。",
            "{c}，麻烦记下{d}需要{a}。",
            "{a}得在{d}，记得通知我，{c}。",
        ],
    )
    rows += [
        {"split": "old_exam", "q": r["q"], "domain": r["domain"], "want": r["want"]}
        for r in dataset()[128:]
    ]
    rows += group(
        "new_exam",
        "核实订单号 重置闹钟 购买胶带 寄送样品 续费会员 清点库存 摆放花瓶 预约送货 取眼镜 检查窗户 领取耳机 清空回收箱 购买挂钩 更换地毯 去取快照 归还音箱",
        [
            ("给合作单位的", "给我妈的"),
            ("上班时的安排", "周末家务"),
            ("经理布置的", "我爱人交代的"),
            ("我们部门的需求", "小孩的需求"),
            ("为了跟进客户", "为了操持家事"),
            ("项目组的安排", "我们家的安排"),
            ("帮同事处理", "帮亲人处理"),
            ("公司内部用", "放自家用"),
        ],
        [
            "{c}，给我留个提醒吧，{d}该{a}了。",
            "把{a}排到{d}，到时候叫我，{c}。",
            "别漏了{d}要{a}这件事，{c}，提醒下我。",
            "{d}我得去{a}，{c}，记得到点喊我。",
        ],
    )
    assert len(rows) == len({r["q"] for r in rows}) == 304
    assert not {r["q"] for r in rows if r["split"] != "old_exam"} & {
        r["q"] for r in dataset()
    }
    return rows
