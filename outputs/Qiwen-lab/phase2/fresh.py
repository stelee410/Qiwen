"""Second unseen set, frozen before training the next adapter."""

from cases import build, words


def fresh():
    tasks = words(
        "提交周报 更新名册 帮家人买药 擦玻璃 检修音响 领取发票 拿眼镜 取回证件 更换枕套 清洗茶具 给同事回信 补充猫粮 打扫阳台 装订材料 请人修锁 更换雨刷 去花市 缴纳房租 检查水表 发出请柬"
    )
    days = words("明日 下星期二 本周六 后天 下周日 星期四 周五 星期一 下周三 礼拜天")
    clocks = words("下午五点 晚上七点半 上午十点 早晨六点 中午十二点")
    frames = [
        "请在{d}叫我记得{a}。",
        "{d}别忘记提醒我去{a}。",
        "我想{d}{a}，到时提示一下。",
        "给我设个提醒吧，{d}{a}。",
        "{a}，日期定在{d}，记得到时提醒我。",
    ]
    out = []
    for j, frame in enumerate(frames):
        for i, t in enumerate(tasks):
            d = days[(i + j) % 10]
            h = clocks[(i + 2 * j) % 5]
            out.append(("dated", frame.format(d=d, a=t), 1))
            if (i + j) % 2 == 0:
                out.append(("timed", frame.format(d=d + h, a=t), 0))
            elif (i + j) % 4 == 1:
                out.append(("force_todo", f"{d}{h}{t}请列在待办清单里。", 1))
            else:
                out.append(("force_calendar", f"我的日历里请加上{d}{t}。", 0))
    seen = {q for s in ("train", "dev", "test") for _, q, _ in build(s)}
    assert len({q for g, q, y in out} - seen) == len(out) == 200
    return out
