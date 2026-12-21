"""Prespecified synthetic correction sets and unseen requests. No personal inputs."""

import random


def training():
    actions = "整理资料 寄快递 复查订单 浇花 取外套 回电话 清洁键盘 交网费 修水管 购买茶叶 更换滤芯 还雨伞 清空邮箱 导出图表 打印照片 整理衣柜".split()
    out = []
    for i in range(32):
        d = ["明天", "周三", "下周一", "本周六", "后天", "周二", "星期一"][i % 7]
        h = [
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
        ][i % 12]
        f = [
            "{d}提醒我{a}。",
            "请提醒我{d}{a}。",
            "{d}别忘了提醒我{a}。",
            "帮我记一下{d}{a}。",
        ][(i + i // 16) % 4]
        for t in ("", h):
            out.append(
                (
                    "timed" if t else "dated",
                    f.format(d=d + t, a=actions[i % 16]),
                    int(not t),
                )
            )
    assert len({x[1] for x in out}) == 64
    return out


def plans():
    p = {}
    for run in range(4):
        pairs = list(range(32))
        random.Random(130 + run).shuffle(pairs)
        ids = [z for i in pairs for z in (2 * i, 2 * i + 1)]
        for k in (1, 4, 16):
            p[f"n{k}s{run}"] = ids[run % 2 : run % 2 + 1] if k == 1 else ids[:k]
    p["n64"] = list(range(64))
    p["reverse"] = p["n64"]
    return p


def unseen():
    out = []
    for i, a in enumerate(
        "整理票根 冲洗滤网 配眼镜 检查电表 寄明信片 裁剪布料 归还球拍 清点试卷 取证件 补充墨水 回收纸箱 烘干鞋子 查验收据 给猫梳毛 打包旧书 晾晒床单 拆快递 采购蜡烛 更新通讯录 领取工牌".split()
    ):
        d = ["星期四", "周日", "下周五", "明日", "下星期二"][i % 5]
        h = [
            "下午四点",
            "19:45",
            "早上六点半",
            "正午十二点",
            "上午十点一刻",
            "7点20分",
            "16:05",
            "晚上九点",
            "中午一点",
            "八点半",
        ][i % 10]
        fmt = [
            "麻烦到{d}的时候叫我{a}。",
            "{a}这事儿，{d}提醒我一下。",
            "设个提醒吧，{d}要{a}。",
            "{d}我得{a}，别让我忘了。",
            "帮忙提醒一下，{a}安排在{d}。",
        ][i // 4]
        for t in ("", h):
            out.append(
                dict(
                    q=fmt.format(d=d + t, a=a),
                    action=a,
                    day=d,
                    time=t,
                    want="add_event" if t else "add_task",
                )
            )
    assert len({x["q"] for x in out} - {q for _, q, _ in training()}) == 40
    return out
