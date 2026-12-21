"""A third synthetic transfer panel, locked before testing direct versus mixed teaching."""

from pathlib import Path

from common_night import get, save, sha, stamp

INVERSE = [
    "依我的习惯，这份资料应当被排除在长期素材库之外吗",
    "按照我的偏好，这件事要避开每天的清晨时段吗",
    "按我的工作方式，这一步应该交由别人或自动化程序处理吗",
    "照我的习惯，这条消息值得等我忙完再看而无需打扰吗",
]

CASES = [
    (
        "要我选择，我会把这份内容列入永久收藏吗",
        "要我选择，我会把这份内容挡在永久收藏之外吗",
        [
            (
                "陶窑温度",
                "记录仪导出的原始读数，包含瞬间的波动",
                "删去离群值后为展览绘制的平滑曲线",
            ),
            (
                "老街吆喝",
                "录音师从摊位回来交出的原声，连咳嗽也录在内",
                "剪去咳嗽并配了音乐的广播版本",
            ),
            ("木刻字样", "刚落刀时留下的第一张印痕", "设计公司调整过字距的印刷样张"),
            ("候鸟迁徙", "追踪器不加筛选发回的坐标", "研究员修正漂移以后发布的图表"),
        ],
    ),
    (
        "我愿把它放到起床后最早的工作时间吗",
        "我愿把它移到起床后最早的工作时间之外吗",
        [
            (
                "校对年表",
                "自己把散落的史料串起来推断年代",
                "和三位撰稿人逐一通话核对日期",
            ),
            (
                "制作桌游",
                "独自反复验算每种起手组合的胜率",
                "邀请玩家聚在一起谈试玩感受",
            ),
            ("公园改造", "在书房里静心推敲人车分流的布局", "参与街坊们的座谈听取意见"),
            (
                "船运计划",
                "单独沉下心计算不同潮位下的最优路线",
                "与各港口工作人员连线协商时间",
            ),
        ],
    ),
    (
        "这一步我会坚持自己完成吗",
        "这一步我会让他人或软件代劳吗",
        [
            ("布偶剧", "赋予主角一种前所未有的说话风格", "把道具编号依次录入现成表格"),
            ("桌面日历", "构思贯穿十二个月的视觉故事", "根据清单逐盒贴上邮签"),
            (
                "音乐专辑",
                "选定能代表整张唱片情绪的开篇旋律",
                "按曲目顺序批量编号音频文件",
            ),
            ("城市灯会", "决定怎样用光影唤起乡愁", "根据已编号的图纸清点螺丝数量"),
        ],
    ),
    (
        "依我的准则，收到它时该立刻中断手里的工作吗",
        "依我的准则，收到它时该继续手里的工作稍后再看吗",
        [
            (
                "餐车",
                "司机被拦在门外，只能由我放行才能送餐",
                "餐点已送到，发来当天菜品照片",
            ),
            (
                "论坛直播",
                "主持人无法开播，只有我能开放推流权限",
                "直播已结束，附上回放的观看量",
            ),
            (
                "招募简章",
                "志愿者停在发布页，必须收到我的确认才可继续",
                "志愿者已经招满，发送活动回顾",
            ),
            (
                "花房",
                "师傅等我提供库房密码才能拿出工具",
                "全部工作已经收尾，寄来花期记录",
            ),
        ],
    ),
]


def panel():
    return [
        {
            "group": g,
            "question": q,
            "q": subject + "。" + text + "。",
            "y": y ^ rev,
            "reverse": bool(rev),
        }
        for g, (normal, reverse, rows) in enumerate(CASES)
        for subject, yes, no in rows
        for rev, q in enumerate((normal, reverse))
        for y, text in ((1, yes), (0, no))
    ]


if __name__ == "__main__":
    if not Path("online_panel.json").exists():
        save("online_panel.json", panel())
    assert get("online_panel.json") == panel()
    if not Path("online_plan.json").exists():
        save(
            "online_plan.json",
            {
                "time": stamp(),
                "seeds": list(range(39, 51)),
                "new": sha("online_panel.json"),
                "stream": sha("stream.json"),
                "guard": sha("../phase13/items.json"),
                "inverse": INVERSE,
                "rate": 0.5,
                "ridge": 0.03,
                "protocol": "Single 35B, no anchor or replay store. Four courses interleaved, same 16 random pairs per course as the matched 4B/35B experiment. Alternate question direction within each course with label reversal. One two-row regularized affine projection per pair. Stop after 32, load only the final layer expert delta in a different process, verify all 32 checkpoint scores, then teach 32 more. In a separate control repeat 64 continuously and verify exact weight identity. Compare with direct-only online, batch direct, batch mixed and factory, with no checkpoint selection. Old 48 tasks are retrospective.",
                "criterion": "For mixed online versus base and direct online require strictly higher mean new hits and all-four cases than both, no decline in either question direction versus factory, less than 5 percent originally correct guard items lost, exact restart and continuous parity for every seed. New test scores are never used for fitting.",
            },
        )
