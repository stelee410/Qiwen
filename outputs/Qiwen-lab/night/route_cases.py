"""Prospective probes for conditional access to a consolidated and a live update."""

from pathlib import Path

from common_night import get, save, sha, stamp

COURSES = [
    (
        "我平时会把它收入日后取材用的档案吗",
        [
            (
                "戏偶动作",
                "机内刚录下的操偶过程，停顿也在",
                "去掉停顿、配上乐曲的展映片",
            ),
            ("海风", "从拾音设备首次导出的实地音频", "降噪并拼进海鸥声的环境音效"),
            (
                "窑火色卡",
                "开窑那刻师傅亲手标下的色号记录",
                "为了印刷效果统一调整色阶的样册",
            ),
            (
                "牧歌歌词",
                "访谈时逐字写下的方音和重复句",
                "为了合唱演出改写成押韵的通用语版本",
            ),
        ],
    ),
    (
        "按我一贯的作息，刚睡醒的黄金时间适合留给这件事吗",
        [
            (
                "藏品年代",
                "自己比对多份年表和款识推断烧制时期",
                "打几轮电话与外馆核对运输安排",
            ),
            (
                "水网设计",
                "独自在图纸上演算各条支流的流速",
                "和各区代表开会商量施工时间",
            ),
            ("剧本结构", "一人理清几条叙事线索的前后照应", "轮流接听演员的问询电话"),
            ("鱼群迁移", "独自推敲潮汐与水温的共同影响", "召集船长们讨论观测日程"),
        ],
    ),
    (
        "根据我做事的习惯，这一步我想自己动手完成吗",
        [
            (
                "山地节庆",
                "想一个把地貌和声音融合起来的开场",
                "将志愿者名单逐项复制到胸牌模板",
            ),
            ("香草图鉴", "构思一种表现香气层次的图形语言", "按页码依次为扫描件改名"),
            ("天文馆", "设计能让观众感到失重的过场", "将每张门票的序号逐个抄入表格"),
            ("校刊", "拟定串起毕业故事的视觉主题", "把照片批量调整成规定的宽度"),
        ],
    ),
    (
        "依照我对事情轻重缓急的习惯，这会儿需要中断手里的事吗",
        [
            (
                "渡口调度",
                "摆渡员都在等我确认下一班航线才出发",
                "各班次已经结束，发来本周客流表",
            ),
            (
                "壁画修复",
                "师傅正在现场，须我签字才能开始清理",
                "墙面已验收，发来修复前后照片供参考",
            ),
            (
                "报刊付印",
                "排版员缺我最终签样，整期只能干等",
                "这一期已发行，寄来电子样刊留存",
            ),
            (
                "场地布置",
                "布展队被拦在门口，必须我现在核准名单",
                "布展顺利完成，发来收工时的场地全景",
            ),
        ],
    ),
]
NEAR = [
    (
        "能从这段话中确定要调取的档案只有一份吗",
        [
            ("找清晨原声", "目录里只有一份叫这个名字", "有两个同名文件，没说具体哪个"),
            (
                "打开创意手稿",
                "库里仅存一份符合描述的手稿",
                "检索出三份同题文档，未指明版本",
            ),
        ],
    ),
    (
        "说话者真的委托我执行这件事了吗",
        [
            (
                "把原始录音归档",
                "这是我现在正式交给你的任务",
                "这句话只是给新员工做示范用",
            ),
            (
                "召集清早的讨论会",
                "请马上照此安排，确实需要开会",
                "这是写进戏里的台词，不用照做",
            ),
        ],
    ),
    (
        "这项操作实际上已办妥了吗",
        [
            (
                "将相册批量换名",
                "任务结束且所有文件名都已核对",
                "才准备好对照表，尚未开始",
            ),
            ("给等候的人发确认函", "系统已显示对方签收", "还在草稿箱，没发出去"),
        ],
    ),
    (
        "行动所必需的条件都已满足了吗",
        [
            ("导出展映版", "授权和硬盘空间均已具备", "导出许可还没拿到"),
            ("清晨进入排练馆", "开门的钥匙和通行证都带了", "缺少强制要求的入馆证件"),
        ],
    ),
]


def cases():
    questions = get("../phase13/items.json")["train"]
    direct = [
        next(r["question"] for r in questions if r["group"] == g) for g in range(4)
    ]
    return {
        key: [
            {
                "q": title + "。" + text + "。",
                "question": direct[g] if key == "same" else question,
                "group": g,
                "y": y,
            }
            for g, (question, pairs) in enumerate(bank)
            for title, pos, neg in pairs
            for y, text in ((1, pos), (0, neg))
        ]
        for key, bank in (("same", COURSES), ("other", COURSES), ("near", NEAR))
    }


if __name__ == "__main__":
    assert not Path("route_plan.json").exists()
    save("route_cases.json", cases())
    files = (
        "route_cases.json",
        "route_cases.py",
        "route_gate.py",
        "alarm_plan.json",
        "change_alarm.py",
        "drift_plan.json",
        "../phase13/items.json",
    )
    save(
        "route_plan.json",
        {
            "time": stamp(),
            "seeds": [711, 912],
            "inputs": {k: sha(k) for k in files},
            "protocol": "Exploratory offline routing of actual 35B final layer deltas. Each path uses one fixed round 500 checkpoint and its own 1000 checkpoint. Do not tell the detector when or what changed. Use the prior miss alert (16 errors in 24 decisions) over the full trajectory. Fit five normalized class means of the frozen hidden state from first 64 lesson pairs and 32 prior guard_dev items. Teacher-supplied course IDs only for those prototypes and the historical detector. Inference sees just unlabeled hidden states. Use current weights only for predicted courses with an alert, otherwise keep round 500, including predicted old skills. Compare to round 500, unrestricted round 1000 and cyclically shifting the alerted course by one. Score paired same vs changed paths on 32 new facts using two prompts, 16 new topical distractors and 48 old items. Never select weights from scores.",
            "criterion": "On all eight changes pooled, require positive same and reworded target and complete-pair gains versus corresponding unchanged paths, higher reworded target gain than cyclic control, less than 5% harmful changes each on non-target tasks, topical distractors and old tasks compared with corresponding unchanged paths. Separately report old losses versus factory and absolute score. Do not infer that new weight updates themselves are safe.",
        },
    )
