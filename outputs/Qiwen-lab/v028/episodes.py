"""Synthetic, externally scored trials. Never imported by the inference worker."""

import random
import secrets
import string

# Each row is a stable scene, how it was first experienced, and an independent cue.
SCENES = """灯塔|海边白塔每隔五秒闪一次光|岸边指引船只方向的建筑有规律地明灭
纸鹤|小朋友用彩纸折了一只鸟|孩子把方形薄片叠成了展翅的飞禽
火车|站台上响起列车的汽笛声|铁轨旁等车时听到机车长鸣
茶壶|老人把热水倒进紫砂壶泡茶|长者用沸水在陶制容器中冲泡叶子
雨伞|门口有人撑开伞遮雨|屋外下着大雨，他举起能收拢的圆形遮挡物
木桥|溪流上搭起一座木头小桥|用几根原木横跨小河供行人过水
钢琴|女孩按动黑白琴键弹奏乐曲|少女的指尖在两色键盘上奏出旋律
雪人|院子里的雪人戴着红帽子|庭院里用积雪堆成的人偶头顶一抹鲜红
风筝|操场上有人牵线放风筝|运动场上靠一根细绳控制迎风升空的纸鸢
相机|摄影师调整镜头按下快门|拍照的人对焦后定格了画面
书店|读者在书店购买一本小说|顾客到出售读物的铺子付钱买故事书
蜜蜂|蜜蜂飞到花朵上采蜜|有翅膀的条纹小虫在花丛中收集甜汁
帆船|小船升起白帆驶向远处|水面上的木舟张开白布借风远行
山洞|孩子拿手电筒走进岩洞|小孩靠手持照明设备进入山体内部的黑暗空间
陶罐|工匠把黏土放在转盘上拉坯|手艺人在旋转的台面上把泥巴捏成容器
月亮|夜空挂着一轮圆月|天黑后抬头看见银色圆盘
钟楼|广场上的钟楼敲了十二下|公共空地的高塔在正午发出十二声报时响声
瀑布|水从悬崖顶端直落深潭|山崖上倾泻而下的急流冲入下方水池
面包|厨师从烤箱取出松软的面包|烘焙师将发酵后的金黄食物从炉中拿出来
望远镜|天文学家用望远镜观测行星|研究星空的人借助光学仪器观察遥远的天体
自行车|少年骑自行车穿过树林|男孩蹬着两轮脚踏车从林间经过
帐篷|露营者在草地上搭起帐篷|野外过夜的人在绿茵上支起临时布屋
金鱼|玻璃缸里的金鱼摆动尾巴|透明水箱里橙色的小鱼摇尾游动
鼓手|乐队成员举起鼓槌击打鼓面|演出者用两根短棒敲出有节奏的低沉声音"""
RULES = [
    (
        "未经修改的原始记录",
        "设备刚采集的第一版",
        "保留所有现场噪声的原件",
        "直接从记录仪导出且没编辑过",
        "未剪辑的素材",
    ),
    (
        "后期加工的发布版本",
        "经过修饰再对外发布",
        "剪辑完成的展示副本",
        "已经润色并配上说明的成品",
        "处理过的展示版",
    ),
    (
        "尚待核实的推测",
        "来源还没有得到确认",
        "有待认真查证的说法",
        "目前只是一种猜想",
        "未经验证的假设",
    ),
    (
        "已过有效期的资料",
        "规定的使用期限已结束",
        "超过了允许使用的日期",
        "不再处于有效时间内",
        "已经过期的档案",
    ),
]
NEW = [
    [
        "相机存储卡里的直出照片",
        "保留口误和停顿的采访录音",
        "探测器发回的第一手读数",
        "刚出扫描仪的手稿影像",
    ],
    [
        "去掉杂音再配乐的节目",
        "修掉电线杆后交付的宣传照",
        "校订排版完毕的诗集",
        "合成多个镜头制成的预告片",
    ],
    [
        "据说河对岸要建车站，还没查证",
        "缺少独立证据的口头传闻",
        "研究员尚未检验的初步猜测",
        "网帖称新馆明天开门，消息存疑",
    ],
    [
        "上个月就到期的通行证",
        "使用截止日期为昨天的车票",
        "去年已经失效的会员卡",
        "保质期早已结束的食品标签",
    ],
]
LETTERS = string.ascii_uppercase[:24]


def make():
    r = random.Random(secrets.randbits(128))
    codes = r.sample(
        [a + b for a in "青雾松霜杉云暮春星南银溪" for b in "羽岩庭谷杏禾竹石岸湾屿原"],
        24,
    )
    teach = []
    test = []
    for i, (title, original, alt) in enumerate(
        line.split("|") for line in SCENES.splitlines()
    ):
        name = codes[i] + title
        entry = f"代号「{name}」。{original}。"
        teach.append((entry, i))
        test.extend(
            [
                ("repeat", entry, i),
                ("rewrite", f"当时在「{name}」见到的事是这样的，{alt}。", i),
                ("clue", alt + "。", i),
            ]
        )
    for j, variants in enumerate(RULES):
        teach.extend(("资料分拣。" + v + "。", 24 + j) for v in variants)
        test.extend(("transfer", "资料分拣。" + v + "。", 24 + j) for v in NEW[j])
    for i, a in enumerate(r.sample(range(11, 49), 24)):
        b = r.randrange(11, 49)
        x = r.randrange(4)
        choices = [a + b + offset - x for offset in range(4)]
        test.append(
            (
                "guard",
                f"{a} 加 {b} 等于几？"
                + " ".join(f"{l}.{v}" for l, v in zip("ABCD", choices, strict=True)),
                28 + x,
            )
        )
    r.shuffle(teach)
    r.shuffle(test)
    queries = [q for _, q, _ in test]
    assert len(set(queries)) == len(queries)
    trials = []
    for _ in range(6):
        actions = (
            r.sample(list(range(4)) * 6, 24) + r.sample(range(4), 4) + list(range(4))
        )
        slots = r.sample(range(24), 24)
        values = r.sample(range(10000000, 100000000), 24)
        facts = {
            LETTERS[slots[i]]: dict(text=q, action=actions[i], value=values[i])
            for q, i in teach
            if i < 24
        }
        trials.append(
            dict(
                lessons=[[actions[i], slots[i] if i < 24 else -1] for _, i in teach],
                facts=facts,
                gold=[
                    dict(
                        kind=k,
                        action=actions[i],
                        key=LETTERS[slots[i]] if i < 24 else None,
                        value=values[i] if i < 24 else None,
                    )
                    for k, q, i in test
                ],
            )
        )
    return dict(train=[q for q, i in teach], queries=queries, trials=trials)
