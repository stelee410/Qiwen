import os

import numpy as np
from dataset22 import BANK, QUESTIONS

from common_night import ROOT, WORK, check, get, log, npwrite, save, sha, stamp


def stream():
    starts = [
        "手边是",
        "同事发来",
        "今天要看",
        "下周会用到",
        "下午提到",
        "我们谈到",
        "这次拿到",
        "客户问起",
        "计划涉及",
        "今天记录了",
    ]
    variants = [
        [
            "录音带 照片集 口述史 录像带 调研笔记",
            "现场留下的首份记录|二次改编的发行稿",
            "保留刚采集时的状态|完成后期美化的版本",
            "初次记录的原貌|已由团队加工修饰",
            "原封未动的采集结果|针对读者做了删改",
            "现场记下即刻封存|由编辑重新整理编排",
        ],
        [
            "选址研究 风险评估 学期规划 经费分配 技术路线",
            "独处时深入推演|和所有人通话讨论",
            "独立厘清复杂的关系|召集同事逐一沟通",
            "自己长时间推理|进行需要多方参与的谈判",
            "单独构建严谨的分析框架|举办跨团队讨论会",
            "独自深入探究关键难点|向参会者逐个询问意见",
        ],
        [
            "宣传海报 开场动画 电子杂志 封面设计 主题活动",
            "构想新的艺术方向|按模板把文件逐个归档",
            "决定作品表达什么|照表逐一改后缀名",
            "选择打动人心的主题|统一批量缩放附件",
            "敲定设计语言|按既有顺序重复粘贴",
            "构思原创内容|机械地重复拷贝素材",
        ],
        [
            "合同确认 采购申请 发布排期 方案审批 发货进度",
            "同伴没有我的批准就得停工|仅供了解，流程已走完",
            "对方必须等我确认才能继续|只是一则供日后查阅的回顾",
            "下一步因我未表态而搁浅|一切顺利，无需我处理",
            "同事缺我的决定无法动手|附上完成记录备查",
            "事情要我现在拍板才有进展|不等我回复就能照常推进",
        ],
    ]
    out = []
    for k, group in enumerate(variants):
        heads = BANK[k][0].split() + group[0].split()
        pairs = BANK[k][1].splitlines() + group[1:]
        for j in range(250):
            h = j % 10
            style = j // 10 % 10
            phrasing = (j // 100 + 3 * h + style) % 10
            for y, text in zip((1, 0), pairs[style].split("|"), strict=True):
                out.append(
                    {
                        "group": k,
                        "question": QUESTIONS[k],
                        "q": f"{starts[phrasing]}{heads[h]}。{text}。",
                        "y": y,
                    }
                )
    return out


def freeze():
    data = stream()
    assert len({r["q"] for r in data}) == len(data) == 2000
    dest = ROOT / "stream.json"
    if dest.exists():
        assert get(dest) == data
    else:
        save(dest, data)
    return sha(dest)


def collect():
    from bench import REV, usage
    from plastic22 import Brain

    check()
    tag = freeze()
    data = stream()
    m = Brain()
    try:
        log("capture", tag)
        for j in range(20):
            path = WORK / f"signal{j:02}.npz"
            if path.exists():
                with np.load(path) as z:
                    assert z["tag"].item() == tag and z["rev"].item() == REV
                continue
            buf = []
            for r in data[j * 100 : j * 100 + 100]:
                check()
                v = m.probe(r["question"], r["q"])
                if not buf and m.replay(v["tail"]).tolist() != v["pair"].tolist():
                    raise ValueError("bad replay")
                buf.append(v)
            npwrite(
                path,
                **{
                    k: np.stack([v[k] for v in buf])
                    for k in ["pair", "p", "x", "ids", "u"]
                },
                direction=m.direction,
                rev=REV,
                tag=tag,
            )
            log(j + 1, usage()["peak_physical"])
        save(
            "signals.json",
            {
                "pid": os.getpid(),
                "tag": tag,
                "time": stamp(),
                "rev": REV,
                "memory": usage(),
                "hashes": [sha(WORK / f"signal{j:02}.npz") for j in range(20)],
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    collect()
