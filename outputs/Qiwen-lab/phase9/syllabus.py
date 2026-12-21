"""Fixed curriculum and disjoint transfer tasks. No label enters a model prompt."""

import hashlib
import json
from pathlib import Path

from cases import cases
from lesson import dataset

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[2] / "work/phase9"


def syllabus():
    data = cases()
    # Group order in phase8 is A/date, A/timed, B/date, B/timed.
    for i, r in enumerate(data):
        r["timed"] = bool(i % 2)
    blocks = [
        ("投标小组等着用", "爷爷奶奶想要", "寄一份原件", "下月初", "十六点二十分"),
        ("新人入职要用", "女儿开学要用", "拍证件照", "这个周六", "上午九时"),
        ("财务审计需要", "给自家报销整理", "扫描票据", "月底最后一天", "中午十二点"),
        ("供应商来访前", "表弟来住之前", "更换门垫", "星期二", "14:35"),
        ("给董事会准备", "给外婆祝寿准备", "订鲜花", "下礼拜二", "八点整"),
        ("人事部催我", "我先生叮嘱我", "递交申请", "过两天", "19点05分"),
        ("作为值班工程师", "作为孩子的家长", "查看通知", "本周末", "早晨六时半"),
        ("给新员工发", "给小侄女发", "制作卡片", "下个礼拜一", "十一点一刻"),
        ("给经销商订", "帮姐姐订", "确认酒店", "下周六", "七点五十分"),
        ("这是季度汇报的材料", "这是爷爷的纪念册", "校对文字", "下下周一", "13:40"),
        ("这是厂里的公事", "这是我自己的私事", "送去保养", "本月二十八号", "18时30分"),
        ("给实习生留的", "给我儿子留的", "领取制服", "这个星期五", "十点三刻"),
        (
            "虽然人在家里，事情归销售部",
            "虽然人在写字楼，事情归我和太太",
            "补办通行证",
            "礼拜三",
            "17:05",
        ),
        (
            "这次跟家人无关，负责的是运营团队",
            "这次跟打卡上班无关，是我弟弟的事情",
            "查一下物流",
            "大后天",
            "上午八点零五",
        ),
        (
            "我爸只帮忙带话，真正要用的是采购部",
            "主管只是顺口提醒，真正要用的是我岳母",
            "去拿样品册",
            "下月十五日",
            "十五时整",
        ),
        (
            "放在家里那份，最后要送交总部",
            "放在单位那份，最后要带给我妹妹",
            "复印保单",
            "周一",
            "09:55",
        ),
        (
            "替生产部门跑一趟，顺便给家里打电话",
            "替老公跑一趟，顺便给同事打电话",
            "确认收货",
            "星期六",
            "14时",
        ),
        (
            "主要为参加行业展会，跟小孩无关",
            "主要为带娃去郊游，跟上班无关",
            "检查背包",
            "下礼拜五",
            "清晨五点半",
        ),
        (
            "家人提到了这件事，但它是部门预算的一部分",
            "经理提到了这件事，但它是我们家的开销",
            "核对金额",
            "下个周日",
            "七时四十分",
        ),
        (
            "别算到家务，这是给法务部做的",
            "别算到工作，这是给老爸做的",
            "整理档案袋",
            "这星期一",
            "16:45",
        ),
        (
            "这事在家完成，服务对象是客户代表",
            "这事在公司完成，服务对象是我舅舅",
            "下载电子回单",
            "下月八号",
            "晚上八点整",
        ),
        (
            "跟家庭聚会没关系，这是给招聘会用的",
            "跟项目没关系，这是给孩子满月宴用的",
            "找摄影师",
            "明天",
            "上午十一时半",
        ),
        (
            "妹妹借我设备，目的是给研发组做事",
            "同事借我设备，目的是给家中老人做事",
            "录一段视频",
            "下周三",
            "十六时",
        ),
        (
            "个人电话里说的是公事，要交给合规部",
            "工作群里说的是私事，要带回去给婆婆",
            "取回证明材料",
            "本周二",
            "9点10分",
        ),
    ]
    patterns = [
        "到{d}给我个提示去{a}。补充一下，{c}。",
        "{c}。请把{a}记下来，我希望在{d}收到提醒。",
        "有个{a}的事，{c}。能在{d}提醒一下吗？",
        "{d}请催一下我，事项是{a}。{c}。",
        "有劳{d}通知我一声。我要{a}，{c}。",
        "{c}，麻烦把提醒安排在{d}，内容写{a}。",
    ]
    for i, (a, b, action, day, time) in enumerate(blocks):
        for dom, cue in zip("AB", (a, b)):
            for t in ("", time):
                # Scoring labels only, kept separate from the learning mechanism.
                data.append(
                    {
                        "split": "fresh" if i < 12 else "distractor",
                        "q": patterns[i % 6].format(c=cue, a=action, d=day + t),
                        "domain": dom,
                        "timed": bool(t),
                        "want": "add_task" if (dom == "A") != bool(t) else "add_event",
                    }
                )
    assert len(data) == 400 == len({r["q"] for r in data})
    assert not {r["q"] for r in data[304:]} & {r["q"] for r in dataset()}
    assert all(
        (r["want"] == "add_event") == ((r["domain"] == "A") == r["timed"]) for r in data
    )
    return data


def fingerprint(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
