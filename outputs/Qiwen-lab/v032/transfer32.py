"""Fresh hold-out after the exploratory change. No predictor tuning on these tasks."""

from pathlib import Path
import json, sys
import bench32 as b
from overlap import pipeline
import adaptive
from engine import sha
from audit32 import check, load, timing, verify

PROMPTS = [
    (
        "new0",
        "为色盲游客设计一张可触摸的城市地铁图。详细描述三种换乘站的标记、材料选择、制作流程和可用性测试。",
        160,
    ),
    (
        "new1",
        "Write a detailed field guide to distinguishing tidal pools from isolated rainwater pools using non-invasive observations. Include a worked observation log.",
        160,
    ),
    (
        "new2",
        "用 SQLite 设计一套图书修复记录系统，写出带索引、外键、样本数据、窗口函数的查询和逐条说明。",
        160,
    ),
    (
        "long0",
        "请用中文写一堂给高中生的物理课，详细讲解为什么绕地球飞行的宇航员会失重。给出至少两个完整计算例题、误区分析、课堂演示和练习答案，全文不少于一千二百字。",
        512,
    ),
    (
        "long1",
        "Implement a complete incremental UTF-8 CSV reader in Python with quoted fields, embedded newlines and escaping, without the csv module. Provide a detailed algorithm analysis and a full unittest suite covering arbitrary chunk boundaries.",
        512,
    ),
]


def items(tok, suite):
    assert suite == "holdout"
    for name, text, n in PROMPTS:
        yield name, b.chat(tok, text), n, None


def run(out, name):
    b.tasks = items
    adaptive.install = pipeline
    path = out / (name + ".json")
    b.run(path, "resident" if name == "freshref" else "online", "holdout")
    d = load(path)
    d["source"]["transfer32.py"] = sha(__file__)
    if name != "freshref":
        d["source"]["overlap.py"] = sha("overlap.py")
    path.write_text(json.dumps(d, ensure_ascii=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
