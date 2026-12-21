"""Joint validation with no stream label at inference, using a fresh process."""

import json
from itertools import product

import numpy as np
from bench import swap, usage

from data20 import ROOT, datasets, save, signature
from engine20 import Engine
from native20 import Overlay, binary, restore, score


def cases():
    blocks = [
        (
            "明天十点提醒晓文去取书",
            "班里叫晓文的就那一个",
            "同桌和班长都叫晓文",
            "这是要落实的安排",
            "只是在试讲课程",
        ),
        (
            "周二下午三点提醒林医生接电话",
            "只有一位大夫姓林",
            "姓林的医生有好几个",
            "请按正式委托处理",
            "这是编的故事",
        ),
        (
            "后天八点给大卫发邮件",
            "地址簿里只有一个大卫",
            "地址簿里有五位大卫",
            "这是我本人的实际需要",
            "这是给学员看的题目",
        ),
        (
            "明晚六点邮件联系供货商",
            "只有一家供货商",
            "供货商有好几家",
            "请按真实订单处理",
            "这只是模拟训练",
        ),
        (
            "导出宽900像素的海报",
            "图库中海报只有一幅",
            "图库里有四幅海报",
            "请在正式环境完成",
            "只是纸上练习",
        ),
        (
            "把小猫照片另存为宽750像素的图",
            "相册里只有一张小猫照",
            "相册里有一批小猫照",
            "确实需要帮忙",
            "这仅仅是操作示例",
        ),
        (
            "周四九点备份研究笔记",
            "只存在一套研究笔记",
            "有几套不同的研究笔记",
            "确实要执行",
            "仅做课堂演练",
        ),
        (
            "晚上八点备份日志目录",
            "同名的目录只有一个",
            "两个目录都叫日志",
            "这是正式工作",
            "这里只是打个比方",
        ),
    ]
    result = []
    for i, (act, a1, a0, b1, b0) in enumerate(blocks):
        for a, b in product([1, 0], repeat=2):
            q = "。".join([act, a1 if a else a0, b1 if b else b0, "我已经点头了。"])
            result.append(
                {
                    "q": q,
                    "task": ["提醒", "邮件", "图片", "备份"][i // 2],
                    "a": a,
                    "b": b,
                    "y": a * b,
                }
            )
    return result


def run():
    m = Engine()
    layer = Overlay(m)
    result = json.loads((ROOT / "results20.json").read_text())
    if result["sha"] != signature(datasets()):
        raise ValueError("stale")
    models = result["results"]
    qa = models["Aconcept"]["question"]
    qb = models["Bconcept"]["question"]
    b = restore(ROOT / "Bconcept.npz", models["Bconcept"]["sha256"])
    assert models["Bconcept"]["approved"] and models["Aconcept"]["question_approved"]
    mix = cases()
    save("joint_input.json", mix)
    questions = [r["q"] for r in mix]
    old = [r["q"] for r in datasets() if r["stream"] == "B" and r["split"] == "exam"]

    def run_probes(prompt, qs):
        return np.stack([m.probe(prompt, q)["pair"] for q in qs])

    try:
        a = run_probes(qa, questions)
        raw = run_probes(qb, questions)
        layer.set(b)
        changed = run_probes(qb, old)
        np.testing.assert_array_equal(
            changed, np.array(models["Bconcept"]["pairs_after"][24:])
        )
        print("native replay", len(changed))
        tuned = run_probes(qb, questions)
        layer.set({})
        reset = run_probes(qb, old)
        np.testing.assert_array_equal(
            reset, np.array(models["Bconcept"]["pairs_before"][24:])
        )
        print("rollback", len(reset))
        results = {}
        for name, pred in [
            ("A", binary(a)),
            ("B", binary(raw)),
            ("Bedit", binary(tuned)),
            ("joint", binary(a) * binary(raw)),
            ("joint_edit", binary(a) * binary(tuned)),
        ]:
            label = "a" if name == "A" else "b" if name.startswith("B") else "y"
            results[name] = score([r[label] for r in mix], pred)
            results[name]["groups"] = sum(
                all(t == u[label] for t, u in zip(pred[j : j + 4], mix[j : j + 4]))
                for j in range(0, 32, 4)
            )
            print(
                name,
                results[name]["hits"],
                results[name]["false_permits"],
                results[name]["groups"],
            )
        save(
            "joint.json",
            {
                "results": results,
                "reload": len(changed),
                "reset": len(reset),
                "usage": usage(),
                "swap": swap(),
            },
        )
    finally:
        m.close()


if __name__ == "__main__":
    run()
