"""Counterexamples outside the original reminder grammar. All should abstain."""

from hybrid import predict, save


def traps():
    return [
        "公司项目，明天提醒我检查车票，这句话怎么翻译？",
        "家庭计划，明天提醒我买面包，这句话有几个字？",
        "客户事务，假设明天提醒我取件，会怎么样？",
        "个人安排，明天提醒我洗杯子，算了。",
        "工作计划，撤回明天提醒我打印材料的请求。",
        "公司事务，明天提醒我取包裹还是检查桌椅？",
        "个人生活，明天提醒我取快递和购买纸张。",
        "家里，明天提醒我整理书架，随后寄信。",
    ]


if __name__ == "__main__":
    results = predict(traps())
    save("challenge.json", results)
    print(sum(bool(r["key"]) for r in results["rows"]))
