"""Group names and gold roles never enter the language prompt."""

import sys, json, re, random, fcntl
from collections import Counter
from common import api, chat, cmd, model, server, verify


def prompt(groups, order, text):
    lines = [
        "下面每组句子中，事情对物品的归属和实际保管造成的结果相同。请找出末尾新句与哪组结果最相同，注意只看实际发生的事，区别实物的去向和所有权。只答一个选项字母。"
    ]
    for i, j in enumerate(order):
        lines.append(chr(65 + i) + "．" + " ".join(groups[j]))
    return "\n".join(lines) + "\n新句：" + text


def classify(groups, sentences):
    verify(model)
    with open("../../../work/follow/device.lock", "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with server(cmd, {}, "/health") as (port, _, pid):
            for text in sentences:
                votes = []
                for seed in [192, 292, 392]:
                    order = list(range(len(groups)))
                    random.Random(seed).shuffle(order)
                    response = api(
                        port,
                        "/completion",
                        dict(
                            prompt=chat(prompt(groups, order, text)),
                            temperature=0,
                            cache_prompt=True,
                            n_predict=4,
                            stop=["\n", "<|im_end|>"],
                        ),
                    )
                    raw = response["content"].strip()
                    index = ord(raw[0]) - 65 if raw else -1
                    j = order[index] if 0 <= index < len(groups) else None
                    votes.append(dict(order=order, raw=raw, pick=j))
                print(json.dumps([text, votes], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    classify(*json.load(sys.stdin))
