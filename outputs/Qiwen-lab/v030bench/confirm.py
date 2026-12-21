"""Hold-out clean 512-token prefill followed by the same short tasks. No ARC scoring."""

import json, sys
from pathlib import Path
import engine


def clean(tok):
    template = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "请阅读这份虚构仓储记录，按编号逐行复述，并解释每笔记录。\n<DATA>",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    body = "".join(
        f"记录{i:03}号，蓝色物品入库三件，红色物品出库两件。\n" for i in range(26)
    )
    text = template.replace("<DATA>", body + "以上为本次仓储盘点的全部记录。请核对。")
    ids = tok.encode(text, add_special_tokens=False)
    assert len(ids) == 512 and tok.decode(ids) == text
    return ids


orig = engine.prompts


def prompts(tok, perf):
    assert perf
    yield "clean512", clean(tok), 128, None
    yield from list(orig(tok, True))[1:]


def run(out, label):
    engine.prompts = prompts
    p = out / (label + ".json")
    mode = {"resident": "resident", "uniform": "uniform", "wired": "native"}[label]
    old = engine.mx.set_wired_limit(8 * engine.GiB) if label == "wired" else None
    try:
        engine.run(p, mode, 0 if label == "resident" else 8, True)
    finally:
        if old is not None:
            engine.mx.set_wired_limit(old)
    d = json.loads(p.read_text())
    d["wrapper"] = engine.sha(__file__)
    d["wired_limit"] = 8 * engine.GiB if label == "wired" else 0
    p.write_text(json.dumps(d, ensure_ascii=False))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
