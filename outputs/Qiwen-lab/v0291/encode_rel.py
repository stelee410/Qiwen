import fcntl
import json
import sys
import time

from common import api, chat, cmd, model, server, verify

PROMPT = """只看单句，抽取一个最能区分方向的有序关系。只能从以下规则选一种，用原句实体原文，第一人称一律写我，不要代词替换，不写解释。
输出格式：关系|甲|乙
位置变化、改期、改值、路程：变化|起点或旧值|终点或新值
交付、借出、归还、转账、传递：传递|交出者|接收者
时间先后：先后|先发生者|后发生者
上下：上下|上方实体|下方实体
左右：左右|左方实体|右方实体
比赛输赢：胜负|胜者|负者
其他两人之间的有向动作：行为|动作实施者|承受者或受益者
没有明确的两端则仅输出无。注意被动和倒装。例子：
老赵收到了老李汇来的钱。→传递|老李|老赵
小唐的票是我代买的。→行为|我|小唐
温度从低调到高。→变化|低|高
铜壶在银壶之下。→上下|银壶|铜壶
阿宝被小刘叫醒。→行为|小刘|阿宝
我看了一棵树。→无
现在处理这句："""


def run(texts):
    start = time.monotonic()
    with open("../../../work/follow/device.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        verify(model)
        with server(cmd, {}, "/health") as (port, _, pid):
            for q in texts:
                r = api(
                    port,
                    "/completion",
                    dict(
                        prompt=chat(PROMPT + q),
                        n_predict=32,
                        temperature=0,
                        cache_prompt=True,
                        stop=["\n", "<|im_end|>"],
                    ),
                )
                print(json.dumps([q, r["content"]], ensure_ascii=False), flush=True)
    print(time.monotonic() - start, file=sys.stderr)


if __name__ == "__main__":
    run(json.load(sys.stdin))
