"""Local clause parser, then one independently writable associative memory per history."""

import re
from hashlib import shake_256

import numpy as np

# Each regular expression has two spans. The flag reverses grammatical order
# into the same semantic order. No event IDs, label tables or saved sentences.
PATTERNS = [
    (
        "胜负",
        False,
        r"^(.+?)(?:以.+?比.+?)?(?:打败了?|战胜了?|赢了?|击败了?|胜过了?)(.+)$",
    ),
    ("胜负", True, r"^(.+?)(?:以.+?比.+?)?(?:败给了?|输给了?|不敌)(.+)$"),
    ("先后", False, r"^(.+?)(?:在|排在|走在)(.+?)(?:之前|前面|前头)"),
    ("先后", True, r"^(.+?)(?:在|排在|走在)(.+?)(?:之后|后面|后头)"),
    (
        "先后",
        True,
        r"^(.+?)(?:发言|到达|进场|出发|到场|签到|进门|上台|入场|开口)时[，,]?(.+?)(?:已|早就|先)",
    ),
    ("先后", False, r"^(.+?)(?:比|先于)(.+?)(?:更早|早|先)"),
    ("先后", True, r"^(.+?)(?:比|晚于)(.+?)(?:更晚|晚|后)"),
    (
        "变化",
        False,
        r"(?:从|由)(.{1,10}?)(?:改为|改成|换成|调整到|调到|推迟到|提前到|升到|降到|移至|搬到|转到|运到|送到|搬至|开往|前往|驶往|坐.{1,3}?去了?|乘.{1,3}?去了?|往|到达|到|至)(.{1,10}?)(?:去了?|搬了|运了|出发|为止|$)",
    ),
    (
        "变化",
        False,
        r"原(?:来定在|定于|定|先是|来是)(.+?)(?:被|后|改|调).*?(?:到|为|成)(.+)$",
    ),
    ("变化", False, r"把(.+?)(?:改成|换成|调成|变为|调至)(.+)$"),
    (
        "传递",
        True,
        r"^(.+?)(?:向|跟|从)(.+?)(?:这里|那里|手上|手里|那儿|这儿)?(?:借了|借来|借到|接过|拿到|收到|领到|拿走|领走|取走|得到|收下|接收)",
    ),
    (
        "传递",
        True,
        r"^(.+?)(?:收到|接到|接过|拿到|收下|得到)了?(.+?)(?:交|送|递|给|借|寄|转|发|还|捐)",
    ),
    (
        "传递",
        False,
        r"^(.+?)(?:把|将).+?(?:转交|转让|递|寄|交|送|借|归还|还|发|转|传|卖|捐)给了?(.+)$",
    ),
    (
        "行为",
        False,
        r"^(.+?)(?:替|帮|为)(.+?)(?:付|买|交|垫|订|代|取|报|缴|签|写|保管)",
    ),
    (
        "行为",
        True,
        r"^(.+?)的.+?(?:是|由)(.+?)(?:代|来|负责)?(?:付|买|交|垫|订|取|报|缴|签|写|保管)",
    ),
    ("行为", True, r"^(.+?)(?:跟|向)(.+?)(?:学|请教|求教)"),
    ("行为", True, r"^(.+?)(?:去|到|在).+?(?:由|是)(.+?)(?:来)?(?:陪|带|送|领|接)"),
    (
        "行为",
        True,
        r"^(.+?)(?:被|由)(.+?)(?:叫|邀|带|陪|接|送|提|表|批|表扬|帮助|领|追|救|指|拍|教|扶|照|采访|介绍|推荐|通知|提醒|看护|保护|搀|指导|祝|向导|拜访|访问|鼓励|安慰)",
    ),
    (
        "行为",
        False,
        r"^(.+?)(?:陪同|陪着|陪|带着|带|领着|领|送|扶着|搀扶|邀请|带领|教会|教)(.+?)(?:去|到|学|游|打|滑|弹|跳|踢|做|练|骑|写|画|开|下|参加|参观|出|进|走|上|回)",
    ),
    (
        "行为",
        False,
        r"^(.+?)(?:采访|指导|帮助|提醒|通知|鼓励|安慰|表扬|拜访|访问|邀请|叫醒|保护|救助|批评|推荐|看护|照顾|追赶|祝贺|接待|支持|欢迎|表彰|感谢|称赞|夸奖|赞扬|搀扶|拥抱|看望|拍摄)了?(.+)$",
    ),
]


def clean(s):
    return re.sub(r"^(?:我的|了|这次|那次)|的$", "", s.strip())


def triple(k, a, b, rev=False):
    a, b = clean(a), clean(b)
    if a and b and a != b:
        return (k, b, a) if rev else (k, a, b)
    return None


def grammar(text):
    s = text.strip("。！？ ")
    if re.search("没有|未曾|并未|并没|没能|不曾", s):
        return None
    p = re.search(
        r"^(.+?)(?:停在|位于|置于|放在|在)(.+?)的?([上下左右])(?:边|侧|方|面|头)$", s
    )
    if p:
        a, b, way = p.groups()
        a = re.split(r"把|将|好后|完后|，", a)[-1]
        return triple("上下" if way in "上下" else "左右", a, b, way in "下右")
    p = re.search(
        r"([东西南北])(?:侧|边|面)?(看台|入口|出口|大门|门口|车站|站台|岸边|走廊|座位)",
        s,
    )
    if p:
        return triple("方位", p[2], p[1])
    for k, rev, pattern in PATTERNS:
        m = re.search(pattern, s)
        if m:
            return triple(k, *m.groups(), rev)
    return None


def parse(text, raw, rules=True):
    direct = grammar(text) if rules else None
    if direct:
        return direct
    parts = raw.strip().strip("。").split("|")
    if len(parts) != 3:
        return None
    k, a, b = parts
    if a not in text or b not in text:
        return None
    for category, aliases in [
        ("变化", "变化|路程|改值|改期"),
        ("先后", "先后"),
        ("胜负", "胜负|输赢|比赛"),
        ("左右", "左右"),
        ("上下", "上下"),
        ("传递", "传递|交付|转账|借出|归还"),
        ("行为", "行为|动作"),
    ]:
        if re.search(aliases, k):
            return triple(category, a, b)
    return None


def compare(a, b):
    if not a or not b or a[0] != b[0]:
        return "unknown"
    if a == b:
        return "same"
    if a[1:] == b[:0:-1]:
        return "reversed"
    if a[0] == "方位" and a[1] == b[1]:
        return "conflict"
    return "unknown"


# A 128 x 256 fast-weight matrix. Each event has five independent keys.
# Orthogonal Walsh keys allow local delta updates with no interference.
K = np.array(
    [
        [1.0 if (i & j).bit_count() % 2 == 0 else -1.0 for j in range(128)]
        for i in range(128)
    ],
    dtype=np.float32,
)


def vector(s):
    return (
        np.unpackbits(
            np.frombuffer(shake_256(s.encode()).digest(32), dtype="u1")
        ).astype("f")
        * 2
        - 1
    )


class Memory:
    def __init__(self):
        self.w = np.zeros((128, 256), dtype="f")
        self.lexicon = set()

    def write(self, slot, values):
        if not 0 <= slot < 24 or (values is not None and len(values) != 5):
            raise ValueError("slot or roles")
        key = K[5 * slot : 5 * slot + 5]
        target = np.zeros((5, 256), dtype="f")
        if values:
            self.lexicon.update(values)
            target = np.stack(list(map(vector, values)))
        self.w += key.T @ (target - key @ self.w) / 128

    def save(self, path):
        np.savez(path, w=self.w, lexicon=sorted(self.lexicon))

    @classmethod
    def load(cls, path):
        m = cls()
        with np.load(path, allow_pickle=False) as z:
            if z["w"].shape != (128, 256) or not np.isfinite(z["w"]).all():
                raise ValueError("bad bindings")
            m.w = z["w"]
            m.lexicon = set(z["lexicon"].tolist())
        return m

    def reconstruct(self, slot):
        if not 0 <= slot < 24:
            raise ValueError("slot")
        if not self.lexicon:
            return None
        values = K[slot * 5 : slot * 5 + 5] @ self.w
        words = sorted(self.lexicon)
        scores = values @ np.stack(list(map(vector, words))).T / 256
        if np.min(scores.max(axis=1)) < 0.99:
            return None
        return tuple(words[j] for j in scores.argmax(axis=1))
