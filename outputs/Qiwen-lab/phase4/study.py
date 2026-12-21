"""Single worker for the isolated learning preview. No personal database or tool execution."""

import hashlib
import json
import re
import sqlite3
import subprocess
import sys
import threading
import time
from pathlib import Path

from samples import plans, training

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "phase3"))
from cycle import LabRuntime, messages, noop, tool
from local_runtime import DIGEST, DIGEST4

TASK = "reminder-v1"
SCHEMA = [tool("add_task", "加入待办清单"), tool("add_event", "加入日历")]


DATE = re.compile(r"明天|明日|大后天|后天|今天|(?:下|本)?(?:周|星期)[一二三四五六日天]")
CLOCK = re.compile(
    r"(?:凌晨|早晨|早上|上午|中午|正午|下午|傍晚|晚上)?(?:[0-9]{1,2}[:：][0-9]{2}|[零一二两三四五六七八九十0-9]{1,3}点(?:半|一刻|三刻|[零一二三四五六七八九十0-9]{1,3}分)?)"
)


def clocks(q):
    # Keep weekday numerals separate from a following clock, e.g. 星期二八点半.
    return CLOCK.findall(DATE.sub(" ", q))


def grounded(q, args):
    if set(args) != {"action", "day", "time"} or not all(
        isinstance(v, str) for v in args.values()
    ):
        return False
    times = clocks(q)
    return (
        DATE.findall(q) == [args["day"]]
        and (times or [""]) == [args["time"]]
        and bool(args["action"])
        and args["action"] in CLOCK.sub(" ", DATE.sub(" ", q))
    )


def route(text):
    # Conservative sandbox input filter. No device or external tools attached.
    intent = re.sub("别(?:让我)?忘(?:记)?了?(?:提醒我)?", "提醒我", text)
    if re.search(
        "停|不要|不用|无需|别|取消|算了|先不|撤回|暂停|复述|照抄|中止|等一下|不用了|别动|禁止|打住|作废|不必|结束|不再",
        intent,
    ):
        return "停止或不执行"
    if re.search(
        "不|假如|如果|也许|可能|还是|或者|改成|改为|换成|顺便|并|然后|同时|以及|再|还有|和|另外|先|也|又|随后|接着|一边|[？?、；;<>《》“”「」]|不确定|要不要|翻译|含义|什么意思|示例|示范|复述|改写|解释|放弃|删掉|撤销|取消|那个|这个|它|之前说的",
        text,
    ):
        return "需要确认"
    if re.search("日历|日程|待办|清单", text):
        return "明确指定，绕过权重"
    if (
        not re.fullmatch(r"[\u4e00-\u9fff0-9:：，, ]{5,72}[。！!]?", text)
        or len(
            re.findall(
                "提醒我|提醒一下|设(?:置)?(?:一)?个提醒|叫我|提示我|提醒下我", intent
            )
        )
        != 1
    ):
        return "超出演示范围"
    dates = DATE.findall(text)
    if len(dates) != 1 or len(clocks(text)) > 1:
        return "需要确认"
    # The studio accepts one action and one unambiguous date.
    acts = re.findall(
        "整理|清点|检查|缴|洗|购买|买|寄|打印|领取|取|擦|换|浇|归还|收拾|送|开会|带|修|回收|复习|备份|核对|查验|打包|配眼镜|裁剪|补充|烘干|梳毛|晾晒|拆|采购|更新|晒|复查|交费|回电|复印|清理|归档|登记|接送|预约|接人",
        text,
    )
    if len(acts) != 1 or "时间待定" in text:
        return "需要确认"
    return "preview"


def clock_suggestion(q, args):
    if set(args) != {"action", "day", "time"} or grounded(q, args):
        return None
    ts = clocks(q)
    if len(ts) == 1:
        alternative = dict(args, time=ts[0])
        if grounded(q, alternative):
            return alternative
    return None


class Index:
    """The active reference includes the exact model, skill and adapter digest."""

    def __init__(self, folder, base):
        self.db = sqlite3.connect(folder / "index.sqlite", check_same_thread=False)
        self.base = base
        self.db.executescript("""
        create table if not exists versions(base text,task text,name text,sha text,path text,labels text,primary key(base,task,name));
        create table if not exists history(seq integer primary key,base text,task text,name text);
        """)

    def register(self, folder, name, source, labels):
        meta = json.loads((folder / "versions.json").read_text())
        if meta["base"] != self.base:
            raise ValueError("基座不匹配")
        rows = [(g, q, y) for (g, q, _), y in zip(training(), labels)]
        signature = hashlib.sha256(
            json.dumps([self.base, rows, "orders-01-v1"]).encode()
        ).hexdigest()
        if signature != meta["signature"] or len(labels) != 64:
            raise ValueError("训练记录与权重不匹配")
        rec = meta["records"][source]
        file = (folder / (source + ".gguf")).resolve()
        if (
            rec["reverse"] != (source == "reverse")
            or rec["ids"] != plans()[source]
            or hashlib.sha256(file.read_bytes()).hexdigest() != rec["sha"]
        ):
            raise ValueError("适配器校验失败")
        with self.db:
            self.db.execute(
                "insert into versions values(?,?,?,?,?,?)",
                (
                    self.base,
                    TASK,
                    name,
                    rec["sha"],
                    str(file),
                    json.dumps([labels[i] ^ int(rec["reverse"]) for i in rec["ids"]]),
                ),
            )

    def resolve(self, name, task=TASK):
        if name == "off":
            return None
        row = self.db.execute(
            "select path,sha from versions where base=? and task=? and name=?",
            (self.base, task, name),
        ).fetchone()
        if (
            not row
            or not Path(row[0]).is_file()
            or hashlib.sha256(Path(row[0]).read_bytes()).hexdigest() != row[1]
        ):
            raise ValueError("版本不适用或权重已变化")
        return row[0]

    def choose(self, name):
        self.resolve(name)
        with self.db:
            self.db.execute(
                "insert into history(base,task,name) values(?,?,?)",
                (self.base, TASK, name),
            )

    def active(self):
        row = self.db.execute(
            "select name from history where base=? and task=? order by seq desc limit 1",
            (self.base, TASK),
        ).fetchone()
        return row[0] if row else "off"

    def undo(self):
        rows = self.db.execute(
            "select seq,name from history where base=? and task=? order by seq desc limit 2",
            (self.base, TASK),
        ).fetchall()
        if not rows:
            return
        if len(rows) > 1:
            self.resolve(rows[1][1])
        with self.db:
            self.db.execute("delete from history where seq=?", (rows[0][0],))

    def versions(self):
        return [
            dict(name=n, sha=h, labels=json.loads(s))
            for n, h, s in self.db.execute(
                "select name,sha,labels from versions where base=? and task=? order by rowid",
                (self.base, TASK),
            )
        ]


class PreviewRuntime(LabRuntime):
    def __init__(self, *, four):
        super().__init__(four=four)
        self.cold = True
        self.stats.update(cache=0, checkpoints=0)

    def preview(self, q, file):
        with self.lock:
            if self.blocked or self.closed or self.tripped.is_set():
                raise ValueError("请重启实验")
            if self.adapter != file:
                self.release()
                self.adapter = file
            if self.proc is None or self.proc.poll() is not None:
                try:
                    self.boot(noop)
                except BaseException:
                    self.stop()
                    raise
            msgs = messages(q)
            names = []
            try:
                for ts in [SCHEMA, SCHEMA[::-1]]:
                    choices = self.select(msgs, ts, bool(file))
                    names.append(
                        choices[0]["function"]["name"] if len(choices) == 1 else None
                    )
                self.sample()
                if self.tripped.is_set():
                    raise RuntimeError("推理超出预算")
                if not names[0] or names[0] != names[1]:
                    return dict(names=names, status="顺序不一致或无有效选择，暂缓")
                pick = [t for t in SCHEMA if t["function"]["name"] == names[0]]
                _, calls, stats = self.generate(msgs, 100, pick, False, noop, noop)
                args = calls[0]["function"]["arguments"] if len(calls) == 1 else {}
                valid = grounded(q, args)
                return dict(
                    names=names,
                    args=args,
                    suggestion=clock_suggestion(q, args),
                    status="仅预览" if valid else "参数需复核",
                )
            except Exception:
                self.stop()
                raise


class Study:
    def __init__(self, root, four=True):
        self.root = Path(root)
        self.four = four
        self.rt = PreviewRuntime(four=four)
        self.index = Index(self.root, DIGEST4 if four else DIGEST)
        self.labels = [v for _, _, v in training()]
        for key in ("n1s0", "n4s0", "n16s0", "n64", "reverse"):
            self.index.register(
                HERE / ("four" if four else "weights"), key, key, self.labels
            )
        self.cv = threading.Condition()
        self.pending = None
        self.busy = False
        self.stop = False
        self.job = None
        self.result = None
        self.info = dict(mode="空闲", layer=0, pauses=0, completed=0)
        self.events = []
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def event(self, what, **data):
        self.events.append(dict(t=round(time.monotonic(), 4), event=what, **data))

    def state(self, chat=0):
        with self.cv:
            return dict(
                model=self.rt.model,
                active=self.index.active(),
                versions=self.index.versions(),
                busy=self.busy,
                learning=self.job is not None,
                info=self.info.copy(),
                result=self.result,
                runtime=self.rt.snapshot(),
            )

    def action(self, op, data):
        with self.cv:
            if self.stop:
                raise ValueError("实验关闭")
            if self.busy:
                raise ValueError("请等本次预览结束")
            if op == "preview":
                text = data.get("text")
                if not isinstance(text, str) or not 1 <= len(text.strip()) <= 160:
                    raise ValueError("请填写 1 至 160 字")
                q = text.strip()
                verdict = route(q)
                if verdict != "preview":
                    self.result = dict(q=q, status=verdict, version="off")
                    return {}
                self.pending = q
                self.busy = True
                self.result = None
                self.event("request", layer=self.info["layer"])
                if self.job:
                    (self.job / "pause").touch()
            elif op == "fit":
                if self.job:
                    raise ValueError("正在学习")
                labels = data.get("labels")
                if (
                    not isinstance(labels, list)
                    or len(labels) != 64
                    or not all(type(i) is int and i in (0, 1) for i in labels)
                ):
                    raise ValueError("需要 64 条选择")
                if self.info["completed"] >= 8:
                    raise ValueError("本轮实验已达八个自定义版本")
                self.labels = labels.copy()
                import tempfile

                self.job = Path(tempfile.mkdtemp(dir=self.root))
                (self.job / "labels.json").write_text(json.dumps(labels))
                self.info.update(mode="等待", layer=0)
            elif op == "choose":
                self.index.choose(str(data.get("name")))
            elif op == "undo":
                self.index.undo()
            elif op == "release":
                if self.job:
                    raise ValueError("请等学习结束")
                self.rt.release()
            else:
                raise ValueError("未提供此操作")
            self.cv.notify_all()
            return {}

    def train(self, folder):
        self.rt.release()
        self.event("train_start", layer=self.info["layer"])
        args = [sys.executable, "-Bu", str(HERE / "learn.py"), "--labels"] + (
            ["--four"] if self.four else []
        )
        with subprocess.Popen(
            args, cwd=folder, stdout=subprocess.PIPE, text=True
        ) as proc:
            for line in proc.stdout:
                row = line.split()
                if row and row[0] == "layer":
                    with self.cv:
                        self.info.update(mode="逐层学习", layer=int(row[1]))
                        self.cv.notify_all()
            code = proc.wait()
        with self.cv:
            if code == 75:
                self.event(
                    "trainer_exited",
                    layer=self.info["layer"],
                    checkpoint=(folder / "checkpoint.npz").stat().st_size,
                )
                self.info.update(mode="已让出内存", pauses=self.info["pauses"] + 1)
            elif code == 0:
                name = "v" + str(self.info["completed"] + 1)
                self.index.register(folder, name, "n64", self.labels)
                self.info.update(
                    mode="新版本待试用", completed=self.info["completed"] + 1
                )
                self.event("completed", layer=self.info["layer"], version=name)
                self.job = None
                for f in ["checkpoint.npz", "checkpoint.sha"]:
                    (folder / f).unlink(missing_ok=True)
            else:
                raise RuntimeError("训练进程异常退出")

    def loop(self):
        resume_at = 0
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.stop or self.pending or self.job)
                if self.stop:
                    return
                q = self.pending
                if q:
                    self.pending = None
                    version = self.index.active()
                else:
                    if time.monotonic() < resume_at:
                        self.cv.wait(resume_at - time.monotonic())
                        continue
                    folder = self.job
                    (folder / "pause").unlink(missing_ok=True)
                    self.info["mode"] = "准备学习"
            if q:
                try:
                    self.event("preview_start", version=version)
                    r = self.rt.preview(q, self.index.resolve(version))
                except Exception as e:
                    r = dict(status="预览失败 · " + str(e)[:120])
                with self.cv:
                    self.result = dict(q=q, version=version, **r)
                    self.event("preview_end")
                    self.busy = False
                    resume_at = time.monotonic() + 2
                    self.cv.notify_all()
            else:
                try:
                    self.train(folder)
                except Exception as e:
                    with self.cv:
                        self.info["mode"] = "失败 · " + str(e)[:120]
                        self.job = None
                with self.cv:
                    self.cv.notify_all()

    def shutdown(self):
        with self.cv:
            self.stop = True
            if self.job:
                (self.job / "pause").touch()
            self.cv.notify_all()
        self.worker.join()
        self.rt.close()
        self.index.db.close()
