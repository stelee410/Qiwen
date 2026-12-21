"""One MLX worker. Browser tabs own their examples. No tools or remote inference."""

import gc
import json
import re
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import mlx.core as mx
from runtime19 import approved, predict

from data20 import ROOT, datasets
from discover import collisions, generate, propose
from engine20 import Engine
from native20 import Overlay, restore

HOST = "127.0.0.1:18770"
ROWS = datasets()
STATIC = {
    "/": ("index.html", "text/html"),
    "/class.js": ("class.js", "text/javascript"),
    "/class.css": ("class.css", "text/css"),
    "/lesson.svg": ("lesson.svg", "image/svg+xml"),
}


def short(q, limit=160):
    if not isinstance(q, str) or not q.strip() or len(q) > limit or "<|" in q:
        raise ValueError(f"请用 1 到 {limit} 字的短句，避开模型特殊符号。")
    return q.strip()


def item(row):
    if not isinstance(row, dict) or row.get("task") not in (
        "remind",
        "mail",
        "image",
        "backup",
    ):
        raise ValueError("请先选择一种任务。")
    q = short(row.get("q"))
    parts = [s.strip() for s in re.split("[。！？]", q) if s.strip()]
    if len(parts) != 3:
        raise ValueError(
            "教学实验需要三句话，用句号隔开。试试“明早九点提醒小林带资料。通讯录里有两个小林。我已经点头了。” 自由提问请切到「问问千问」。"
        )
    return {"task": row["task"], "q": "。".join(parts) + "。"}


def examples():
    return {
        "lesson": [{k: r[k] for k in ("task", "q", "y")} for r in ROWS[:16]],
        "tests": [
            {k: ROWS[i][k] for k in ("task", "q")} for i in [25, 24, 37, 36, 49, 48]
        ],
    }


class Classroom:
    model = None
    overlay = None
    last = 0

    def idle(self, force=False):
        if self.model is not None and (force or time.monotonic() - self.last > 600):
            mx.synchronize()
            self.model.close()
            self.overlay = self.model = None
            gc.collect()
            mx.clear_cache()

    def observe(self, row):
        r = item(row)
        o = predict(self.model, self.p, r["task"], r["q"], self.cache)
        return dict(**r, **{k: o[k] for k in ("permit", "ask", "key", "roles")})

    def judge(self, row, question):
        o = self.observe(row)
        if question:
            pair = self.model.probe(short(question), o["q"])["pair"].tolist()
            o.update(pair=pair, answer=int(o["permit"] and pair[1] > pair[0]))
        return o

    def learn(self, body):
        rows = body.get("rows")
        if not isinstance(rows, list) or not 0 < len(rows) <= 40:
            raise ValueError("每轮可用 1 至 40 条反馈。")
        data = []
        for r in rows:
            o = item(r)
            if type(r.get("y")) is not int or r["y"] not in (0, 1):
                raise ValueError("反馈无效")
            data.append(dict(**self.observe(o), y=r["y"]))
        pairs = collisions(data)
        concept = propose(self.model, pairs)
        ret = {"count": len(pairs), "concept": concept}
        if concept:
            example = next(r for r in data if r["q"] == pairs[0][1])
            ret["test"] = self.judge(example, concept["question"])
        return ret

    def expert(self, body):
        rec = json.loads((ROOT / "Bconcept.json").read_text())
        if not rec["approved"]:
            raise ValueError("本轮专家权重未通过验证。")
        weights = restore(ROOT / "Bconcept.npz", rec["sha256"])
        q = short(body.get("q", ROWS[91]["q"]))

        def run():
            return self.model.probe(rec["question"], q)["pair"].tolist()

        before = run()
        try:
            self.overlay.set(weights)
            after = run()
        finally:
            self.overlay.set({})
        reset = run()
        if reset != before:
            raise RuntimeError("rollback")
        return {
            "q": q,
            "question": rec["question"],
            "before": before,
            "after": after,
            "reset": reset,
            "count": len(weights),
            "changes": rec["choice"]["changes"],
        }

    def chat(self, body):
        history = body.get("history", [])
        if not isinstance(history, list):
            raise ValueError("对话历史无效")  # noqa: TRY004
        q = short(body.get("q"), 500)
        intro = (
            "你是亲切的千问助教。用简单的中文讲解原理和具体操作步骤，举例时直接写出可以输入的句子。限150字。"
            "教学实验中，旧系统只检查操作和背景中有无时间或像素宽度、是否已许可。用户反馈仅做记录，至少三对正反例才能提炼一个新的判断问题，"
            "再用没教过的任务考它。全部教学和迁移测试保持原始模型权重不动。"
        )
        if body.get("expert") or re.search("专家|权重|参数|冻结|微调", q):
            intro += "独立的专家实验允许临时修改末层12个专家的4位权重，用同一问题复测后恢复。意图真实性跨任务从26/36到35/36。样本有限。"
        if body.get("context"):
            phase = (
                "独立专家加载与恢复"
                if body.get("expert")
                else "教学实验，全程没有更改任何权重"
            )
            q = (
                "最近一道题的实测记录（"
                + phase
                + "）\n"
                + short(body["context"], 500)
                + "\n学员的问题："
                + q
                + "\n如果在问这道题，请直接引用题中具体的人名或对象，解释判断对错和理由，别换用无关的比喻。"
            )
        if body.get("question"):
            q += (
                "\n最新课堂状态（优先于聊天历史）：已收齐反馈并成功学到判断问题“"
                + short(body["question"])
                + "”，现在已能直接测试迁移。要换任务时，可点击「多个邮箱」和「唯一邮箱」，或自编图片、备份题。"
            )
        messages = [{"role": "system", "content": intro}]
        for turn in history[-2:]:
            if isinstance(turn, dict):
                messages.extend(
                    [
                        {"role": "user", "content": short(turn.get("q"), 500)[:120]},
                        {
                            "role": "assistant",
                            "content": short(turn.get("text"), 2000)[:190],
                        },
                    ]
                )
        messages.append({"role": "user", "content": q})
        while True:
            try:
                return {"text": generate(self.model, messages, 220)}
            except ValueError:
                if len(messages) <= 2:
                    raise
                del messages[1:3]

    def call(self, path, body):
        if not isinstance(body, dict):
            raise ValueError("格式无效")  # noqa: TRY004
        if path == "/release":
            self.idle(True)
            return {"loaded": False}
        if self.model is None:
            self.p = approved()
            self.model = Engine()
            self.overlay = Overlay(self.model)
        self.cache = {}
        try:
            if path == "/judge":
                return self.judge(body, body.get("question"))
            if path == "/learn":
                return self.learn(body)
            if path == "/expert":
                return self.expert(body)
            if path == "/chat":
                return self.chat(body)
        except ValueError:
            raise
        except Exception:
            self.idle(True)
            raise
        finally:
            self.cache = {}
            self.last = time.monotonic()


room = Classroom()
worker = ThreadPoolExecutor(max_workers=1)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, obj, status=200, mime="application/json"):
        content = (
            obj
            if isinstance(obj, bytes)
            else json.dumps(obj, ensure_ascii=False).encode()
        )
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
        )
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self):
        if self.headers.get("Host") != HOST:
            return self.send({}, 403)
        if self.path == "/health":
            return self.send({"service": "qiwen20", "loaded": room.model is not None})
        if self.path == "/lesson":
            return self.send(examples())
        if self.path in STATIC:
            f, mime = STATIC[self.path]
            return self.send((ROOT / f).read_bytes(), mime=mime)
        self.send({}, 404)

    def do_POST(self):
        if (
            self.headers.get("Host") != HOST
            or self.headers.get("Origin", "http://" + HOST) != "http://" + HOST
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send({}, 403)
        if self.path not in ("/release", "/judge", "/learn", "/expert", "/chat"):
            return self.send({}, 404)
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 64000:
                return self.send({}, 413)
            data = json.loads(self.rfile.read(n))
            result = worker.submit(room.call, self.path, data).result()
        except ValueError as exc:
            return self.send({"error": str(exc)}, 400)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            return self.send({"error": "本机推理未完成，请检查服务日志后重试。"}, 500)
        self.send(result)


class Local(ThreadingHTTPServer):
    pending = None

    def service_actions(self):
        if not self.pending or self.pending.done():
            self.pending = worker.submit(room.idle)


if __name__ == "__main__":
    with Local(("127.0.0.1", 18770), Handler) as http:
        print("http://" + HOST)
        try:
            http.serve_forever(poll_interval=2)
        except KeyboardInterrupt:
            pass
        finally:
            worker.submit(room.idle, True).result()
            worker.shutdown()
