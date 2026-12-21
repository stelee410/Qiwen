"""Owned macOS llama-server. One slot, bounded history, monitored soft budget."""

import ctypes
import hashlib
import http.client
import json
import secrets
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

BINARY = Path("/Applications/Ollama.app/Contents/Resources/llama-server")
DIGEST = "02d45dc1cf451ba2475ac33b301c2dd8f985abe4c182ce04a1f2f5bf0260278d"
WEIGHTS = Path(__file__).resolve().parents[2] / "work/follow/q9.gguf"
DIGEST4 = "81fb60c7daa80fc1123380b98970b320ae233409f0f71a72ed7b9b0d62f40490"
WEIGHTS4 = Path.home() / ".ollama/models/blobs" / ("sha256-" + DIGEST4)
HOST = "127.0.0.1"


def read_memory(pid):
    # Darwin rusage_info_v4: resident bytes, current and lifetime physical footprint.
    buf = (ctypes.c_uint64 * 48)()
    if ctypes.CDLL(None).proc_pid_rusage(pid, 4, ctypes.byref(buf)):
        raise ProcessLookupError(pid)
    return tuple(round(buf[i] / 2**20, 2) for i in (8, 9, 30))


def request_messages(messages):
    """Convert Ollama-style tool records to the paired OpenAI call/result protocol."""
    result = []
    pending = []
    for m in messages:
        row = dict(m)
        if m.get("tool_calls"):
            row["tool_calls"] = []
            for c in m["tool_calls"]:
                key = c["id"]
                pending.append(key)
                f = c["function"]
                row["tool_calls"].append(
                    dict(
                        id=key,
                        type="function",
                        function=dict(
                            name=f["name"],
                            arguments=json.dumps(f["arguments"], ensure_ascii=False),
                        ),
                    )
                )
        if m["role"] == "tool":
            row.pop("tool_name", None)
            row["tool_call_id"] = pending.pop(0)
        result.append(row)
    return result


def decode(stream, allowed, check, publish):
    start = time.monotonic()
    answer = ""
    calls = {}
    finish = None
    usage = {}
    timings = {}
    done = False
    for raw in stream:
        check()
        if not raw.startswith(b"data:"):
            continue
        data = raw[5:].strip()
        if data == b"[DONE]":
            done = True
            break
        event = json.loads(data)
        if event.get("error"):
            raise ValueError("本机推理失败，请缩短上下文后重试")
        timings = event.get("timings") or timings
        usage = event.get("usage") or usage
        for item in event.get("choices", []):
            finish = item.get("finish_reason") or finish
            delta = item.get("delta") or {}
            if delta.get("content"):
                answer += delta["content"]
                publish(answer)
            for part in delta.get("tool_calls", []):
                idx = part.get("index", 0)
                row = calls.setdefault(idx, {"name": "", "args": "", "id": ""})
                f = part.get("function") or {}
                row["id"] = part.get("id") or row["id"]
                row["name"] += f.get("name") or ""
                row["args"] += f.get("arguments") or ""
    if not done or not finish:
        raise ValueError("本机推理流未完整结束")
    if calls and (finish == "length" or len(calls) > 3):
        raise ValueError("工具调用不完整或数量超限")
    parsed = []
    for idx, row in sorted(calls.items()):
        if row["name"] not in allowed:
            raise ValueError("模型选择了本轮未提供的工具")
        args = json.loads(row["args"] or "{}")
        if not isinstance(args, dict):
            raise ValueError("工具参数无效")
        parsed.append(
            {
                "id": row["id"] or "call_" + secrets.token_hex(6),
                "function": {"name": row["name"], "arguments": args},
            }
        )
    count = usage.get("completion_tokens", timings.get("predicted_n", 0))
    rate = timings.get("predicted_per_second") or count / max(
        time.monotonic() - start, 0.001
    )
    return (
        answer.strip(),
        parsed,
        dict(
            tokens=count,
            prompt_tokens=usage.get("prompt_tokens"),
            tps=round(rate, 1),
            limited=finish == "length",
        ),
    )


class LocalRuntime:
    temperature = 0.2

    def __init__(self, budget=None, *, four=False):
        self.model = "qwen3.5:4b" if four else "qwen3.5:9b"
        self.weights = WEIGHTS4 if four else WEIGHTS
        self.digest = DIGEST4 if four else DIGEST
        if budget is None:
            budget = 4096 if four else 8192
        if not 1024 <= budget <= 131072:
            raise ValueError("内存预算须为 1024 至 131072 MiB")
        self.budget = budget
        self.proc = None
        self.cold = False
        self.closed = False
        self.verified = None
        self.tripped = threading.Event()
        self.lock = threading.RLock()
        self.sampling = threading.Lock()
        self.monitor = None
        self.halt = threading.Event()
        self.stats = dict(
            backend="local",
            budget=budget,
            slots=1,
            context=8192,
            cache=128 if four else 512,
            checkpoints=1,
            current=0,
            rss=0,
            peak=0,
            starts=0,
            overruns=0,
            mode="待加载",
        )
        self.blocked = False

    def snapshot(self):
        return self.stats.copy()

    def sample(self):
        with self.sampling:
            self._sample()

    def _sample(self):
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is not None:
            self.stats.update(current=0, rss=0)
            if not self.tripped.is_set():
                self.stats["mode"] = "待加载"
            return
        try:
            rss, physical, lifetime = read_memory(proc.pid)
        except ProcessLookupError:
            return
        self.stats.update(
            rss=rss, current=physical, peak=max(self.stats["peak"], lifetime, rss)
        )
        if max(lifetime, rss) > self.budget and not self.tripped.is_set():
            self.stats["overruns"] += 1
            self.stats["mode"] = "超出预算"
            self.tripped.set()
            proc.terminate()

    def watch(self):
        while not self.halt.wait(0.08):
            self.sample()

    def stop(self):
        self.halt.set()
        if self.monitor:
            self.monitor.join()
        self.monitor = None
        p, self.proc = self.proc, None
        if p is not None:
            if p.poll() is None:
                p.terminate()
            try:
                p.wait(4)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        self.stats.update(current=0, rss=0)

    def release(self):
        with self.lock:
            if self.closed or self.blocked:
                raise ValueError("模型已停止")
            self.stop()
            self.stats["mode"] = "待加载"

    def close(self):
        with self.lock:
            self.closed = True
            self.stop()
            self.stats["mode"] = "已停止"

    def validate(self):
        if not BINARY.is_file() or not self.weights.is_file():
            raise ValueError("找不到本机 llama-server 或对应的千问文本权重")
        stat = self.weights.stat()
        key = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        if self.verified != key:
            with self.weights.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != self.digest:
                    raise ValueError("模型权重校验不通过，未加载")
            self.verified = key

    def extra_flags(self):
        # The workbench never loads experimental adapters.
        return ()

    def boot(self, check):
        self.stop()
        self.stats["mode"] = "加载中"
        self.validate()
        with socket.socket() as s:
            s.bind((HOST, 0))
            self.port = s.getsockname()[1]
        self.token = secrets.token_hex(32)
        self.headers = {
            "Authorization": "Bearer " + self.token,
            "Content-Type": "application/json",
        }
        with tempfile.TemporaryDirectory() as td:
            key = Path(td) / "key"
            key.write_text(self.token + "\n")
            flags = [
                str(BINARY),
                "--model",
                str(self.weights),
                "--host",
                HOST,
                "--port",
                str(self.port),
                "--api-key-file",
                str(key),
                "--offline",
                "--no-webui",
                "--no-mmproj",
                "--load-mode",
                "none",
                "-np",
                "1",
                "-c",
                "8192",
                "-b",
                "512",
                "-ub",
                "512",
                "--cache-ram",
                str(self.stats["cache"]),
                "--ctx-checkpoints",
                str(self.stats["checkpoints"]),
                "--no-kv-unified",
                "--reasoning-budget",
                "0",
                *self.extra_flags(),
                "--log-verbosity",
                "4",
            ]
            self.proc = subprocess.Popen(
                flags,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self.stats["starts"] += 1
            self.halt.clear()
            self.monitor = threading.Thread(target=self.watch, daemon=True)
            self.monitor.start()
            for _ in range(600):
                if self.proc.poll() is not None:
                    raise RuntimeError("本机推理进程退出")
                check()
                c = http.client.HTTPConnection(HOST, self.port, timeout=0.5)
                try:
                    c.request("GET", "/props", headers=self.headers)
                    with c.getresponse() as res:
                        if res.status == 200:
                            props = json.load(res)
                            if (
                                props.get("total_slots") != 1
                                or props.get("default_generation_settings", {}).get(
                                    "n_ctx"
                                )
                                != 8192
                            ):
                                raise RuntimeError("未确认单槽上下文")
                            self.stats["mode"] = "无缓存" if self.cold else "限缓存"
                            return
                except (OSError, http.client.HTTPException):
                    pass
                finally:
                    c.close()
                time.sleep(0.1)
            raise TimeoutError("本机推理服务启动超时")

    def generate(self, messages, limit, tools, review, check, publish):
        # Only inference is retried. Engine executes tools after the whole stream validates.
        with self.lock:
            while True:
                check()
                if self.closed or self.blocked:
                    raise RuntimeError("服务已停止或内存不足，请检查预算后重启")
                try:
                    if not self.tripped.is_set() and (
                        not self.proc or self.proc.poll() is not None
                    ):
                        try:
                            self.boot(check)
                        except BaseException:
                            self.stop()
                            self.stats["mode"] = "待加载"
                            raise
                    if not self.tripped.is_set():
                        result = self.request(
                            messages, limit, tools, review, check, publish
                        )
                        self.sample()
                        if not self.tripped.is_set():
                            return result
                except (OSError, http.client.HTTPException, ValueError, RuntimeError):
                    if not self.tripped.is_set():
                        raise
                self.stop()
                if self.cold:
                    self.blocked = True
                    self.stats["mode"] = "内存不足"
                    raise RuntimeError("关闭缓存后仍超出内存预算，已停止推理")
                self.cold = True
                self.stats.update(cache=0, checkpoints=0, mode="回收缓存")
                self.tripped.clear()
                publish("")

    def request(self, messages, limit, tools, review, check, publish):
        payload = dict(
            model=self.model,
            messages=request_messages(messages),
            stream=True,
            stream_options={"include_usage": True},
            temperature=0 if review else self.temperature,
            max_tokens=limit,
            cache_prompt=True,
            chat_template_kwargs={"enable_thinking": False},
        )
        if review:
            payload["response_format"] = {"type": "json_object"}
        if tools:
            payload["tools"] = tools
        c = http.client.HTTPConnection(HOST, self.port, timeout=180)
        try:
            c.request("POST", "/v1/chat/completions", json.dumps(payload), self.headers)
            with c.getresponse() as r:
                if r.status != 200:
                    raise ValueError(f"本机模型返回 HTTP {r.status}，请检查上下文长度")
                return decode(
                    r, {t["function"]["name"] for t in (tools or [])}, check, publish
                )
        finally:
            c.close()
