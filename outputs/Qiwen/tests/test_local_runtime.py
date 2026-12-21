import json
import unittest
from unittest.mock import Mock, patch

from engine import Engine, Interrupted
from local_runtime import LocalRuntime, decode, request_messages


def event(delta, finish=None):
    return (
        b"data: "
        + json.dumps(dict(choices=[dict(delta=delta, finish_reason=finish)])).encode()
    )


def part(name="", args=""):
    return dict(tool_calls=[dict(index=0, function=dict(name=name, arguments=args))])


class StreamTests(unittest.TestCase):
    def test_roundtrip_call(self):
        events = [
            event(part("calculate", '{"x":')),
            event(part(args="9}"), "tool_calls"),
            b"data: [DONE]",
        ]
        _, calls, _ = decode(events, ["calculate"], lambda: None, Mock())
        messages = [
            dict(role="assistant", tool_calls=calls),
            dict(role="tool", tool_name="calculate", content="9"),
        ]
        ask, reply = request_messages(messages)
        self.assertEqual(ask["tool_calls"][0]["id"], reply["tool_call_id"])
        self.assertEqual(
            json.loads(ask["tool_calls"][0]["function"]["arguments"]), {"x": 9}
        )
        self.assertNotIn("tool_name", reply)
        self.assertIn("tool_name", messages[1])

    def test_invalid_calls(self):
        for events in [
            [event(part("clock"), "length"), b"data: [DONE]"],
            [event(part("unknown"), "tool_calls"), b"data: [DONE]"],
            [event(part("clock", "[]"), "tool_calls"), b"data: [DONE]"],
            [event(part("clock"), "tool_calls")],
        ]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                decode(events, ["clock"], lambda: None, Mock())

    def test_text_stream(self):
        update = Mock()
        self.assertEqual(
            decode(
                [
                    event({"content": "天"}),
                    event({"content": "晴"}, "stop"),
                    b"data: [DONE]",
                ],
                [],
                lambda: None,
                update,
            )[:2],
            ("天晴", []),
        )
        update.assert_called_with("天晴")


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        self.rt = LocalRuntime()
        self.addCleanup(self.rt.close)
        self.publish = Mock()

        def boot(_):
            self.rt.proc = Mock()
            self.rt.proc.poll.return_value = None

        self.rt.boot = Mock(side_effect=boot)
        self.rt.request = Mock(return_value="ok")

    def generate(self):
        return self.rt.generate([], 10, None, False, lambda: None, self.publish)

    @patch(
        "local_runtime.read_memory",
        side_effect=[(4000, 5000, 8210), (4000, 5000, 5100)],
    )
    def test_retry_once(self, _):
        self.assertEqual(self.generate(), "ok")
        self.assertEqual(self.rt.boot.call_count, 2)
        self.assertEqual(self.rt.snapshot()["cache"], 0)
        self.assertEqual(self.rt.snapshot()["peak"], 8210)
        self.publish.assert_called_once_with("")
        self.rt.release()
        self.assertEqual(self.rt.snapshot()["current"], 0)
        self.assertTrue(self.rt.cold)

    @patch("local_runtime.read_memory", return_value=(8300, 5000, 5500))
    def test_fail_closed(self, _):
        for _ in range(2):
            with self.assertRaises(RuntimeError):
                self.generate()
        self.assertEqual(self.rt.snapshot()["overruns"], 2)
        self.assertEqual(self.rt.boot.call_count, 2)
        self.assertIsNone(self.rt.proc)
        with self.assertRaises(ValueError):
            self.rt.release()

    def test_interrupt_is_not_retried(self):
        self.rt.request.side_effect = Interrupted
        with self.assertRaises(Interrupted):
            self.generate()
        self.assertEqual(self.rt.request.call_count, 1)
        self.assertFalse(self.rt.cold)

    def test_release_only_when_idle(self):
        e = Engine(":memory:", "test", start=False, runtime=self.rt)
        self.addCleanup(e.db.close)
        e.action("release", {})
        e.action("job", dict(text="test"))
        with self.assertRaises(ValueError):
            e.action("release", {})
        e.bg.clear()
        e.live = ("review", 1)
        with self.assertRaises(ValueError):
            e.action("release", {})

    def test_child_exit_clears_current_but_retains_peak(self):
        self.rt.boot(None)
        self.rt.stats.update(current=4900, rss=4800, peak=5200, mode="限缓存")
        self.rt.proc.poll.return_value = 1
        self.rt.sample()
        self.assertEqual(self.rt.snapshot()["mode"], "待加载")
        self.assertEqual(self.rt.snapshot()["current"], 0)
        self.assertEqual(self.rt.snapshot()["peak"], 5200)

    def test_invalid_response_never_retried(self):
        self.rt.request.side_effect = ValueError("invalid tool")
        with self.assertRaises(ValueError):
            self.generate()
        self.rt.request.assert_called_once()
        self.assertEqual(self.rt.snapshot()["overruns"], 0)

    def test_close_prevents_reload(self):
        self.rt.close()
        with self.assertRaises(RuntimeError):
            self.generate()
        self.rt.boot.assert_not_called()

    def test_local_profiles(self):
        small = LocalRuntime(four=True)
        self.addCleanup(small.close)
        for rt, model, budget, cache in [
            (small, "qwen3.5:4b", 4096, 128),
            (self.rt, "qwen3.5:9b", 8192, 512),
        ]:
            state = rt.snapshot()
            self.assertEqual(rt.model, model)
            self.assertEqual((state["budget"], state["cache"]), (budget, cache))
            self.assertEqual((state["slots"], state["context"]), (1, 8192))
        self.assertNotEqual(small.digest, self.rt.digest)
        self.assertNotEqual(small.weights, self.rt.weights)

    def test_small_override(self):
        rt = LocalRuntime(3456, four=True)
        self.addCleanup(rt.close)
        self.assertEqual(rt.snapshot()["budget"], 3456)
        self.assertEqual(rt.snapshot()["cache"], 128)

    def test_limits(self):
        for n in [100, 131073]:
            with self.assertRaises(ValueError):
                LocalRuntime(n)
