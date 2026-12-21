"""Online writer. No clock, simulator labels, switch points, tests or future observations."""

from collections import OrderedDict
import numpy as np
from network import softmax

ARMS = ("shared", "direct", "unique", "locked", "naive", "auto", "teacher")


class Writer:
    def __init__(self, arm, w, eta):
        assert arm in ARMS
        self.w = w.copy()
        self.arm = arm
        self.eta = eta
        self.recent = OrderedDict()

    def observe(self, m, x, base, y, *, verified=None):
        p = softmax(base + x @ self.w)
        delta = -p
        delta[y] += 1
        gradient = self.eta * np.outer(x, delta)
        if self.arm != "shared":
            first = 5 * (m.light + 1)
            gradient[:first] = 0
            gradient[first + 5 :] = 0
        # A root can appear with many different wordings. A newer version replaces it.
        key = (m.light, int(x[:5].argmax()))
        count = 0
        reason = "write"
        if self.arm == "locked":
            reason = "lock"
        elif self.arm == "teacher":
            assert verified is not None
            if not verified:
                reason = "teacher"
        elif self.arm in ("auto", "naive", "unique"):
            old = self.recent.get(m.source)
            if self.arm != "naive" and old and old[0] >= m.version:
                reason = "duplicate"
            else:
                if self.arm == "naive":
                    source = object()
                else:
                    source = m.source
                    self.recent.pop(source, None)
                self.recent[source] = (m.version, key, y)
                if len(self.recent) > 64:
                    self.recent.popitem(last=False)
                last = [a for _, k, a in self.recent.values() if k == key][-4:]
                count = last.count(y)
                if self.arm != "unique":
                    if count < 3:
                        reason = "wait"
                    elif p[y] >= 0.85:
                        reason = "confident"
        if reason == "write":
            self.w += gradient
        return reason, count, int(p.argmax()), float(p[y])
