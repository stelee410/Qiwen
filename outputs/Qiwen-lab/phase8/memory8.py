"""Single owner, one MLX stream. Background work advances one step per idle tick."""

import hashlib
import io
import json
import sqlite3
import time

import numpy as np

from weights import INITIAL, SIGNATURE, bank, decode, encode, train


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def pack(z):
    s = io.BytesIO()
    np.savez(s, **z)
    return s.getvalue()


def unpack(blob):
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        return dict(z)


def eligible(reference, current, candidate):
    # Two 32-item validation sets. Never trade away aggregate retention.
    a, b, c = (
        np.array(x, bool).reshape(2, 32) for x in (reference, current, candidate)
    )
    return bool(
        c[0].sum() >= b[0].sum()
        and c[1].sum() >= b[1].sum()
        and c.sum() > b.sum()
        and (a[0] & ~c[0]).sum() <= 1
    )


class Ledger:
    def __init__(self, path):
        self.db = db = sqlite3.connect(path)
        db.executescript("""
        CREATE TABLE IF NOT EXISTS versions(id INTEGER PRIMARY KEY,parent INTEGER,blob BLOB,sha TEXT,items TEXT);
        CREATE TABLE IF NOT EXISTS head(id INTEGER PRIMARY KEY,signature TEXT,current INTEGER,revision INTEGER,pending INTEGER);
        CREATE TABLE IF NOT EXISTS lessons(key TEXT PRIMARY KEY,blob BLOB,sha TEXT);
        CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,info TEXT);
        """)
        with db:
            init = encode(INITIAL)
            db.execute(
                "INSERT OR IGNORE INTO versions VALUES(0,NULL,?,?,?)",
                (init, digest(init), "[]"),
            )
            db.execute("INSERT OR IGNORE INTO head VALUES(0,?,0,0,0)", (SIGNATURE,))
        if db.execute("SELECT signature FROM head").fetchone()[0] != SIGNATURE:
            raise ValueError("incompatible ledger")
        self.current()

    def current(self):
        version, rev = self.db.execute("SELECT current,revision FROM head").fetchone()
        return version, rev, self.state(version)

    def state(self, version):
        blob, sha = self.db.execute(
            "SELECT blob,sha FROM versions WHERE id=?", (version,)
        ).fetchone()
        if digest(blob) != sha:
            raise ValueError("checkpoint damaged")
        return decode(blob)

    def add(self, key, example):
        blob = pack(example)
        with self.db:
            row = self.db.execute(
                "SELECT sha FROM lessons WHERE key=?", (key,)
            ).fetchone()
            if row:
                if row[0] != digest(blob):
                    raise ValueError("conflicting feedback")
                return False
            self.db.execute(
                "INSERT INTO lessons VALUES(?,?,?)", (key, blob, digest(blob))
            )
            self.db.execute("UPDATE head SET revision=revision+1,pending=1")
        return True

    def pending(self):
        return bool(self.db.execute("SELECT pending FROM head").fetchone()[0])

    def examples(self):
        out = {}
        for key, blob, sha in self.db.execute(
            "SELECT key,blob,sha FROM lessons ORDER BY rowid"
        ):
            if digest(blob) != sha:
                raise ValueError("lesson damaged")
            out[key] = unpack(blob)
        return out

    def finish(self, version, rev, state, keys, info):
        with self.db:
            if not self.db.execute(
                "UPDATE head SET revision=revision+1,pending=0 WHERE current=? AND revision=?",
                (version, rev),
            ).rowcount:
                raise RuntimeError("superseded")
            if info["accepted"]:
                blob = encode(state)
                new = self.db.execute(
                    "INSERT INTO versions(parent,blob,sha,items) VALUES(?,?,?,?)",
                    (version, blob, digest(blob), json.dumps(keys)),
                ).lastrowid
                self.db.execute("UPDATE head SET current=?", (new,))
            self.db.execute("INSERT INTO events(info) VALUES(?)", (json.dumps(info),))

    def rollback(self, discard_only=False):
        with self.db:
            row = self.db.execute(
                "SELECT parent FROM versions JOIN head ON versions.id=head.current"
            ).fetchone()
            parent = self.current()[0] if discard_only else row[0]
            if parent is None:
                return False
            self.state(parent)
            keep = json.loads(
                self.db.execute(
                    "SELECT items FROM versions WHERE id=?", (parent,)
                ).fetchone()[0]
            )
            for (key,) in self.db.execute("SELECT key FROM lessons").fetchall():
                if key not in keep:
                    self.db.execute("DELETE FROM lessons WHERE key=?", (key,))
            self.db.execute(
                "UPDATE head SET current=?,revision=revision+1,pending=0", (parent,)
            )
            self.db.execute(
                "INSERT INTO events(info) VALUES(?)",
                (json.dumps({"rollback": parent}),),
            )
            return True

    def close(self):
        self.db.close()


class Coach:
    def __init__(self, rt, path, reference=None):
        self.rt = rt
        self.log = Ledger(path)
        self.val = rt.groups["old_val"] + rt.groups["new_val"]
        self.reference = reference if reference is not None else self.score(INITIAL)
        self.job = None
        self.preview = None
        self.start()

    def score(self, state):
        return [
            self.rt.correct(i, p)
            for i, p in zip(self.val, self.rt.evaluate(self.val, state), strict=True)
        ]

    def teach(self, key, example):
        # Only make the temporary patch available to the explicit preview.
        current = self.log.current()[2]
        candidate = train(current, [example])
        added = self.log.add(key, example)
        if added:
            self.preview = candidate
            self.job = None
        return added

    def start(self):
        if self.log.pending():
            self.job = self.review()

    def tick(self, busy=False):
        if busy or self.job is None:
            return None
        try:
            return next(self.job)
        except StopIteration as stop:
            self.job = None
            self.preview = None
            return stop.value

    def review(self):
        version, rev, current = self.log.current()
        examples = self.log.examples()
        if not examples:
            return {"empty": True}
        t = time.perf_counter()
        candidate = train(current, [self.rt.anchor, *examples.values()])
        fit = time.perf_counter() - t
        yield "fit"
        scores = []
        for state in (current, candidate):
            adapter = bank(state)
            ok = []
            for i in self.val:
                ok.append(self.rt.correct(i, self.rt.one(i, adapter)))
                yield "check"
            scores.append(ok)
        a, b = scores
        info = {
            "version": version,
            "count": len(examples),
            "fit_s": fit,
            "old": [sum(a[:32]), sum(b[:32])],
            "new": [sum(a[32:]), sum(b[32:])],
            "lost_old": sum(x and not y for x, y in zip(self.reference[:32], b[:32])),
            "accepted": eligible(self.reference, a, b),
        }
        self.log.finish(version, rev, candidate, list(examples), info)
        return info

    def undo(self, discard_only=False):
        changed = self.log.rollback(discard_only)
        if changed:
            self.job = self.preview = None
        return changed
