"""One local model journal. Only matching evidence is brought into the prompt."""

import json
import os
import sqlite3
import tempfile
from pathlib import Path

from memory import terms
from native20 import restore, store

from samples21 import ROOT

DB = ROOT.parents[2] / "work/phase12/qiwen.sqlite3"


class Journal:
    def __init__(self, file=DB):
        file.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(file)
        os.chmod(file, 0o600)
        self.db.executescript("""
        PRAGMA foreign_keys=ON;
        PRAGMA secure_delete=ON;
        CREATE TABLE IF NOT EXISTS notes(id INTEGER PRIMARY KEY AUTOINCREMENT,kind TEXT NOT NULL,q TEXT UNIQUE NOT NULL,detail TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS tokens(term TEXT,id INTEGER REFERENCES notes ON DELETE CASCADE,PRIMARY KEY(term,id));
        CREATE TABLE IF NOT EXISTS study(key TEXT PRIMARY KEY,token TEXT UNIQUE NOT NULL,data TEXT NOT NULL,digest TEXT,delta BLOB);
        """)

    def add(self, row):
        if row["kind"] not in ("M", "K", "S") or not row["save"]:
            return None
        with self.db:
            self.db.execute("DELETE FROM notes WHERE q=?", (row["q"],))
            idx = self.db.execute(
                "INSERT INTO notes(kind,q,detail) VALUES(?,?,?)",
                (row["kind"], row["q"], json.dumps(row, ensure_ascii=False)),
            ).lastrowid
            self.db.executemany(
                "INSERT INTO tokens VALUES(?,?)", [(t, idx) for t in terms(row["q"])]
            )
        return idx

    def recall(self, q):
        words = sorted(terms(q))[:100]
        if not words:
            return []
        sql = (
            "SELECT n.id,n.kind,n.q,COUNT(*) AS hits FROM tokens t JOIN notes n ON t.id=n.id WHERE n.kind IN ('K','M') AND term IN ("
            + ",".join("?" for _ in words)
            + ") GROUP BY n.id ORDER BY hits DESC,n.id DESC LIMIT 3"
        )
        return [
            {
                "id": idx,
                "kind": kind,
                "source": source,
                "keys": sorted(terms(source) & set(words)),
            }
            for idx, kind, source, _ in self.db.execute(sql, words)
        ]

    def notes(self):
        return [
            dict(**json.loads(d), id=i)
            for i, d in self.db.execute(
                "SELECT id,detail FROM notes ORDER BY id DESC LIMIT 80"
            )
        ]

    def forget(self, idx):
        if type(idx) is not int:
            raise ValueError("请指定记录。")
        with self.db:
            self.db.execute("DELETE FROM notes WHERE id=?", (idx,))

    def skill(self, idx):
        r = self.db.execute(
            "SELECT detail FROM notes WHERE id=? AND kind='S'", (idx,)
        ).fetchone()
        if not r:
            raise ValueError("请先教我一套名单整理方法。")
        return json.loads(r[0])["steps"]

    def keep(self, output, weights):
        # Save a sparse delta on disk. Retain no matrix copies in idle RAM.
        digest = blob = None
        if weights:
            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "delta.npz"
                digest = store(path, weights, "live")
                blob = path.read_bytes()
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO study VALUES(?,?,?,?,?)",
                (
                    output["key"],
                    output["token"],
                    json.dumps(output, ensure_ascii=False),
                    digest,
                    blob,
                ),
            )

    def latest(self):
        return {
            k: json.loads(d) for k, d in self.db.execute("SELECT key,data FROM study")
        }

    def load(self, token):
        row = self.db.execute(
            "SELECT data,digest,delta FROM study WHERE token=?", (token,)
        ).fetchone()
        if row is None:
            raise ValueError("学习记录已被替换或撤回，请刷新。")
        d, digest, blob = row
        rec = json.loads(d)["decision"]
        if rec["decision"] == "expert":
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "delta.npz"
                path.write_bytes(blob)
                return rec, restore(path, digest)
        return rec, {}

    def discard(self, token):
        with self.db:
            self.db.execute("DELETE FROM study WHERE token=?", (token,))

    def close(self):
        self.db.close()
