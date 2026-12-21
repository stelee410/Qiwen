"""Self-contained, offline viewer of measured trials, including all errors."""

import json

from analyze import extra, first, read
from run import HERE, dump


def render():
    root = HERE / "first"
    stats = first(root)
    stats["additional"] = extra()
    dump(HERE / "first-results.json", stats)
    data = read(root / "episodes.json")
    records = {k: read(root / (k + ".json")) for k in "ABCD"}
    items = []
    for i, t in enumerate(data["trials"]):
        for j, (q, y) in enumerate(zip(data["queries"], t["gold"], strict=True)):
            group = {k: r["runs"][i]["pred"][j] for k, r in records.items()}
            rec = t["facts"].get(y["key"], {}).get("text")
            other = t["facts"].get(group["D"]["key"], {}).get("text")
            items.append(
                {
                    "q": q,
                    "h": i + 1,
                    "y": y,
                    "out": group,
                    "source": rec,
                    "returned": other,
                }
            )
    packet = {
        "stats": stats,
        "items": items,
        "iso": read(HERE / "isolated.json")["matches"],
    }
    html = (
        (HERE / "template.html")
        .read_text()
        .replace(
            "/*PAYLOAD*/",
            json.dumps(packet, ensure_ascii=False, separators=(",", ":")).replace(
                "<", "\\u003c"
            ),
        )
    )
    (HERE / "index.html").write_text(html)


if __name__ == "__main__":
    render()
