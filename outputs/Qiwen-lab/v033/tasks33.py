import bench32 as b
import transfer32

PROMPTS = [
    (
        "course2048",
        "写一份面向中学生的完整天文观测实习教材。依次讲解星图、天球坐标、四季星空、月相、行星运动、食现象、望远镜、光污染、观测记录、分析误差。每章包含原理、操作步骤、数据示例、常见错误、两道练习与详细解答，每章至少八百字。直接从第一章开始连续写完十章。",
        2048,
    ),
    (
        "code4096",
        "Implement a complete production-quality Python package for a local public library circulation simulator. Write every file in full, including domain models, SQLite schema and migrations, transactions, catalog search, lending, hold queues, late fees, reporting, CSV import and export, an argparse CLI with all commands, and at least 40 detailed unittest integration tests. Include type hints, explanatory docstrings and examples for every public method. Deliver at least 800 lines of code in a single answer, without placeholders or omissions. Start with the implementation.",
        4096,
    ),
]


def tasks(tok, suite):
    if suite == "long":
        for name, p, n in PROMPTS:
            yield name, b.chat(tok, p), n, None
    elif suite == "regress":
        yield from b.tasks(tok, "trial")
        yield from transfer32.items(tok, "holdout")
        yield from b.tasks(tok, "regress")
    else:
        yield from b.tasks(tok, suite)
