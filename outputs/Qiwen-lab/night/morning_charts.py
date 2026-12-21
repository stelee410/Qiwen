"""Export two verified dashboard figures for the final local report."""

import re
from pathlib import Path
from xml.etree import ElementTree

from common_night import get, write


def figure(label):
    charts = re.findall(r"<svg.*?</svg>", Path("night.html").read_text(), re.DOTALL)
    (chart,) = [svg for svg in charts if label in svg]
    return chart.split(">", 1)[1].removesuffix("</svg>")


def export():
    a, b = get("summary.json")["stable"][::10]
    assert b[0] == 1000
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="878" viewBox="0 0 1000 878" font-family="PingFang SC, sans-serif" font-size="17" fill="#303650">
    <title>栖问夜研 · 千轮教学迁移及短文本生成</title>
    <rect width="1000" height="878" fill="#f3f5fa"/>
    <rect x="16" y="16" width="968" height="425" rx="20" fill="white"/>
    <text x="44" y="60" font-size="25" font-weight="bold">35B 只靠权重续学，换个问法还能答对吗？</text>
    <text x="44" y="98" fill="#0d7b69" font-weight="bold">● 课堂问法　{float(a[2]):g} → {float(b[2]):g} 道</text>
    <text x="368" y="98" fill="#5846cc" font-weight="bold">● 换个问法　{float(a[3]):g} → {float(b[3]):g} 道</text>
    <g transform="translate(42,112)">{figure("同问法答对数、换问法答对数")}</g>
    <text x="44" y="410" fill="#5b607b">横轴为教学轮次，纵轴为 32 条未教事实的答对数。取两种题序的均值。</text>
    <rect x="16" y="457" width="968" height="405" rx="20" fill="white"/>
    <text x="44" y="503" font-size="25" font-weight="bold">加载增量后，短文本生成的速度和内存</text>
    <g transform="translate(44,530)">{figure("加载增量后不同配置的解码速度和峰值内存")}</g>
    <text x="44" y="834" fill="#5b607b">单路运行，每题最多 96 个 token。内存为出厂与更新两档共用的进程峰值。两款模型后端不同。</text>
    </svg>"""
    ElementTree.fromstring(svg)
    write("morning.svg", svg)


if __name__ == "__main__":
    export()
