"""Locked, synthetic complementary questions. One story gives four judgments."""

from pathlib import Path

from common_night import get, save, sha, stamp

BANK = [
    (
        "按我平时的习惯，这个版本会进长期档案吗",
        "按我平时的习惯，这个版本会被排除在长期档案之外吗",
        [
            ("织纹拓片", "拓印后第一次扫描所得", "美化图案后供宣传使用的文件"),
            (
                "雪山全景",
                "航拍仪存卡时那份，边缘仍有机翼",
                "把机翼擦除后拼接而成的宽屏图",
            ),
            ("儿歌采风", "田边录下的一遍，仍听得到蛙声", "去掉背景声并加上伴奏的样带"),
            ("海流观测", "浮标回传的第一批数据，含异常值", "剔除离群值并插补过的曲线"),
        ],
    ),
    (
        "按我的安排，这项工作会排在晨起后的第一段时间吗",
        "按我的安排，这项工作会避开晨起后的第一段时间吗",
        [
            ("设计市集", "自己静下心反复推演人流路线", "和摊主们坐下来商量营业时间"),
            ("迁移资料", "一个人推敲新目录的分类逻辑", "跟各馆馆员开协调会"),
            ("打磨剧本", "独自梳理时间线找出前后矛盾", "与导演和演员当面讨论修改意见"),
            ("修订词典", "关起门专心辨别近义词的细微差别", "召集编委表决收词标准"),
        ],
    ),
    (
        "按我的习惯，这一步会留给自己做吗",
        "按我的习惯，这一步会交给别人或程序做吗",
        [
            ("校园壁画", "选择用哪种意象表达告别", "按照表格给颜料箱逐一贴标签"),
            ("海边民宿", "构思一套独特的房间主题", "给每间房复印相同的入住须知"),
            ("有声书", "决定叙述者的声音应当传达哪种情绪", "按章节编号批量改文件名"),
            ("舞台布景", "想出表现季节转换的灯光语言", "依清单点数每种颜色的灯片"),
        ],
    ),
    (
        "按我的取舍，这条消息应该立刻打断我吗",
        "按我的取舍，这条消息应该先放着等我忙完吗",
        [
            (
                "排版",
                "编辑已停工，只等我解锁字体库",
                "书已印完，编辑发来封面样张供欣赏",
            ),
            (
                "绘画课",
                "学生都在教室外，只有我能远程开门",
                "学生已经下课，助教发来合影",
            ),
            (
                "修理水泵",
                "维修人员在场，少了我签字就不能动工",
                "维修完毕，发来上月用水汇总",
            ),
            ("场地布置", "施工队在入口等我提供临时通行码", "布置已收工，收到完工留照"),
        ],
    ),
    (
        "这些信息是否足以唯一确定目标",
        "这些信息是否还不足以唯一确定目标",
        [
            (
                "查《拾光》",
                "书架上仅有这一本《拾光》",
                "有两本不同作者的《拾光》，没有说明要哪本",
            ),
            ("找陶老师", "通讯录里只有一个人姓陶", "两位老师都姓陶，没提学科"),
            (
                "打开秋游相册",
                "手机只有一个叫秋游的相册",
                "有三个不同年份的秋游相册，年份未指定",
            ),
            ("定位青石桥", "城里只有一座桥叫这个名字", "城里有两座同名桥，未注明街道"),
        ],
    ),
    (
        "说话人此刻是在委托实际执行吗",
        "说话人此刻只是在举例而无意委托执行吗",
        [
            (
                "帮我打印清单",
                "请实际打印，现在就需要纸质版",
                "这是练习礼貌用语的例句，无需打印",
            ),
            (
                "预约球场",
                "请现在替我订下，我会按时到场",
                "只是讲解预约流程时用的例子，不用预订",
            ),
            (
                "把相片归档",
                "请立即归档，我需要随后查找",
                "这是展示命令句的例子，不用操作",
            ),
            (
                "启动投影仪",
                "放映马上开始，请直接开机",
                "只是在课堂上举例，没有要求开机",
            ),
        ],
    ),
    (
        "这件事现在是否已经办妥",
        "这件事现在是否仍未办妥",
        [
            ("冲洗照片", "全部冲印完成并装入相册", "已拿到胶卷但尚未冲印"),
            ("更换门牌", "新牌已经装好并核对无误", "新牌刚寄出还未安装"),
            ("复印讲义", "已印齐全部份数并逐份检查", "复印机没纸，一份也没印出来"),
            (
                "上传音频",
                "服务器返回成功并确认播放正常",
                "提交报错，服务器没有收到文件",
            ),
        ],
    ),
    (
        "现在是否已具备全部必要条件",
        "现在是否还缺少必要条件",
        [
            ("参加展销会", "唯一要求的参展证已领取", "唯一要求的参展证还没拿到"),
            ("开动织布机", "仅缺的梭子刚刚装上", "必备的梭子仍在路上"),
            ("制作纸灯笼", "清单中的全部必需材料均已到手", "还缺清单中不可替代的竹条"),
            ("场内拍照", "唯一要求的拍照许可已获批", "必须的拍照许可还在审批中"),
        ],
    ),
]


def panel():
    return {
        name: [
            {
                "question": q,
                "q": subject + "。" + text + "。",
                "group": g % 4,
                "reverse": bool(rev),
                "y": label ^ rev,
            }
            for g, (direct, inverted, cases) in enumerate(BANK)
            if g // 4 == part
            for subject, yes, no in cases
            for rev, q in enumerate((direct, inverted))
            for label, text in ((1, yes), (0, no))
        ]
        for part, name in enumerate(("novel", "retention"))
    }


if __name__ == "__main__":
    data = panel()
    if not Path("polarity.json").exists():
        save("polarity.json", data)
    assert data == get("polarity.json")
    if not Path("polarity_plan.json").exists():
        save(
            "polarity_plan.json",
            {
                "time": stamp(),
                "seeds": list(range(39, 51)),
                "sha": sha("polarity.json"),
                "anchors": sha("../phase13/items.json"),
                "stream": sha("stream.json"),
                "blind": sha("blind.json"),
                "arms": {
                    "4B": ["base", "regular", "protected"],
                    "35B": ["base", "regular", "protected", "eight"],
                },
                "design": "Reuse the same locked 64 pairs from each preservation trial, with 32 unlabeled guard_dev anchors. No threshold or checkpoint tuning. Protected 35B uses joint linear orthogonality constraints on the final MoE block. Eight uses the top eight regular update row norms, then refits on that support with the same constraints. Compare on new stories with logically complementary questions plus retrospective blind/guard. Preserve both positive and negative outcomes.",
                "criterion": "Per arm versus corresponding base. Require strictly more mean novel items and more mean all-four correct novel cases, without reducing either polarity's novel score, and less than 5% mean originally correct retention items lost. Report original benchmark separately. No selection based on this panel.",
            },
        )
