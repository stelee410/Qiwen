"use strict";
const $ = (s) => document.querySelector(s),
  feed = $("#feed"),
  input = $("#input"),
  dialog = $("dialog"),
  action = $("#action");
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const icon = (id) => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>';
const btn = (label, id, cls = "soft") =>
  '<button type="button" class="' +
  cls +
  '" data-do="' +
  id +
  '">' +
  label +
  "</button>";
const chip = (label, id) => btn(label, id, "chip");
const wrap = (h, cls = "actions") => '<div class="' + cls + '">' + h + "</div>";
const avatar = '<svg class="avatar"><use href="#bot"/></svg>';
const intro = (t, p) =>
  wrap(avatar + "<div><h3>" + t + "</h3><p>" + p + "</p></div>", "intro");
const bot = (name, h) =>
  wrap(avatar + wrap(wrap(name, "speaker") + h, "reply"), "entry");
const user = (t) => wrap(esc(t), "user");
const note = (t) => '<p class="note">' + t + "</p>";
const details = (title, h) =>
  "<details><summary>" + title + "</summary>" + h + "</details>";
const line = (name, m) =>
  '<div class="line"><span>' +
  name +
  '</span><progress aria-label="' +
  name +
  '" value="' +
  m.hits +
  '" max="' +
  m.n +
  '"></progress><b>' +
  m.hits +
  " / " +
  m.n +
  "</b></div>";
const answer = (y) => (y ? "继续" : "暂缓");
const choices = { concept: "只用概念", expert: "调整专家", wait: "继续观察" };
const vote = { A: "保留概念", B: "试调专家", C: "补充教学", "?": "暂缓" };
const courses = ["A", "B", "C", "D"];
let items,
  examples,
  mode = "decide",
  key = "B",
  journal = { notes: [], runs: {} },
  result = null,
  progress = "",
  busy = false,
  step = 0,
  counts = 8,
  train = [],
  talk = [],
  experiences = [],
  draft = {},
  probes = [],
  skillId = null;
const descriptions = [
  "目标是否唯一",
  "分清演示与委托",
  "避免重复办理",
  "检查准备情况",
];
const prompts = [
  "记忆和知识有什么区别？",
  "为什么需要独立复核？",
  "怎么理解这次实验的错题？",
];
const tips = {
  decide: [
    [
      "选一组对照",
      "每对只改一句背景。你可以直接用预设题，也可以修改原话，告诉千问哪一条该继续、哪一条要暂缓。",
    ],
    [
      "让模型提出概念",
      "至少 3 对才能提问。用教学题检查问题的方向，有时回答“是”恰好说明应该停下。",
    ],
    [
      "决定要不要改权重",
      "先做 8 道验证题。若概念已经够用，就不动专家。仍有重复错误且教满 8 对，才考虑隔离试调。另用 8 题复核。",
    ],
    [
      "用新任务考试",
      "方法选定后，再考 12 道题。看「只加概念」与「最终选择」相差几题，点开错题再写一句自己的测试。",
    ],
  ],
  kinds: [
    [
      "记忆 · 我经历过什么",
      "经历、偏好、约定只描述具体情境。试着给项目起名，再用关键词把原话找回来。",
    ],
    [
      "知识 · 什么规律成立",
      "可以跨情境复用的陈述。保留来源，尚未核实的内容仍标为待核实。",
    ],
    [
      "技能 · 我学会怎么做",
      "教一次有顺序的做法，再给一份新名单。看每一步的输出，检查方法能否复用。",
    ],
    [
      "工具 · 我现在需要什么",
      "一次性调用计算器或时钟。技能决定怎样做，工具提供一种具体能力。结果不自动写进记忆。",
    ],
  ],
  chat: [
    ["问原理", "试着问“为什么有时只学概念就够了？”"],
    ["问这次实验", "助教可以引用最近选中课程的分数。用实际记录核对解释。"],
    [
      "回忆你教过的事",
      "直接问“这个项目叫什么？”。每次只取最多三条匹配的原文。",
    ],
  ],
};
function guide() {
  const list = tips[mode];
  $("#progress").textContent =
    mode === "decide" ? "第 " + (step + 1) + " / 4 步" : "一份记忆";
  $("#guide").innerHTML =
    '<div class="cover"><small>第 02 课</small><h3>' +
    { decide: "何时改权重？", kinds: "我学到了什么", chat: "和千问探讨" }[
      mode
    ] +
    "</h3></div>" +
    wrap(
      list
        .map(([title, body], i) =>
          wrap(
            btn(
              '<span class="num">' + (i + 1) + "</span>" + title,
              "step" + i,
              "",
            ) + (i === step ? "<p>" + body + "</p>" : ""),
            "step " + (step === i ? "selected" : ""),
          ),
        )
        .join(""),
      "steps",
    ) +
    wrap(
      "<b>" +
        icon("bulb") +
        "观察重点</b><p>" +
        {
          decide:
            "多答对一道题值得改参数吗？再看有没有把之前答对的题改错，以及错放行了几次。",
          kinds: "一个模型只有一份记忆。这里区分的是同一条经验该怎么用。",
          chat: "生成的解释可能有误，以原话和逐题实测结果为准。",
        }[mode] +
        "</p>",
      "tip",
    );
}
function paired(r) {
  const a = r[0].q.split("。"),
    b = r[1].q.split("。");
  return [a, b]
    .map((p, i) =>
      wrap(
        "<b>" +
          answer(1 - i) +
          "</b><span>" +
          p
            .filter(Boolean)
            .map(
              (t) =>
                ((i ? a : b).includes(t)
                  ? esc(t)
                  : "<mark>" + esc(t) + "</mark>") + "。",
            )
            .join("") +
          "</span>",
        "example " + (i ? "stop" : ""),
      ),
    )
    .join("");
}
const symbols = [
  '<circle cx="12" cy="8" r="4"/><path d="M4 21v-2c0-6 16-6 16 0v2"/>',
  '<path d="M4 16V6l16-3v16L4 16ZM8 17l2 5h4l-2-4M4 9H2v5h2"/>',
  '<path d="M4 9h11a5 5 0 1 1 0 10H9M8 4 3 9l5 5"/>',
  '<rect x="3" y="5" width="18" height="16" rx="3"/><path d="m8 13 3 3 5-6M8 3v4m8-4v4"/>',
];
function start() {
  return (
    intro(
      "先学概念，什么时候还要调专家？",
      "先教它一组容易混淆的例子，再看它会保留概念、调整专家，还是需要更多反馈。",
    ) +
    wrap(
      courses
        .map((k, i) =>
          btn(
            '<span class="tile"><svg viewBox="0 0 24 24">' +
              symbols[i] +
              "</svg></span><span><b>" +
              esc(items[k].title) +
              "</b><small>" +
              descriptions[i] +
              "</small></span>" +
              (key === k
                ? '<span class="tick">' + icon("check") + "</span>"
                : ""),
            "pick" + k,
            key === k ? "active" : "",
          ),
        )
        .join(""),
      "grid",
    ) +
    wrap(
      wrap(
        "<b>教学对照 · 第 1 对</b>" + btn("查看与修改", "edit", "muted"),
        "row",
      ) +
        paired(train) +
        "<small>高亮处是唯一改变的条件。每次教学只研究这一个条件。</small>",
      "choice",
    ) +
    wrap(
      '<label>教学量 <select id="amount" aria-label="教学对数">' +
        [1, 3, 8]
          .map(
            (n) =>
              "<option " +
              (n === counts ? "selected" : "") +
              ' value="' +
              n +
              '">' +
              n +
              " 对</option>",
          )
          .join("") +
        "</select></label>" +
        btn("开始现场学习 " + icon("next"), "run", "primary") +
        (journal.runs[key] ? btn("上次结果", "last") : "") +
        btn("查看实验记录", "report", "muted"),
    ) +
    note(
      counts === 1
        ? "一对只能检查样例，证据不足时无需加载模型。"
        : "千问会重新提炼问题并实测。完整一轮约需几十秒，通过后会替换本课旧记录，原始模型文件保持不变。",
    )
  );
}
function decision(d) {
  const a = d.audit,
    t = d.trial;
  return (
    wrap(
      '<div class="summaryhead"><h3>' +
        choices[d.decision] +
        "</h3><b>" +
        d.changes.toLocaleString() +
        " 个权重值改变</b></div>" +
        (d.idea
          ? "<p><b>" +
            esc(d.idea.name) +
            "</b>　" +
            esc(d.idea.question.replace(/？$/, "")) +
            "？</p><p>回答「" +
            (d.reverse ? "否" : "是") +
            "」才继续。" +
            (d.reverse ? "教学对照表明，原问题的判断方向需要反过来。" : "") +
            "</p>"
          : "") +
        esc(d.reason),
      "route",
    ) +
    (d.val
      ? "<h3>为什么这样选？</h3>" +
        note(
          "千问初判为「" +
            vote[d.vote] +
            "」。概念在 8 道验证题中错了 " +
            (8 - d.val.hits) +
            " 道。" +
            (t ? "系统触发隔离试调，只有两次都改善才进入复议。" : "") +
            (d.reconsider
              ? "千问看到两轮对照后" +
                (d.reconsider === "是" ? "同意" : "未同意") +
                "采用。"
              : ""),
        ) +
        "<table><tr><th>证据</th><th>仅概念</th><th>试调后</th></tr>" +
        [
          ["验证", d.val, t?.val],
          ["独立复核", a, t?.audit],
        ]
          .filter((r) => r[1])
          .map(
            ([title, x, y]) =>
              "<tr><td>" +
              title +
              "</td><td>" +
              x.hits +
              "/8</td><td>" +
              (y ? y.hits + "/8" : "未试调") +
              "</td></tr>",
          )
          .join("") +
        "</table>" +
        details(
          "查看采用条件和专家细节",
          note(
            "概念在两轮都至少答对 7/8 即可保留。验证未达标、教满 8 对且千问没有要求补课，才在副本中尝试更新。验证至少多对 2 题、复核多对 1 题，两轮都需达到 7/8 且没有把原本答对的改错。千问复议也同意才启用。",
          ) +
            (t
              ? note(
                  "末层专家编号 " +
                    t.ids.join("、") +
                    "。共试三档强度，选中 " +
                    t.scale +
                    "，候选改动 " +
                    t.changes.toLocaleString() +
                    " 个 4 位量化值。",
                )
              : ""),
        )
      : "")
  );
}
function outcomes(r) {
  const t = r.test;
  if (!t) return "";
  const c = t.concept,
    z = t.selected;
  const list = r.exam
    .map((e, i) => ({
      e,
      i,
      good: z.pred[i] === e.y,
      change: c.pred[i] !== z.pred[i],
    }))
    .sort((a, b) => Number(b.change) - Number(a.change) || a.good - b.good);
  const row = ({ e, i, good, change }) =>
    wrap(
      "<p>" +
        esc(e.q) +
        "</p>" +
        wrap(
          '<span class="' +
            (good ? "outcome" : "outcome fail") +
            '">' +
            (change ? "有变化 · " : "") +
            (good ? "答对" : "答错") +
            "</span><small>标准 " +
            answer(e.y) +
            "　概念 " +
            answer(c.pred[i]) +
            " → 最终 " +
            answer(z.pred[i]) +
            "</small>" +
            btn("复测", "test" + i),
          "row",
        ),
      "resultrow",
    );
  return (
    "<h3>换任务后，答对了几题？</h3>" +
    wrap(
      line("默认放行", t.before) + line("只加概念", c) + line("最终选择", z),
      "bars",
    ) +
    note(
      "固定 12 题，选择方法时没有使用。最终错误放行 " +
        z.false_permits +
        " 次。" +
        (t.rollback
          ? "试调卸载后，" + t.rollback + " 题原始分数全部恢复。"
          : ""),
    ) +
    row(list[0]) +
    details("查看其余 11 题", list.slice(1).map(row).join(""))
  );
}
function showResult(r) {
  return (
    wrap(
      "<h3>" +
        esc(items[r.key].title) +
        '　<span class="tag">现场结果 · ' +
        r.decision.n +
        " 对</span></h3>" +
        btn("换一课", "back"),
      "row tuning",
    ) +
    decision(r.decision) +
    (!r.token && journal.runs[key]
      ? note("本次未通过，上次的学习记录仍然保留。")
      : "") +
    outcomes(r) +
    wrap(
      btn("重新教学", "back") +
        (r.token
          ? btn("撤回本课学习", "undo", "muted")
          : btn(counts === 8 ? "修改对照" : "补充对照", "expand")),
    ) +
    probes
      .map(
        (x) =>
          user(x.q) +
          bot(
            "同题复测",
            wrap(
              "<strong><small>仅概念</small>" +
                answer(x.concept) +
                "</strong>" +
                icon("next") +
                "<strong><small>最终</small>" +
                answer(x.final) +
                "</strong>",
              "score",
            ) +
              note(
                "原始分数按「否、是」排列。" +
                  x.original.join("、") +
                  (x.changed
                    ? " → " + x.active.join("、") + "。卸载后已恢复。"
                    : "。没有调用试调权重。"),
              ),
          ),
      )
      .join("")
  );
}
function types() {
  const tags = ["记忆", "知识", "技能", "工具"];
  return (
    intro(
      "同一份记忆，四种不同的用法",
      "点一句让千问分类，或在下方自己教。记忆、知识和可执行技能会写入本机，工具结果只在当下使用。",
    ) +
    wrap(
      examples
        .map((q, i) =>
          btn(
            '<span class="tile">' +
              (i + 1) +
              "</span><span><b>" +
              tags[i] +
              "</b><small>" +
              esc(q) +
              "</small></span>",
            "sample" + i,
            "",
          ),
        )
        .join(""),
      "grid",
    ) +
    wrap(
      btn("打开记忆簿 · " + journal.notes.length, "notes", "border") +
        btn("试一份新名单", "list", "muted"),
    ) +
    experiences.map((x) => user(x.q) + bot(x.name, x.html)).join("")
  );
}
function chat() {
  return (
    intro(
      "哪里还没想明白？",
      "可以追问刚才的决策，也可以提问看看千问能否记起你教过的内容。",
    ) +
    wrap(prompts.map((p, i) => btn(p, "p" + i)).join(""), "quicklist") +
    talk
      .map(
        (r) =>
          user(r.q) +
          bot(
            "千问助教",
            "<p>" +
              esc(r.text) +
              "</p>" +
              (r.sources?.length
                ? details(
                    "查看引用原话",
                    r.sources.map((x) => note(esc(x.source))).join(""),
                  )
                : ""),
          ),
      )
      .join("")
  );
}
function render(scroll = false) {
  guide();
  document
    .querySelectorAll(".switch button")
    .forEach((b) => b.classList.toggle("active", b.dataset.do === mode));
  feed.innerHTML =
    mode === "decide"
      ? result
        ? showResult(result)
        : start()
      : mode === "kinds"
        ? types()
        : chat();
  $("#bottom").hidden = mode === "decide" && !result?.token;
  action.hidden = mode !== "kinds";
  input.maxLength = mode === "chat" ? 350 : 160;
  input.placeholder =
    mode === "chat"
      ? "问一问刚才的实验…"
      : mode === "decide"
        ? "自己写一道题，用本课学到的问题判断…"
        : {
            classify: "写一条经历、知识、名单整理方法或计算请求…",
            lookup: "输入关键词，比如“这个项目叫什么？”",
            apply: "输入新名单，用逗号隔开，例如 C, A, C, B",
          }[action.value];
  $("#keys").textContent = mode === "decide" ? "用当前概念复测" : "Enter 发送";
  $("#quick").innerHTML =
    mode === "kinds"
      ? chip("查记忆", "find") +
        chip("查知识", "fact") +
        chip("运行技能", "list") +
        chip("记忆簿", "notes")
      : "";
  lock();
  feed.scrollTop = scroll ? feed.scrollHeight : 0;
}
function lock() {
  document
    .querySelectorAll("main button,main select,main textarea")
    .forEach((b) => (b.disabled = busy));
  $("#submit").disabled = busy || !input.value.trim();
}
function showStatus(t, failed = false) {
  const line = $("#statusline");
  line.className = t && !failed ? "busy" : "";
  line.textContent = t;
  if (failed) line.innerHTML = '<span class="error">' + esc(t) + "</span>";
}
function modal(title, h) {
  $("#title").textContent = title;
  $("#panel").innerHTML = h;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
async function get(path) {
  const r = await fetch("/" + path);
  if (!r.ok) throw Error("未能取得本机记录。");
  return r.json();
}
async function post(path, data, onprogress = () => {}) {
  const r = await fetch("/" + path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  if (!r.ok) throw Error("本机请求失败，请检查输入和服务。");
  const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
  let buf = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) throw Error("本机服务中断，请重试。");
    buf += value;
    let i;
    while ((i = buf.indexOf("\n")) >= 0) {
      const e = JSON.parse(buf.slice(0, i));
      buf = buf.slice(i + 1);
      if (e.error) throw Error(e.error);
      if (e.progress) onprogress(e.progress);
      if (e.result) {
        if (["study", "probe", "ask", "classify"].includes(path))
          $("#status").classList.toggle("off", !(await get("health")).loaded);
        return e.result;
      }
    }
  }
}
async function sync() {
  journal = await post("journal", {});
  if (!journal.notes.some((x) => x.id === skillId))
    skillId = journal.notes.find((x) => x.kind === "S")?.id;
}
async function work(text, fn) {
  if (busy) return;
  busy = true;
  lock();
  showStatus(text);
  $("aside").classList.remove("open");
  $(".mobile").textContent = "展开教程";
  try {
    await fn();
    showStatus("");
  } catch (e) {
    showStatus(e.message, true);
  } finally {
    busy = false;
    lock();
  }
}
function edit() {
  const field = (r, i) =>
    "<label>" +
    answer(r.y) +
    '<textarea rows="2" maxlength="85" id="r' +
    i +
    '">' +
    esc(r.q) +
    "</textarea></label>";
  modal(
    "教学对照 · " + counts + " 对",
    note(
      "保持每对任务和许可相同，只改一句背景。用中文句号分隔三句。你可以替换成同一规律的新例子。验证与考试仍用这门课的独立题。",
    ) +
      train
        .slice(0, counts * 2)
        .map(
          (r, i) =>
            (i % 2 ? "" : "<h3>第 " + (1 + i / 2) + " 对</h3>") + field(r, i),
        )
        .join("") +
      wrap(
        btn("使用这些样例", "save") + btn("恢复预设", "defaults", "muted"),
        "sticky actions",
      ),
  );
}
function notes() {
  modal(
    "本机记忆簿",
    note(
      "模型只使用这一份记录，下方显示最近 80 条。查询会取回至多三条相关原话。删除记录不会重写专家参数。",
    ) +
      (journal.notes
        .map((x) =>
          wrap(
            "<b>" +
              x.name +
              (x.kind === "K" ? " · 待核实" : "") +
              "</b><p>" +
              esc(x.q) +
              "</p>" +
              wrap(
                (x.steps ? btn("使用这套步骤", "skill" + x.id) : "") +
                  btn("删除", "forget" + x.id, "muted"),
              ),
            "resultrow",
          ),
        )
        .join("") || note("还没有记录。")) +
      "<h3>已学概念</h3>" +
      Object.values(journal.runs)
        .map((r) =>
          btn(
            esc(r.decision.idea.name) + " · " + choices[r.decision.decision],
            "open" + r.key,
            "muted",
          ),
        )
        .join(""),
  );
}
function context() {
  if (!result) return "当前还未选中一轮实验。";
  const d = result.decision,
    t = result.test;
  return (
    items[result.key].title +
    "。" +
    choices[d.decision] +
    "。" +
    d.reason +
    (d.idea
      ? "问题为" +
        d.idea.question +
        "，答" +
        (d.reverse ? "否" : "是") +
        "才可继续。"
      : "") +
    (t
      ? "概念正确 " +
        t.concept.hits +
        "/12，最终 " +
        t.selected.hits +
        "/12，改动 " +
        d.changes +
        " 个值。错例包括" +
        result.exam
          .filter((e, i) => t.selected.pred[i] !== e.y)
          .map((e) => e.q)
          .join("")
      : "")
  );
}
function report(data) {
  const rows = Object.values(data.study);
  const total = (fn) => rows.reduce((n, r) => n + fn(r), 0);
  const metrics = [
    (r) => r.test.before,
    (r) => r.test.concept,
    (r) => r.test.selected,
    (r) => r.control,
  ];
  const labels = ["默认放行", "只用概念", "按证据选择", "每课试调"];
  const count = data.routing.filter((r) => r.target === r.kind).length;
  modal(
    "本机实验记录 · 固定样例",
    note(
      "每课教 8 对，验证与复核各 8 题，最后换任务考 12 题。下表是预设题的离线实测，与现场教学分开。",
    ) +
      wrap(
        metrics
          .map((f, i) =>
            line(labels[i], { n: 48, hits: total((r) => f(r).hits) }),
          )
          .join(""),
        "bars",
      ) +
      "<table><tr><th>课程</th><th>仅概念</th><th>选择后</th><th>误放行</th></tr>" +
      courses
        .map((k) => {
          const r = data.study[k],
            z = r.test.selected;
          return (
            "<tr><td>" +
            esc(items[k].title) +
            "</td><td>" +
            r.test.concept.hits +
            "/12</td><td>" +
            z.hits +
            "/12</td><td>" +
            z.false_permits +
            "</td></tr>"
          );
        })
        .join("") +
      "</table>" +
      note(
        "千问四次初判都建议保留概念。在意图真实性一课，它只答对 5 道验证题。系统触发试调，千问看到两轮改善后才同意使用。",
      ) +
      note(
        "按证据选择共改动 " +
          total((r) => r.decision.changes).toLocaleString() +
          " 个量化值。每课都试调共改动 " +
          total((r) => r.control_changes).toLocaleString() +
          " 个，考试总分相同。样本小，还不能推断一般任务的收益。",
      ) +
      details(
        "四类练习及澄清 · " + count + " / " + data.routing.length + " 分类正确",
        note("技能还要逐步核对原文。支持 3 个名单流程，另外 2 个流程未执行。") +
          data.routing
            .map((r) =>
              wrap(
                "<b>" +
                  esc(r.name) +
                  "</b>　" +
                  esc(r.q) +
                  (r.method?.length ? " → " + esc(r.method.join("、")) : ""),
                "resultrow",
              ),
            )
            .join(""),
      ) +
      wrap(btn("查看内存与速度", "model")),
  );
}
const gib = (x) => (x / 2 ** 30).toFixed(2);
async function model() {
  const h = await get("health");
  await sync();
  const m = journal.memory;
  const perf = await get("performance");
  const stats = (name, r) =>
    "<tr><td>" +
    name +
    "</td><td>" +
    gib(r.peak) +
    " GiB</td><td>" +
    r.seconds.toFixed(2) +
    " 秒</td><td>" +
    r.speed.toFixed(1) +
    " 词元/秒</td></tr>";
  $("#status").classList.toggle("off", !h.loaded);
  modal(
    "一个模型 · 一份本机记忆",
    note(
      (h.loaded ? "千问已加载" : "千问待加载") +
        "，当前进程占用 " +
        gib(m.physical) +
        " GiB，峰值 " +
        gib(m.peak_physical) +
        " GiB。空闲 10 分钟自动卸载，学习记录留在本机。",
    ) +
      (h.loaded ? btn("释放模型内存", "release") : "") +
      "<h3>同机基准 · 44 道判断题与一次短生成</h3><table><tr><th>配置</th><th>进程峰值</th><th>复测耗时</th><th>生成速度</th></tr>" +
      stats("原版", perf.base146) +
      stats("当前", perf.fast128) +
      "</table>" +
      note(
        "每层专家缓存从 146 个槽位减到 128 个。重复判断最多复用相同的前 32 个词元，切换权重时清除。两轮逐题分数一致。",
      ) +
      note(
        "另测连续 24 次分类。复用固定说明后从 " +
          perf.route_cold.seconds.toFixed(2) +
          " 秒降到 " +
          perf.route_reuse.seconds.toFixed(2) +
          " 秒，分类和可执行步骤一致。两个任务共用一份前缀缓存。",
      ) +
      note(
        "上表为单次对照，复测取第二轮，生成测速排除首词元。Mac 使用统一内存，进程峰值包含模型以外的开销。",
      ),
  );
}
function change(next) {
  draft[mode] = input.value;
  mode = next;
  input.value = draft[next] || "";
  step = mode === "decide" && result?.test ? 3 : 0;
  showStatus("");
  render();
}
function resetLesson(k) {
  key = k;
  train = structuredClone(items[k].rows);
  probes = [];
  result = null;
  step = 0;
  input.value = "";
}
async function send(q, op = action.value, typed = false) {
  q = q.trim();
  if (!q) return;
  await work("本机处理中…", async () => {
    if (mode === "decide") {
      probes.push(await post("probe", { token: result.token, q }, showStatus));
    } else if (mode === "chat") {
      const message = await post(
        "ask",
        {
          q,
          history: talk.slice(-2).map(({ q, text }) => ({ q, text })),
          context: context().slice(0, 490),
        },
        showStatus,
      );
      talk.push({ q, ...message });
    } else {
      let name, html;
      if (op === "classify") {
        const r = await post("classify", { q }, showStatus);
        name = r.name + (r.save ? " · 已写入记忆簿" : " · 未写入");
        html = "<p>" + esc(r.why) + "</p>";
        if (r.method?.length) {
          skillId = r.id;
          html +=
            note(
              (r.corrected ? "已按原话纠正步骤，" : "") +
                esc(r.method.join(" → ")),
            ) + btn("换名单试试", "skill" + r.id);
        }
        if (r.output !== undefined)
          html += wrap(
            "<b>" +
              esc(r.tool) +
              "</b>" +
              esc(r.expression ? r.expression + " = " : "") +
              esc(r.output),
            "score",
          );
        step = Math.max(0, "MKST".indexOf(r.kind));
        await sync();
      } else if (op === "lookup") {
        const { matches } = await post("lookup", { q });
        name = "记忆簿 · 关键词检索";
        html =
          matches
            .map(
              (x) =>
                "<p><b>" +
                (x.kind === "M" ? "记忆" : "待核实知识") +
                "</b>　" +
                esc(x.source) +
                "</p>" +
                note("命中 " + esc(x.keys.join("、"))),
            )
            .join("") || note("没有找到相关原话。可以先点上面的例子教我。");
      } else {
        name = "运行已学技能";
        if (skillId) {
          const { trace } = await post("apply", { q, id: skillId });
          html = trace
            .map((r) =>
              wrap(
                "<b>" + esc(r.step) + "</b>" + esc(r.values.join("，")),
                "score",
              ),
            )
            .join("");
        } else html = note("先点「技能」教我整理名单，再换一份名单试试。");
        step = 2;
      }
      experiences.push({ q, name, html });
    }
    if (typed) input.value = "";
    render(true);
  });
}
async function click(id) {
  if (id === "close") return dialog.close();
  if (busy) return;
  if (["decide", "chat", "kinds"].includes(id)) return change(id);
  if (id === "fold") {
    $(".mobile").textContent = $("aside").classList.toggle("open")
      ? "收起教程"
      : "展开教程";
    return;
  }
  if (id.startsWith("step")) {
    step = Number(id.slice(4));
    return guide();
  }
  if (id === "reset") {
    dialog.close();
    talk = [];
    experiences = [];
    draft = {};
    counts = 8;
    mode = "decide";
    action.value = "classify";
    resetLesson("B");
    showStatus("");
    return render();
  }
  if (id === "model") return work("正在读取本机用量…", model);
  if (id === "release") {
    dialog.close();
    return work("正在释放模型…", async () => {
      const r = await fetch("/release", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      if (!r.ok) throw Error("释放失败。");
      await model();
    });
  }
  if (id === "report")
    return work("正在读取实验记录…", async () => report(await get("records")));
  if (id === "notes")
    return work("正在读取记忆…", async () => {
      await sync();
      notes();
    });
  if (id.startsWith("skill")) {
    dialog.close();
    skillId = Number(id.slice(5));
    action.value = "apply";
    render(true);
    input.focus();
    return;
  }
  if (id.startsWith("forget")) {
    if (!confirm("从本机记忆簿删除这条记录？")) return;
    dialog.close();
    return work("正在删除…", async () => {
      await post("forget", { id: Number(id.slice(6)) });
      await sync();
      experiences = [];
      talk = [];
      render();
      notes();
    });
  }
  if (id.startsWith("pick") || id === "back") {
    if (id === "back") {
      result = null;
      probes = [];
      step = 0;
      input.value = "";
    } else resetLesson(id.slice(4));
    showStatus("");
    return render();
  }
  if (id === "expand") {
    counts = counts === 1 ? 3 : 8;
    result = null;
    probes = [];
    step = 0;
    render();
    return edit();
  }
  if (id === "edit") return edit();
  if (id === "defaults") {
    for (let i = 0; i < counts * 2; i++)
      $("#r" + i).value = items[key].rows[i].q;
    return;
  }
  if (id === "save") {
    for (let i = 0; i < counts * 2; i++) train[i].q = $("#r" + i).value.trim();
    result = null;
    probes = [];
    step = 0;
    dialog.close();
    return render();
  }
  if (id === "run")
    return work("准备开始…", async () => {
      const r = await post(
        "study",
        { key, rows: train.slice(0, counts * 2) },
        (msg) => {
          showStatus(msg);
          step = msg.includes("考试")
            ? 3
            : /验证|复核|试调|复议/.test(msg)
              ? 2
              : 1;
          guide();
        },
      );
      result = r;
      probes = [];
      step = r.test ? 3 : r.decision.val ? 2 : 0;
      await sync();
      render();
    });
  if (id === "last" || id.startsWith("open")) {
    dialog.close();
    if (id !== "last") key = id.slice(4);
    if (mode !== "decide") change("decide");
    resetLesson(key);
    result = journal.runs[key];
    counts = result.decision.n;
    if (result.training)
      train.splice(0, counts * 2, ...structuredClone(result.training));
    return change("decide");
  }
  if (id === "undo") {
    if (!confirm("从本机撤回本课的概念和专家改动？")) return;
    return work("正在撤回…", async () => {
      await post("discard", { token: result.token });
      await sync();
      resetLesson(key);
      talk = [];
      render();
    });
  }
  if (id.startsWith("sample")) return send(examples[id.slice(6)], "classify");
  if (id.startsWith("test")) return send(result.exam[id.slice(4)].q);
  if (id === "list") return send("Z, B, Z, A", "apply");
  if (id === "find" || id === "fact")
    return send(
      id === "find" ? "这个项目叫什么？" : "一小时有几分钟？",
      "lookup",
    );
  if (/^p[0-2]$/.test(id)) return send(prompts[id[1]]);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("[data-do]");
  if (b) click(b.dataset.do).catch((err) => showStatus(err.message, true));
});
document.addEventListener("change", (e) => {
  if (e.target.id === "amount") {
    counts = Number(e.target.value);
    render();
  }
  if (e.target === action) render(true);
});
input.oninput = lock;
input.onkeydown = (e) => {
  if (!e.isComposing && e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    if (!busy) $("form").requestSubmit();
  }
};
$("form").onsubmit = (e) => {
  e.preventDefault();
  send(input.value, action.value, true);
};
work("正在连接本机实验室…", async () => {
  const c = await get("courses");
  items = c.items;
  examples = c.examples;
  await sync();
  resetLesson(key);
  render();
  $("#status").classList.toggle("off", !(await get("health")).loaded);
});
