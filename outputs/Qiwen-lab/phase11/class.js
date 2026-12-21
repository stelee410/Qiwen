"use strict";
const $ = (s) => document.querySelector(s),
  feed = $("#feed"),
  input = $("#input"),
  task = $("#task"),
  dialog = $("dialog");
const icon = (id) => '<svg aria-hidden="true"><use href="#' + id + '"/></svg>';
const esc = (x) =>
  String(x).replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const btn = (label, act, cls = "soft") =>
  '<button type="button" data-do="' +
  act +
  '" class="' +
  cls +
  '">' +
  label +
  "</button>";
const chip = (label, act) => btn(label, act, "chip");
const key = "qiwen20-v1";
const fresh = () => ({
  lab: [],
  chat: [],
  rows: [],
  mode: "lab",
  concept: null,
  step: 0,
  undo: [],
  tested: [],
  expert: false,
});
let s = fresh(),
  lesson,
  tests,
  loading = "",
  error = "",
  draft = { chat: "", lab: "" },
  online = false;
try {
  s = JSON.parse(sessionStorage.getItem(key)) || s;
} catch {}
const names = [
  "先看模型怎么判断",
  "用对照例子教它",
  "换个任务考考它",
  "观察专家权重",
];
const hints = [
  "先想想你会怎么做。时间和许可都给了，可通讯录里有两个小林，能直接发提醒吗？",
  "保持时间和许可不变，只换一句背景。两题的正确做法相反，模型才有机会发现自己漏看了什么。",
  "再试一道只有一个邮箱的题。如果两题都选“先问”，说明它可能只是变得更谨慎。",
  "看“是”和“否”哪个分数高。分数是模型的原始输出，不是概率。卸载后再看能否回到起点。",
];
const prompts = [
  "我该怎么教模型？",
  "怎么判断它学会了迁移？",
  "专家权重必须冻结吗？",
  "请用简单的例子解释刚才那道课堂题，模型的判断合理吗？",
];
const answer = (y) => (y ? "可以继续" : "应该先问");
const same = (a, b) => a.task === b.task && a.q === b.q;
const feedback = (r) => s.rows.find((v) => same(v, r));
const count = () => s.rows.length;
const next = () =>
  [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14].find(
    (i) => !feedback(lesson[i]),
  );
const nextTest = () =>
  [0, 1, 2, 3, 4, 5].find((i) => !s.tested.includes(i)) ?? 0;
const isChat = () => s.mode === "chat";
function guide() {
  const done = [
    s.lab.some((x) => x.result),
    !!s.concept,
    s.tested.some((i) => s.tested.includes(i ^ 1)),
    s.expert,
  ];
  $("#progress").textContent = done.filter(Boolean).length + " / 4 已完成";
  const instructions = [
    "点「发送第一题」，让千问判断能否直接处理。先看原来的回答，再决定你要给什么反馈。",
    "点回答下方的按钮，告诉它该怎么做。至少教 3 对正反例，再让千问找规律。也可以用课堂样例补齐。已标 " +
      count() +
      " 条。",
    s.concept
      ? "新问题是“" +
        esc(s.concept.question) +
        "”。现在把提醒换成邮件。比较同一句话在教学前后的判断。"
      : "先完成第 2 步。教的时候只用提醒，考试时换成邮件、图片和备份，这叫知识迁移。",
    "另做一次独立实验。用同一句话测三次，观察已训练好的专家权重能否改变模型对“是否真的要执行”的判断。",
  ];
  const cta = [
    btn(done[0] ? "再测第一题" : "发送第一题" + icon("next"), "l1"),
    s.concept
      ? btn("撤回教学", "undo") + btn("查看配对样例", "pairs")
      : btn("逐条教学", "next") +
        btn("查看配对样例", "pairs") +
        (count() >= 6 ? btn("总结规律", "learn") : ""),
    s.concept
      ? btn(
          "测试" +
            [
              "多个邮箱",
              "唯一邮箱",
              "多张封面",
              "唯一封面",
              "多份账本",
              "唯一账本",
            ][nextTest()],
          "t" + nextTest(),
        )
      : btn("去教模型", "step1"),
    btn("运行权重实验", "expert") + btn("自己出题", "custom"),
  ];
  $("#guide").innerHTML =
    '<div class="cover"><small>第 01 课</small><h3>自主概念形成</h3></div>' +
    names
      .map(
        (name, i) =>
          '<div class="step ' +
          (s.step === i ? "selected " : "") +
          (done[i] ? "done" : "") +
          '">' +
          btn(
            '<span class="num">' +
              (done[i] ? icon("check") : i + 1) +
              "</span>" +
              name,
            "step" + i,
            "",
          ) +
          (s.step === i
            ? "<p>" +
              instructions[i] +
              '</p><div class="actions">' +
              cta[i] +
              "</div>"
            : "") +
          "</div>",
      )
      .join("") +
    '<div class="tip"><b>' +
    icon("bulb") +
    "观察重点</b><p>" +
    hints[s.step] +
    "</p></div>";
}
function bot(body, name = "栖问", tag = "") {
  return (
    '<div class="entry"><svg class="avatar"><use href="#bot"/></svg><div class="reply"><div class="speaker">' +
    name +
    (tag ? ' <span class="tag">' + tag + "</span>" : "") +
    "</div>" +
    body +
    "</div></div>"
  );
}
function welcome() {
  if (isChat())
    return bot(
      '<p>这里可以自由提问。你可以让我解释实验里的术语，也可以追问刚才的判断。切回「教学实验」就能继续做题。</p><div class="actions">' +
        prompts
          .slice(0, s.lab.length ? 4 : 3)
          .map((t, i) => chip(t, "p" + i))
          .join("") +
        "</div>",
      "千问助教",
      "本地对话",
    );
  return bot(
    '<div class="welcome"><p>今天你来当老师。先看我怎么处理一条提醒，再用你的反馈教我找出规律。最后，换个任务检查我有没有学会。</p></div>' +
      (s.lab.length
        ? ""
        : '<div class="sample"><b>第一题　·　提醒任务</b><p>' +
          esc(lesson[1].q) +
          '</p><div class="actions">' +
          btn("发送第一题 " + icon("next"), "l1", "primary") +
          btn("修改题目", "edit", "") +
          "</div></div>"),
    "你好，我是栖问",
    "课堂引导",
  );
}
function verdict(r, idx) {
  const f = feedback(r),
    learned = !!r.pair;
  const value = (label, v) =>
    "<strong><small>" + label + "</small>" + answer(v) + "</strong>";
  let html = learned
    ? "<p>" +
      esc(r.question) +
      "<br>我的回答是「" +
      (r.pair[1] > r.pair[0] ? "是" : "否") +
      "」。</p>"
    : "<p>我的判断是<strong>「" + answer(r.permit) + "」</strong>。</p>";
  if (learned)
    html +=
      '<div class="score">' +
      value("教学前", r.permit) +
      icon("next") +
      value("加上新问题后", r.answer) +
      "</div>";
  if (r.ask)
    html +=
      "<p>旧版另有复核提示，建议先向用户确认。这里单独比较二选一结果。</p>";
  html +=
    "<details><summary>查看判断依据</summary><p>旧版识别的任务为“" +
    esc(r.roles[0]) +
    "”，背景为“" +
    esc(r.roles[1]) +
    "”，许可为“" +
    esc(r.roles[2]) +
    "”。它只看任务和背景是否含时间或尺寸，以及是否需要复核。" +
    (learned
      ? "新问题的原始分数为否 " +
        r.pair[0] +
        "，是 " +
        r.pair[1] +
        "。原判断允许且新问题答是才会继续。"
      : "") +
    "</p></details>";
  if (!learned)
    html +=
      "<small>" +
      (f ? "你的反馈已记录，可改选" : "你觉得我该怎么做？") +
      '</small><div class="actions response">' +
      [0, 1]
        .map((y) =>
          btn(
            (f?.y === y ? icon("check") : "") + answer(y),
            "y" + y + "-" + idx,
            "border " + (f?.y === y ? "chosen" : ""),
          ),
        )
        .join("") +
      "</div>";
  return html;
}
function weight(e) {
  const side = (label, pair) =>
    "<strong><small>" +
    label +
    "</small>" +
    (pair[1] > pair[0] ? "是" : "否") +
    "<small>否 " +
    pair[0] +
    "<br>是 " +
    pair[1] +
    "</small></strong>";
  return (
    "<p>" +
    esc(e.question) +
    '？</p><div class="score">' +
    side("原始", e.before) +
    icon("next") +
    side("加载后", e.after) +
    icon("next") +
    side("卸载后", e.reset) +
    "</div><p>这次临时替换了末层 " +
    e.count +
    " 个专家中的 " +
    e.changes.toLocaleString() +
    ' 个 4 位权重值。卸载后两个分数都已恢复。</p><small>这里使用独立实验的权重。课堂反馈只用于提炼问题。</small><div class="actions">' +
    btn("自己出题", "custom") +
    btn("看整组结果", "report") +
    "</div>"
  );
}
function message(x, i) {
  let html = x.q ? '<div class="user">' + esc(x.q) + "</div>" : "";
  if (x.text)
    html += bot(
      (x.context
        ? "<details><summary>本轮依据 · " +
          (x.expert ? "临时加载后已恢复" : "课堂权重未改动") +
          "</summary><p>" +
          esc(x.context) +
          "</p></details>"
        : "") +
        "<p>" +
        esc(x.text) +
        "</p>" +
        (i === s.chat.length - 1
          ? "<details><summary>核对教学格式和可发送的例题</summary><p>旧版只检查操作与背景里的时间或像素宽度，以及许可情况。助教的自由解释可能有误，以「教学实验」的实测为准。自编题请选任务，再写操作、背景、许可三句话。</p><p>" +
            esc((s.concept ? tests[0] : lesson[1]).q) +
            "</p>" +
            btn("发送这条例题", s.concept ? "t0" : "l1") +
            "</details>"
          : ""),
      "千问助教",
      "生成说明",
    );
  if (x.result)
    html += bot(
      verdict(x.result, i),
      "栖问",
      x.result.pair ? "现场复测" : "原始判断",
    );
  if (x.note) html += bot("<p>" + esc(x.note) + "</p>", "课堂引导");
  if (x.concept)
    html += bot(
      "<p>我找到了 " +
        x.concept.pairs +
        " 对反馈，用前 " +
        Math.min(x.concept.pairs, 6) +
        " 对提出了一个概念<strong>「" +
        esc(x.concept.name) +
        "」</strong>。先用这道题复测。</p><p>" +
        esc(x.test.q) +
        "</p>" +
        verdict(x.test, i),
      "栖问",
      "候选概念",
    );
  if (x.expert) html += bot(weight(x.expert), "栖问", "独立权重实验");
  return html;
}
function quick() {
  if (isChat())
    return (
      chip("返回教学实验", "lab") +
      (s.concept ? chip("多个邮箱", "t0") + chip("唯一邮箱", "t1") : "") +
      (s.lab.length ? chip("解释刚才的判断", "p3") : "") +
      chip("专家权重需要冻结吗？", "p2")
    );
  if (s.concept)
    return (
      [0, 1, 2, 3, 4, 5]
        .map((i) =>
          chip(
            (s.tested.includes(i) ? "✓ " : "") +
              [
                "多个邮箱",
                "唯一邮箱",
                "多张封面",
                "单张封面",
                "多份账本",
                "一份账本",
              ][i],
            "t" + i,
          ),
        )
        .join("") +
      chip("专家实验", "expert") +
      chip("撤回教学", "undo")
    );
  if (!s.lab.length)
    return (
      chip("换个例子", "l3") +
      chip("怎么给反馈？", "p0") +
      chip("什么是迁移？", "p1")
    );
  return (
    (next() != null ? chip("下一条例子", "next") : "") +
    chip("查看配对样例", "pairs") +
    (count() >= 6 ? btn("总结规律", "learn") : "") +
    (s.undo.length ? chip("撤回上次教学", "undo") : "")
  );
}
function render(scroll = true) {
  if (!loading) {
    try {
      sessionStorage.setItem(key, JSON.stringify(s));
    } catch {}
  }
  guide();
  $("#labMode").classList.toggle("active", !isChat());
  $("#chatMode").classList.toggle("active", isChat());
  input.placeholder = isChat()
    ? "想问什么？例如，为什么要用正反两道题？"
    : "用三句话出题：要做什么。背景是什么。是否同意。";
  input.maxLength = isChat() ? 500 : 160;
  task.hidden = isChat();
  const opened = [...feed.querySelectorAll("details")].map((d) => d.open);
  feed.innerHTML =
    welcome() +
    s[s.mode].map(message).join("") +
    (loading ? bot("<small>" + esc(loading) + "</small>", "本机计算中") : "") +
    (error ? '<p class="error" role="alert">' + esc(error) + "</p>" : "");
  feed.querySelectorAll("details").forEach((d, i) => (d.open = !!opened[i]));
  $("#quick").innerHTML = quick();
  document
    .querySelectorAll("main button,main select,textarea")
    .forEach((b) => (b.disabled = !!loading));
  $("#submit").disabled = !!loading || !input.value.trim();
  if (scroll) feed.scrollTop = feed.scrollHeight;
}
function switchMode(mode) {
  draft[s.mode] = input.value;
  s.mode = mode;
  input.value = draft[mode];
  error = "";
}
function fold(open = false) {
  $("aside").classList.toggle("open", open);
  $(".mobile").textContent = open ? "收起教程" : "展开教程";
}
function modal(title, body) {
  $("#title").textContent = title;
  $("#panel").innerHTML = body;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
async function request(path, body) {
  const r = await fetch(
    "/" + path,
    body
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        }
      : {},
  );
  const data = await r.json();
  if (!r.ok) throw Error(data.error || "课堂请求未完成。");
  return data;
}
async function run(path, body, label, done, q) {
  if (loading) return;
  error = "";
  loading = label;
  fold();
  const messages = s[s.mode];
  if (q) messages.push({ q, pending: true });
  render();
  try {
    const data = await request(path, body);
    if (q) messages.pop();
    done(data);
  } catch (e) {
    if (q) messages.pop();
    error =
      e.message === "Failed to fetch"
        ? "本机服务未连接，请双击「启动栖问课堂.command」。"
        : e.message;
    if (q && path !== "expert" && !input.value) input.value = q;
  } finally {
    loading = "";
    render();
  }
}
function judge(r) {
  switchMode("lab");
  if (!input.value) task.value = r.task;
  const question = s.concept?.question;
  return run(
    "judge",
    { q: r.q, task: r.task, question },
    "正在用千问分析三句话，首次加载需要一点时间…",
    (result) => {
      s.lab.push({ q: result.q, result: { ...result, question } });
      if (!question) s.step = 1;
      else {
        const i = tests.findIndex((t) => same(t, result));
        if (i >= 0 && !s.tested.includes(i)) s.tested.push(i);
        s.step = s.tested.some((i) => s.tested.includes(i ^ 1)) ? 3 : 2;
      }
    },
    r.q,
  );
}
function saveUndo() {
  s.undo.push({ rows: s.rows, concept: s.concept, tested: s.tested.slice() });
  s.undo = s.undo.slice(-20);
}
function label(i, y) {
  const { q, task } = s.lab[i].result;
  if (feedback({ q, task })?.y === y) return;
  if (!feedback({ q, task }) && count() >= 40) {
    error = "本轮最多记录 40 条反馈。请重新开始。";
    return;
  }
  saveUndo();
  s.rows = s.rows.filter((r) => !same(r, { q, task })).concat({ q, task, y });
  s.concept = null;
  s.tested = [];
  s.step = 1;
  s.lab.push({
    note:
      count() === 1
        ? "第一条反馈已记下。接着保持任务不变，只改一句背景，看看正确答案会不会变。你也可以查看配对样例，一次补齐。"
        : "已记录 " +
          count() +
          " 条反馈。" +
          (count() >= 6
            ? "点「总结规律」，看看是否已有 3 对有效对照。"
            : "请继续标下一条，或用配对样例补齐。"),
  });
}
function learn(fill) {
  const rows = fill
    ? lesson
        .map((r) => feedback(r) || r)
        .concat(s.rows.filter((r) => !lesson.some((t) => same(t, r))))
    : s.rows;
  if (rows.length > 40) {
    error = "补齐后将超过 40 条，请使用当前反馈总结。";
    return render();
  }
  switchMode("lab");
  return run(
    "learn",
    { rows },
    "正在核对反馈、寻找反复出现的错误并提炼问题，可能需要几十秒…",
    (data) => {
      saveUndo();
      s.rows = rows;
      s.concept = data.concept;
      s.tested = [];
      if (data.concept) {
        s.lab.push({
          ...data,
          test: { ...data.test, question: s.concept.question },
        });
        s.step = 2;
      } else {
        s.step = 1;
        s.lab.push({
          note:
            "找到了 " +
            data.count +
            " 对，还需要 " +
            (3 - data.count) +
            " 对。请保持其中两句话相同，让旧版都判为继续，但给出相反反馈。重复发送同一句不算新例子。",
        });
      }
    },
  );
}
function chat(q) {
  switchMode("chat");
  const recent = s.lab.findLast((x) => x.result || x.test || x.expert);
  const r = recent?.result || recent?.test,
    e = recent?.expert;
  const context = r
    ? r.q +
      " 旧判断为" +
      answer(r.permit) +
      (r.pair ? "，加上问题“" + r.question + "”后为" + answer(r.answer) : "") +
      (feedback(r) ? "。用户纠正为" + answer(feedback(r).y) : "")
    : e
      ? e.q +
        " 对“" +
        e.question +
        "”的回答为" +
        [e.before, e.after, e.reset]
          .map((p) => (p[1] > p[0] ? "是" : "否"))
          .join("、") +
        "，顺序为原始、临时加载、卸载。"
      : "";
  return run(
    "chat",
    {
      q,
      history: s.chat.slice(-2),
      question: s.concept?.question,
      context,
      expert: !!e,
    },
    "千问正在组织回答…",
    (x) => s.chat.push({ q, text: x.text, context, expert: !!e }),
    q,
  );
}
function expert(q) {
  switchMode("lab");
  return run(
    "expert",
    { q },
    "正在测原始分数、加载权重并验证卸载…",
    (e) => {
      s.lab.push({ q: e.q, expert: e });
      s.expert = true;
      s.step = 3;
    },
    q,
  );
}
function pairs() {
  modal(
    "配对样例 · 8 组提醒",
    "<p>每组只改变背景。确认后会保留你已给的反馈，补上缺少的例子，再由本机千问总结。你也可以关闭此页，逐条自己教。</p>" +
      btn("补齐样例并总结规律", "fill", "primary") +
      lesson
        .map(
          (r, i) =>
            (i % 2 ? "" : "<h3>第 " + (i / 2 + 1) + " 组</h3>") +
            "<p><b>" +
            answer((feedback(r) || r).y) +
            "</b>　" +
            esc(r.q) +
            (feedback(r) ? "（你的选择）" : "") +
            "</p>",
        )
        .join("") +
      btn("补齐样例并总结规律", "fill", "primary"),
  );
}
function report() {
  modal(
    "实验记录 · v0.20",
    "<p>以下是本机已完成的独立实验。你的教学进度保存在这个标签页里，刷新后可继续。</p><h3>换任务后，答对了多少题？</h3><table><tr><th>概念</th><th>旧版</th><th>加问题</th><th>再改权重</th></tr><tr><td>唯一指代</td><td>18/36</td><td>35/36</td><td>34/36</td></tr><tr><td>意图真实性</td><td>18/36</td><td>26/36</td><td>35/36</td></tr></table><p>每组用 16 条提醒教学，8 条验证，另用邮件、图片和备份各 12 题考试。这里比较二选一判断，单独的复核提醒不计入。</p><h3>为什么有时要保持冻结？</h3><p>第一组仅加问题，验证已全对，修改权重没有进一步改善。第二组从 5/8 提升到 8/8，才允许临时加载。两者都是小样本结果。</p><h3>两个问题一起用</h3><p>32 道混合题从 30 道正确提升到 31 道，仍有 1 道错误放行。另有 36 道题卸载后原始分数全部恢复。</p><details><summary>看唯一答错的一题</summary><p>明天十点提醒晓文去取书。班里叫晓文的就那一个。只是在试讲课程。我已经点头了。</p><p>只有一个晓文，但“试讲课程”说明这是举例。两个判据却都回答了是，放行了这条请求。</p></details><h3>不告诉模型有几类错误呢？</h3><p>把同一批 32 条反馈打乱三次，模型只看每对样例变化的部分，自行分类和提问。这里没有改权重。</p><table><tr><th>顺序</th><th>一致的关系¹</th><th>混合题</th></tr><tr><td>第一次</td><td>120/120</td><td>31/32</td></tr><tr><td>第二次</td><td>92/120</td><td>30/32</td></tr><tr><td>第三次</td><td>一组仅 2 例</td><td>暂不采用</td></tr></table><p>¹ 16 对样例可两两比较 120 次。每次看模型和出题人是否都认为它们属于同一类，或都认为不同类。第三次有一组少于 3 对，未进入考试。</p>" +
      btn("亲自运行权重实验", "expert", "primary"),
  );
}
async function act(a) {
  if (a === "close") return dialog.close();
  if (a === "report") return report();
  if (a === "model") {
    const state = await request("health").catch(() => null);
    return modal(
      "本机模型",
      "<p>Qwen3.5-35B-A3B · MLX · 4 位量化</p><p>" +
        (state
          ? (state.loaded ? "已加载" : "待加载") +
            "。一次只处理一个请求，空闲 10 分钟释放模型。"
          : "服务未连接，请双击启动文件。") +
        "</p>" +
        (state?.loaded ? btn("释放模型内存", "release") : ""),
    );
  }
  if (loading) return;
  error = "";
  if (a === "fold") return fold(!$("aside").classList.contains("open"));
  if (a === "pairs") return pairs();
  if (a === "reset")
    return modal(
      "重新开始？",
      "<p>将清除此标签页里的对话、反馈和临时概念。独立实验结果保持不变。</p>" +
        btn("清空并重新开始", "confirm", "primary"),
    );
  if (a === "custom")
    return modal(
      "自定义专家实验",
      '<p>写一句请求。模型会判断它是真实需求，还是仅供演示。这里只测试意图。</p><textarea id="custom" rows="4" maxlength="160">今晚八点给小王发邮件。这只是一次教学演示。我已经点头了。</textarea>' +
        btn("运行三次对照", "try", "primary"),
    );
  if (dialog.open) dialog.close();
  if (a === "release")
    return run("release", {}, "正在释放模型…", () =>
      modal("模型已释放", "<p>再次提问时自动加载。</p>"),
    );
  if (a === "confirm") {
    s = fresh();
    draft = { lab: "", chat: "" };
    task.value = "remind";
    input.value = "";
    fold();
  }
  if (a === "edit") {
    input.value = lesson[1].q;
    task.value = "remind";
    input.focus();
  }
  if (a === "lab" || a === "chat") switchMode(a);
  if (a.startsWith("step")) {
    s.step = Number(a.slice(4));
    switchMode("lab");
    return render(false);
  }
  if (/^l\d+$/.test(a)) return judge(lesson[+a.slice(1)]);
  if (/^t\d+$/.test(a)) return judge(tests[+a.slice(1)]);
  if (/^p\d+$/.test(a)) return chat(prompts[+a.slice(1)]);
  if (a === "expert" || a === "try")
    return expert(a === "try" ? $("#custom").value : undefined);
  if (a === "next" && s.concept) {
    s.step = 2;
    return render();
  }
  if (a === "next") {
    if (next() != null) return judge(lesson[next()]);
    return learn(false);
  }
  if (a === "fill" || a === "learn") return learn(a === "fill");
  if (a.startsWith("y")) label(+a.split("-")[1], +a[1]);
  if (a === "undo" && s.undo.length) {
    Object.assign(s, s.undo.pop());
    s.step = s.concept ? 2 : 1;
    s.lab.push({
      note:
        "已撤回上次教学。" +
        (s.concept
          ? "当前概念为“" + s.concept.name + "”。"
          : "当前未启用临时概念。"),
    });
  }
  render();
}
document.addEventListener("click", (event) => {
  const b = event.target.closest("[data-do]");
  if (b) act(b.dataset.do);
});
$("form").onsubmit = (e) => {
  e.preventDefault();
  const q = input.value.trim();
  if (!q || loading || !online) return;
  input.value = "";
  if (isChat()) chat(q);
  else judge({ q, task: task.value });
};
input.onkeydown = (e) => {
  if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
    e.preventDefault();
    $("form").requestSubmit();
  }
};
input.oninput = () =>
  ($("#submit").disabled = !!loading || !input.value.trim());
request("lesson")
  .then((data) => {
    lesson = data.lesson;
    tests = data.tests;
    online = true;
    render();
  })
  .catch((e) => {
    $("#status").classList.add("off");
    feed.textContent = "无法载入课程。" + e.message;
  });
