"use strict";
const $ = (s) => document.querySelector(s);
const all = (s) => document.querySelectorAll(s);
const splitNames = { transfer: "新题", final: "换问法", guard: "旧题" };
const yes = (y) => (y ? "是" : "否");
const gib = (b) => (b / 2 ** 30).toFixed(2) + " GiB";
const table = (heads, rows) =>
  "<table><thead><tr>" +
  heads.map((v) => "<th>" + v + "</th>").join("") +
  "</tr></thead><tbody>" +
  rows
    .map(
      (row) => "<tr>" + row.map((v) => "<td>" + v + "</td>").join("") + "</tr>",
    )
    .join("") +
  "</tbody></table>";
let data, timer, examples;
function stop() {
  clearInterval(timer);
  timer = null;
  $("#play").textContent = "播放";
}
function page(i) {
  stop();
  all("article").forEach((a, k) => (a.hidden = i !== k));
  all(".step").forEach((b, k) => b.classList.toggle("selected", i === k));
  all("nav button").forEach((b, k) => b.classList.toggle("active", i === k));
  $("aside").classList.remove("open");
  $(".mobile").textContent = "展开教程";
  $("#feed").scrollTop = 0;
}
function draw(i) {
  const z = data.curve[i];
  $("#round").value = i;
  $("#label").textContent = "第 " + z.t + " 轮";
  $("#new").textContent = z.new + "/64";
  $("#old").textContent = z.old + "/48";
  const x = (j) => 48 + 62 * j,
    y = (v) => 199 - v * 174;
  const path = (k, n, color) =>
    '<polyline fill="none" stroke="' +
    color +
    '" stroke-width="3.2" points="' +
    data.curve.map((r, j) => x(j) + "," + y(r[k] / n)).join(" ") +
    '"/>' +
    data.curve
      .map(
        (r, j) =>
          '<circle fill="' +
          color +
          '" stroke="white" stroke-width="2" cx="' +
          x(j) +
          '" cy="' +
          y(r[k] / n) +
          '" r="' +
          (i === j ? 7 : 4.5) +
          '"><title>第 ' +
          r.t +
          " 轮 · " +
          r[k] +
          "/" +
          n +
          "</title></circle>",
      )
      .join("");
  $("#chart").innerHTML =
    '<svg viewBox="0 0 706 235" role="img" aria-label="11 个实测点的新题和旧题正确率">' +
    [0, 0.25, 0.5, 0.75, 1]
      .map(
        (v) =>
          '<path stroke="#e8e9f1" d="M48 ' +
          y(v) +
          'H668"/><text x="39" text-anchor="end" y="' +
          (y(v) + 4) +
          '">' +
          v * 100 +
          "%</text>",
      )
      .join("") +
    '<path stroke="#a99deb" stroke-dasharray="5 5" d="M48 ' +
    y(data.curve[0].new / 64) +
    'H668"/><path stroke="#c2bfd9" d="M' +
    x(i) +
    ' 18V200"/>' +
    path("old", 48, "#158368") +
    path("new", 64, "#6553df") +
    data.curve
      .map(
        (r, j) =>
          '<text x="' +
          x(j) +
          '" text-anchor="middle" y="220">' +
          r.t +
          "</text>",
      )
      .join("") +
    "</svg>";
  const delta = z.new - data.curve[0].new;
  $("#reading").innerHTML =
    "<b>" +
    (i
      ? "正在学 · " + data.names[Math.floor((z.t - 1) / 25)]
      : "出厂起点 · 尚未教学") +
    "</b><p>相对出厂，新题净变化 " +
    (delta > 0 ? "+" : "") +
    delta +
    " 道。原本答对的旧题中有 " +
    z.loss +
    " 道被改错。" +
    (z.saved
      ? "此时已保存第 " + z.saved + " 轮。"
      : "此时还没有通过巩固检查的更新。") +
    "</p>";
  $("#groups").innerHTML =
    table(
      ["偏好", "出厂", "当前"],
      data.names.map((s, j) => [
        s,
        data.curve[0].group[j] + "/16",
        z.group[j] + "/16",
      ]),
    ) +
    "<p>截至此轮进程峰值 " +
    gib(z.peak) +
    "，短生成 " +
    z.tps.toFixed(1) +
    " token/s。每轮测量点写相同题目的 48 个词元，跳过首词元。专家缓存预热与生成内容影响速度。</p>";
}
function loadExample(index) {
  const r = examples[index];
  $("#item").value = index;
  $("#question").value = r.question;
  $("#query").value = r.q;
  $("#original").innerHTML =
    "<b>实测记录 · 标准答案为「" +
    yes(r.y) +
    "」</b><p>" +
    ["出厂", "第 100 轮", "巩固后重启"]
      .map(
        (s, j) => '<span class="cell">' + s + "　" + yes(r.pred[j]) + "</span>",
      )
      .join("") +
    "</p>";
  $("#answer").textContent = "";
}
function setup() {
  const { arms, selected, controls } = data;
  const row = (s, k) => [
    s,
    ...["transfer", "final", "guard"].map(
      (t) => arms[k][t].hits + "/" + data.examples[t].length,
    ),
  ];
  $("#matrix").innerHTML = table(
    ["状态", "新题", "换问法", "旧题"],
    [
      row("A · 出厂冻结", "A"),
      row("B · 运行 100 轮", "B"),
      row("B · 直接重启", "A"),
      row("C · 加载第 " + selected + " 轮", "C"),
    ],
  );
  const c = arms.C;
  $("#why").innerHTML =
    "<b>重启时只读入 " +
    (data.bytes / 1024).toFixed(1) +
    " KiB 的权重记录</b><p>不加载时，144 道题的原始分数全部回到出厂值。加载后，144 道题全部复现第 " +
    selected +
    " 轮。相对出厂，巩固版新题改对 " +
    c.transfer.fixed +
    " 道，也改错 " +
    c.transfer.new_errors +
    " 道。旧题另丢 " +
    c.guard.new_errors +
    " 道。</p><p>第 100 轮与第 " +
    selected +
    " 轮的验证分相同，按预定规则保留更早版本。换问法样本很少，随机反馈组也答对了 " +
    controls.random.final +
    "/32。</p>";
  $("#controls").innerHTML =
    table(
      ["教法", "10 轮", "50 轮", "100 轮"],
      [
        ["按主题", ...[1, 5, 10].map((i) => data.curve[i].new)],
        ...[
          ["frozen", "冻结"],
          ["reverse", "全部教反"],
          ["random", "随机交换"],
          ["22", "混教 1"],
          ["23", "混教 2"],
          ["24", "混教 3"],
        ].map(([k, s]) => [
          s,
          ...[1, 5, 10].map((i) => controls[k].transfer[i]),
        ]),
      ],
    ) +
    "<p>每列都是同样 64 道新题的答对数。混教只改变顺序，最终拟合的 200 个教学例子相同。</p>";
  examples = Object.entries(data.examples).flatMap(([split, rows]) =>
    rows.map((r) => ({ ...r, split })),
  );
  examples.forEach((r, i) =>
    $("#item").add(
      new Option(splitNames[r.split] + " · " + (i + 1) + "　" + r.q, i),
    ),
  );
  $("#item").onchange = (e) => loadExample(Number(e.target.value));
  const choose = (kind) =>
    loadExample(
      examples.findIndex(
        (r) =>
          r.split === (kind === "lost" ? "guard" : "transfer") &&
          r.pred[0] !== r.pred[2] &&
          (r.pred[2] === r.y) === (kind === "gain"),
      ),
    );
  all("[data-sample]").forEach(
    (b) => (b.onclick = () => choose(b.dataset.sample)),
  );
  choose("gain");
  all("[data-page]").forEach((b) => (b.onclick = () => page(+b.dataset.page)));
  $("#round").oninput = (e) => {
    stop();
    draw(+e.target.value);
  };
  $("#chart").onclick = (e) => {
    const box = $("#chart svg").getBoundingClientRect();
    stop();
    draw(
      Math.min(
        10,
        Math.max(
          0,
          Math.round((((e.clientX - box.left) * 706) / box.width - 48) / 62),
        ),
      ),
    );
  };
  $("#play").onclick = () => {
    if (timer) return stop();
    if (+$("#round").value === 10) draw(0);
    $("#play").textContent = "暂停";
    timer = setInterval(() => {
      const i = +$("#round").value + 1;
      draw(i);
      if (i === 10) stop();
    }, 1200);
  };
  $(".mobile").onclick = () => {
    $(".mobile").textContent = $("aside").classList.toggle("open")
      ? "收起教程"
      : "展开教程";
  };
  page(0);
  draw(10);
}
$("form").onsubmit = async (e) => {
  e.preventDefault();
  const out = $("#answer");
  const fields = all("form button,form textarea,.filters button,#item");
  fields.forEach((x) => (x.disabled = true));
  out.textContent = "正在请求本机模型…";
  try {
    const r = await fetch("/contrast22", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        q: $("#query").value,
        question: $("#question").value,
      }),
    });
    if (!r.ok) throw Error("无法连接本机课堂。");
    const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
    let buf = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) throw Error("本次推理未完成。");
      buf += value;
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        const event = JSON.parse(line);
        if (event.error) throw Error(event.error);
        if (event.progress) out.textContent = event.progress;
        if (event.result) {
          const { before, after, round } = event.result;
          const show = (v) => yes(v[1] > v[0]) + "（" + v.join("、") + "）";
          out.textContent =
            "现场复测　出厂 " +
            show(before) +
            " → 第 " +
            round +
            " 轮 " +
            show(after) +
            "。括号内为「否、是」的原始分数。卸载后已复核恢复。";
          return;
        }
      }
    }
  } catch (err) {
    out.textContent = err.message;
  } finally {
    fields.forEach((x) => (x.disabled = false));
  }
};
fetch("/growth.json")
  .then((r) => r.json())
  .then((r) => {
    data = r;
    setup();
  })
  .catch(() => {
    $("#feed").textContent = "读取实验结果失败，请检查本机课堂服务。";
  });
