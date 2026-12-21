// Offline JS smoke test, no web server or external packages required.
const assert = require("node:assert/strict");
const html = require("node:fs").readFileSync("实验对照.html", "utf8");
const src = html.split("<script>")[1].split("</script>")[0];
const nodes = {};
global.document = {getElementById(k){
  assert(html.includes('id="'+k+'"'));
  return nodes[k] ??= {value: k==='budget'?8:0, replaceChildren(...args){this.options=args;this.value=0}};
}};
global.Option = class {constructor(text,value){Object.assign(this,{text,value})}};
require("node:vm").runInThisContext(src);
for (const split of ["transfer","fresh"]) {
  nodes[split].onclick();
  assert.equal(nodes.query.options.length,200);
  for (let i=0;i<200;i++){
    nodes.query.value=i;
    nodes.query.onchange();
    assert(nodes.trace.innerHTML.includes('期望选择'));
  }
}
for(const part of ['runs','long']){
  nodes[part].onclick();
  for(const budget of [4,8,12]){
    nodes.budget.value=budget;
    nodes.budget.oninput();
    assert(nodes.mem.innerHTML.includes('4B') && nodes.mem.innerHTML.includes('9B'));
    assert.equal(nodes.mem.innerHTML.split('<tr>').length, part==='runs'?12:6);
    assert(nodes.verdict.textContent.includes('9B'));
    assert(!/undefined|NaN/.test(nodes.startup.innerHTML));
    assert(!/undefined|NaN/.test(nodes.mem.innerHTML));
  }
}
for(let i=0;i<50;i++){
  nodes.call.value=i;
  nodes.call.onchange();
  assert(!/undefined|NaN/.test(nodes.responses.innerHTML));
}
for(const k of ["trace","schema","score","responses"])assert(!/undefined|NaN/.test(nodes[k].innerHTML));
console.log("All 400 query views, 50 tool views and budget controls passed.");
