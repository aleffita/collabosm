const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync("src/collabosm/assets/control.js", "utf8");
const moduleText = source.slice(source.indexOf("const identityDialog"),source.indexOf("const profileDialog"));

function fixture() {
  const nodes = new Map();
  const element = tag => ({
    tag,value:"",children:[],dataset:{},addEventListener(){},focus(){},setAttribute(){},
    append(...items){this.children.push(...items)},
    replaceChildren(...items){this.children=items},
    set textContent(value){this.text=value;this.children=[]},
    get textContent(){return this.text},
    showModal(){this.open=true}, close(){this.open=false}
  });
  function $(id) {
    if (!nodes.has(id)) nodes.set(id,element(id));
    return nodes.get(id);
  }
  const buttons = ["identity","notes","proposals","history"].map(tab=>{
    const el = $(tab);
    el.dataset.gwenView=tab;
    return el;
  });
  $("identity-dialog").querySelectorAll = ()=>buttons;
  const raw = "<invalid html>";
  async function fetch(path,opts) {
    const payload = {identity:"initial",revision:"abc123",proposals:[]};
    if (path.endsWith("/edit")) {
      assert.equal(JSON.parse(opts.body).revision,"abc123");
      return {ok:false,status:409};
    }
    if (path.includes("/notes?")) return {ok:true,json:async()=>({total:1,matches:[{id:"abc",title:raw,excerpt:"source"}]})};
    if (path.endsWith("/notes/abc")) return {ok:true,json:async()=>({markdown:raw})};
    return {ok:true,json:async()=>payload};
  }
  const ctx = {$,fetch,document:{createElement:element},window:{addEventListener(){},confirm:()=>true}};
  vm.runInNewContext(moduleText,ctx);
  return $;
}

test("Identity editor preserves the local text on a revision conflict",async()=>{
  const $=fixture();
  await $("identity").onclick();
  const panel=$("identity-content");
  panel.children[0].children[1].onclick();
  const field=panel.children[1];
  field.value="Changed";
  field.oninput();
  panel.children[2].children[2].onclick();
  await new Promise(resolve=>setImmediate(resolve));
  assert.match($("identity-message").textContent,/Outra versão/);
  assert.equal(field.value,"Changed");
  assert.equal(field.readOnly,false);
});

test("Markdown and memory titles remain literal text",async()=>{
  const $=fixture();
  await $("notes").onclick();
  await new Promise(resolve=>setImmediate(resolve));
  const row=$("identity-content").children[1].children[1];
  assert.equal(row.children[0].textContent,"<invalid html>");
  row.open=true;
  await row.ontoggle();
  assert.equal(row.children[1].textContent,"<invalid html>");
});
