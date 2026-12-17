// Run with node --test tests/group_panel.cjs. Pure client state, no Chrome.
const test = require("node:test");
const {strict: assert} = require("node:assert");
const fs = require("node:fs");
const vm = require("node:vm");
const src = fs.readFileSync("src/collabosm/assets/control.js","utf8");
const origin = "http://127.0.0.1:3020";
const id = "00000000-0000-4000-8000-000000000001";

async function load(path) {
  const nodes = {}, events = {};
  const node = () => ({
    style: {}, dataset: {}, classList: {toggle(){}}, addEventListener(){},
    querySelector(){return this.frame}, replaceChildren(f){this.frame = f},
    hasChildNodes(){return !!this.frame}
  });
  const app = {
    document: {getElementById:k=>nodes[k]??=node(),querySelectorAll:()=>[],
      addEventListener:(k,v)=>events[k]=v,createElement:node},
    window: {addEventListener(){}, history: {replaceState(){}}},
    location: new URL(path,origin), URL, URLSearchParams,
    localStorage: {getItem:()=>null,setItem(){}},
    fetch: async()=>({ok:true,json:async()=>({stage:"ready",allocation:{session:"local"},
      local_key:"test-only",recipes:[],models:[],gpus:[],ledger:[],colab:{},live_model:"Qwen4",events:[]})}),
    setInterval(){},setTimeout,clearTimeout
  };
  vm.createContext(app);
  await vm.runInContext(src.replace("refresh(true);\nlet pendingRefresh", "let pendingRefresh") + "\nrefresh(true)",app);
  return {nodes, events, app};
}
test("Panel tabs never claim the live thread or overwrite the active iframe", async()=>{
  const live = await load("/?live="+id);
  const first = live.nodes.conversation.frame;
  assert.ok(first.src.endsWith("#/chat/"+id));
  for (const name of ["session","history","keys","settings"]) {
    const panel = await load("/shell?panel="+name+"&live="+id);
    assert.equal(vm.runInContext("view",panel.app),name);
    assert.equal(panel.nodes.conversation.frame,undefined);
    assert.equal(panel.nodes.app.hidden,false);
    assert.equal(panel.nodes["live-toggle"].hidden,true);
    assert.equal(vm.runInContext("state.live_model",panel.app),"Gwen");
    await live.events.click({preventDefault(){},target:{closest:()=>({dataset:{nav:name}})}});
    assert.equal(live.nodes.conversation.frame,first);
    assert.equal(live.nodes.app.hidden,false);
  }
  await live.events.click({preventDefault(){},target:{closest:()=>({dataset:{nav:"chat"}})}});
  assert.equal(live.nodes.conversation.frame,first);
  assert.equal(live.nodes["chat-profile"].textContent,"Pessoa ⚙");
  assert.equal(live.nodes["chat-profile"].style.color,"#FF1493");
});
