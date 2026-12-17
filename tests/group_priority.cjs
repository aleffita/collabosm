const test = require("node:test");
const {strict: assert} = require("node:assert");
const fs = require("node:fs");
const vm = require("node:vm");
const source = fs.readFileSync("src/collabosm/assets/live-chat.js", "utf8");
const live = source.slice(source.indexOf("function gwenFloor"));
const room = "00000000-0000-4000-8000-000000000001";

function fixture() {
  let clock = 10, file = false;
  const handlers = {}, signals = [], timers = [], sends = [], bodies = [], posts = [];
  const input = {value: "", isConnected: true, closest: () => input};
  const doc = {
    addEventListener: (name, fn) => handlers[name] = fn,
    querySelectorAll: () => [input],
    querySelector: () => file ? {} : null
  };
  let respond = () => ({});
  const ctx = {
    URLSearchParams, location: {origin:"http://localhost",search:"?embed=1&live="+room,hash:"#/chat/"+room},
    crypto: {randomUUID:()=>room}, performance: {now:()=>clock},
    window: {addEventListener(){}}, document:doc, parent:{postMessage:msg=>posts.push(msg)},
    gt:{activeConversation:{id:room},activeMessages:[{id:"last",role:"assistant",content:"previous reply"}]},
    Tr:{ASSISTANT:"assistant"}, jl:{isRunning:()=>false},
    An:{isChatLoadingInternal:()=>false,isEditing:()=>false,sendMessage:async msg=>sends.push(msg)},
    Qr:{resources:{hasAttachments:false},getServers:()=>[{id:"collabosm-gwen-local"}]},
    BroadcastChannel:class {constructor(){signals.push(this)} postMessage(msg){signals.push(msg)}},
    setTimeout:(fn,ms)=>ms===250 ? queueMicrotask(fn) : timers.push(fn),
    fetch:async(path,opts)=>{bodies.push(JSON.parse(opts.body));return {ok:true,json:respond}}
  };
  vm.runInNewContext(live,ctx);
  return {input,ctx,sends,bodies,signals,posts,step:()=>timers.shift()(),
    reply:fn=>respond=fn, advance:ms=>clock+=ms, attach:v=>file=v,
    emit:t=>handlers[t]({type:t,target:input})};
}

test("Unsent drafts retain priority through long pauses and never enter presence data",async()=>{
  const x=fixture();
  x.input.value="unsent-private";
  x.emit("input");
  x.advance(120000);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  assert.equal(x.bodies.at(-1).role,"typing");
  assert.ok(!JSON.stringify([x.bodies,x.signals,x.posts]).includes("unsent-private"));
  x.input.value="";
  x.emit("input");
  x.advance(2400);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  x.advance(101);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,false);
});

test("IME composition, attachment, rich input and another tab all hold the turn",async()=>{
  const x=fixture();
  x.emit("compositionstart");
  x.advance(8000);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  x.emit("compositionend");
  x.advance(5000);
  x.attach(true);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  x.attach(false);
  delete x.input.value;
  x.input.textContent="draft";
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  x.input.textContent="";
  x.signals[0].onmessage({data:{id:room,held:true}});
  await x.step();
  assert.equal(x.bodies.at(-1).busy,true);
  x.advance(6600);
  await x.step();
  assert.equal(x.bodies.at(-1).busy,false);
});

test("Input racing an already claimed MCP request rejects it, with no replay",async()=>{
  const x=fixture();
  const offer={turn:{id:"turn",member:"member",head:"last",text:"hello"},author:{name:"Gemini"}};
  x.reply(()=>{x.emit("beforeinput");return offer});
  await x.step();
  assert.equal(x.sends.length,0);
  x.reply(()=>({}));
  await x.step();
  assert.equal(x.bodies.at(-1).outcome,"conflict");
  x.advance(3000);
  await x.step();
  assert.equal(x.sends.length,0);
  x.reply(()=>offer);
  await x.step();
  assert.deepEqual(x.sends,["hello"]);
});

test("Human labels have no suffix, model identifiers survive, only public fields enter inference",async()=>{
  const ctx={document:{createElement:()=>({}),head:{append(){}}},
    zn:{convertDbMessageToApiChatMessageData:async m=>({role:m.role,content:m.content})}};
  vm.runInNewContext(source.slice(0,source.indexOf("function gwenFloor")),ctx);
  const node={dataset:{},style:{setProperty(){}},setAttribute(){}};
  for(const kind of ["human","model"]){
    const m={role:"user",content:"**hello**",collabosmMember:{
      name:"Chris",handle:"Chris#508A",kind,color:"#508A77",receipt:"private"}};
    ctx.gwenLabel(node,m,false);
    assert.equal(node.dataset.speaker,kind==="human"?"Chris":"Chris#508A");
    assert.equal(node.dataset.side,kind==="human"?"person":"model");
    const raw=await ctx.gwenApiMessage(m);
    assert.equal(raw.content,"**hello**");
    assert.equal(raw.gwen_speaker.kind,kind);
    assert.equal(raw.gwen_speaker.color,"#508A77");
    assert.ok(!JSON.stringify(raw).includes("private"));
  }
});
