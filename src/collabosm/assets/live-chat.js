// Adapter for the pinned upstream WebUI. Receipts stay out of message history.
let gwenStreamHeaders = () => ({});
const gwenDisplay = name => /^qwen4(?:$|-)/i.test(name || "") ? "Gwen" : name;
const gwenHuman = () => {
  let p;
  try { p=JSON.parse(localStorage.getItem("collabosm.profile") || "null"); } catch {}
  if (!p?.name || !/^#[0-9a-f]{6}$/i.test(p.color)) p={name:"Pessoa",color:"#FF1493"};
  return {kind:"human",local:true,name:p.name,color:p.color,handle:p.name+"#"+p.color.slice(1,5).toUpperCase()};
};
function gwenHistory(messages) {
  return messages.filter(m=>!m.isSynthetic && ["user","assistant"].includes(m.role) && typeof m.content==="string")
    .map(m=>{
      const host=m.role==="assistant", agent=host||gwenIsAgent(m);
      const who=host?{name:"Gwen",color:gwenColor}:m.collabosmMember||(agent?{name:"Astra",color:"#A78BFA"}:gwenHuman());
      const text=gwenClean(m).replace(/<think>[\s\S]*?(?:<\/think>|$)/gi,"");
      return {id:String(m.id),kind:agent?"model":"human",speaker:agent?(who.handle||who.name):who.name,color:who.color,text};
    }).filter(m=>m.text.trim());
}
let gwenColor="#110E3F";
function gwenIsAgent(msg) {
  return msg.collabosmMember ? msg.collabosmMember.kind !== "human" : /^Astra here[.,] /.test(msg.content || "");
}
function gwenClean(msg) {
  const who=msg.collabosmMember;
  const content=msg.content || "";
  if (who && !who.kind && who.member) {
    for (const label of [who.handle,who.name]) {
      const signature="["+label+"] ";
      if (label && content.startsWith(signature)) return content.slice(signature.length);
    }
  }
  return content;
}
async function gwenApiMessage(msg) {
  const wire=await zn.convertDbMessageToApiChatMessageData({...msg,content:gwenClean(msg)});
  if (msg.role==="user" && !msg.isSynthetic) {
    const who=msg.collabosmMember || (gwenIsAgent(msg) ? {name:"Astra",color:"#A78BFA"} : gwenHuman());
    wire.gwen_speaker={name:who.name,color:who.color,kind:gwenIsAgent(msg)?"model":"human"};
  }
  return wire;
}
function gwenLabel(node,msg,assistant) {
  const agent=assistant || gwenIsAgent(msg);
  const who=assistant ? {name:gwenDisplay(msg.model||cr.activeModelId||"Gwen"),color:"#110E3F"} :
    msg.collabosmMember || (agent ? {name:"Astra",color:"#A78BFA"} : gwenHuman());
  node.dataset.speaker=String(agent ? who.handle || who.name : who.name).slice(0,48);
  if(assistant) node.dataset.gwen="true";
  node.dataset.side=agent?"model":"person";
  node.style.setProperty("--speaker-color",/^#[0-9a-f]{6}$/i.test(who.color)?who.color:"#A78BFA");
  node.setAttribute("aria-label",node.dataset.speaker+" · message");
}
const groupStyle=document.createElement("style");
groupStyle.textContent=`
 [data-gwen] {--speaker-color:var(--gwen-color,#110E3F)!important}
 [data-gwen][data-speaker]::before {background-color:var(--speaker-color);color:#fff;border:0;padding:3px 12px}
 html.gwen-portrait [data-gwen][data-speaker]::before {background-image:radial-gradient(circle at 13px 50%,transparent 12px,var(--speaker-color) 13px),url(/guest/assets/avatar.png?v=2);background-position:left center;background-size:100% 100%,26px 26px;background-repeat:no-repeat;padding-left:33px}
 @supports (color:contrast-color(red)){[data-gwen][data-speaker]::before{color:contrast-color(var(--speaker-color))}}
 [data-speaker]::before {content:attr(data-speaker);font:700 13px/1.55 system-ui,sans-serif;display:block;width:max-content;max-width:100%;padding:2px 11px;border-radius:999px;margin:0 0 7px;align-self:flex-start;color:color-mix(in srgb,var(--speaker-color) 75%,white);background:color-mix(in srgb,var(--speaker-color) 14%,transparent);border:1px solid color-mix(in srgb,var(--speaker-color) 33%,transparent)}
 [data-side=model].chat-message-user {align-items:flex-start!important; width:100%}
 [data-side=model].chat-message-user .chat-message-user-bubble {max-width:100%!important;width:100%;padding:0!important;background:transparent!important;backdrop-filter:none!important;overflow:visible!important;border-radius:0!important;box-shadow:none!important}
 [data-side=model].chat-message-user .markdown-user-content {max-width:100%;white-space:normal}
 [data-side=model].chat-message-user .justify-end {justify-content:flex-start!important}
 [data-side=person][data-speaker]::before {margin-left:auto;align-self:flex-end;color:#fff;background:color-mix(in srgb,var(--speaker-color) 40%,#110e23);border:0;padding:3px 12px}
 [data-side=person] .chat-message-user-bubble {background:color-mix(in srgb,var(--speaker-color) 24%,#151820)!important;color:#fff!important;box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--speaker-color) 42%,transparent)}
`;
document.head.append(groupStyle);
if(typeof Image!=="undefined"){
  const portrait=new Image();
  portrait.onload=()=>document.documentElement.classList.add("gwen-portrait");
  portrait.src="/guest/assets/avatar.png?v=2";
}
// Broadcast only a short presence lease. Drafts go to private storage.
function gwenFloor(doc, room, bus, now = () => performance.now()) {
  const selector = '[data-slot="input-area"] textarea, [data-slot="input-area"] [contenteditable="true"], .chat-screen-form-wrapper textarea, .chat-screen-form-wrapper [contenteditable="true"]';
  const peers = new Map();
  let until = 0, composing = null, lastRoom = null;
  const hasText = el => !!(el.value ?? el.textContent ?? "").replace(/[\u200b\ufeff]/g, "").trim();
  const local = () => now() < until || !!composing?.isConnected ||
    !!doc.querySelector('[data-slot="input-area"] .py-5[style*="scroll-padding"]') ||
    Array.from(doc.querySelectorAll(selector)).some(hasText);
  function broadcast() {
    const id = room();
    const held = id && local();
    if (lastRoom && (!held || lastRoom !== id))
      bus?.postMessage({id:lastRoom, held:false});
    if (held) bus?.postMessage({id, held:true});
    lastRoom = held ? id : null;
  }
  function input(e) {
    const el = e.target.closest?.(selector);
    if (!el) return;
    if (e.type === "compositionstart") composing = el;
    if (e.type === "compositionend" || e.type === "blur") composing = null;
    until = now() + 2500;
    broadcast();
  }
  for (const type of ["beforeinput", "input", "paste", "compositionstart", "compositionend", "blur", "drop"])
    doc.addEventListener(type, input, true);
  if (bus) bus.onmessage = ({data}) => {
    if (data?.id !== room()) return;
    if (data.held) peers.set(data.id, now() + 6500);
    // Let the lease expire on release. Another tab may still hold the room.
  };
  return {broadcast, held: () => local() || now() < (peers.get(room()) || 0)};
}
(() => {
  const params = new URLSearchParams(location.search);
  if (params.get("embed") !== "1") return;
  let thread = params.get("live");
  let online = false;
  window.addEventListener("message", event => {
    if (event.origin !== location.origin || event.source !== parent ||
        event.data?.kind !== "collabosm-share") return;
    thread = event.data.id;
    online = false;
  });
  window.addEventListener("message",e=>{
    if(e.origin===location.origin && e.source===parent && e.data?.kind==="gwen-color" && /^#[0-9A-Fa-f]{6}$/.test(e.data.color)){
      gwenColor=e.data.color;
      document.documentElement.style.setProperty("--gwen-color",gwenColor);
    }
  });
  const tab = crypto.randomUUID();
  gwenStreamHeaders = id => thread && (id || gt.activeConversation?.id) === thread &&
    gt.activeConversation?.id === thread ? {"X-CollabOSM-Room":thread,"X-CollabOSM-Tab":tab} : {};
  let updating = false;
  window.addEventListener("message", e => {
    if (e.origin !== location.origin || e.source !== parent || e.data?.kind !== "collabosm-upgrade") return;
    const room = gt.activeConversation?.id;
    if (running || An.isEditing() || An.isStreaming() || An.isChatLoadingInternal(room) ||
        jl.isRunning(room) || Qr.resources.hasAttachments || !gwenDraftsReady() || result.finished) return;
    updating = true;
    parent.postMessage({kind:"collabosm-upgrade-ready", room},location.origin);
  });
  const url = location.origin + "/control/gwen/mcp";
  const id = "collabosm-gwen-local";
  const floor = gwenFloor(document, () => gt.activeConversation?.id,
    typeof BroadcastChannel === "function" ? new BroadcastChannel("collabosm-draft-v1") : null);
  let installed = false;
  let running = false;
  let result = {};
  function install() {
    const servers = Qr.getServers();
    if (!servers.some(s => s.id === id || s.url === url) &&
        !localStorage.getItem(id + "-configured")) {
      Qr.addServer({id, displayName: "Gwen · memória e pesquisa", url, enabled: true, useProxy: false});
      localStorage.setItem(id + "-configured", "1");
    }
    installed = true;
  }
  function snapshot() {
    const c = gt.activeConversation;
    const last = gt.activeMessages.at(-1);
    if (!c || c.id !== thread || !last || location.hash !== "#/chat/" + thread) return;
    const typing = floor.held();
    const busy = updating || typing || running || An.isChatLoadingInternal(thread) || An.isEditing() ||
      jl.isRunning(thread) || Qr.resources.hasAttachments;
    const tool = Qr.getServers().some(s => s.url === url && s.enabled);
    const user = gt.activeMessages.findLast?.(m => m.role === "user" && !m.isSynthetic);
    const speaker = (user?.collabosmMember?.kind==="human" ? user.collabosmMember.name : user?.collabosmMember?.handle) || user?.collabosmMember?.name || (typeof gwenHuman === "function" ? gwenHuman().name : "");
    const owner = typeof gwenHuman === "function" ? gwenHuman() : {};
    return {tab,owner_name:owner.name,owner_color:owner.color,posted_color:user?.collabosmMember?.color||owner.color,
      posted_kind:user?.collabosmMember && user.collabosmMember.kind!=="human"?"model":"human", posted_id:user?.id || "", posted:String(user?.content || "").slice(-16032), speaker,
      head: String(last.id), role: typing ? "typing" : last.role, busy, tool,
      text: !busy && last.role === Tr.ASSISTANT ? String(last.content || "").slice(-32000) : ""};
  }
  async function run(turn, author) {
    running = true;
    let outcome = "failed";
    try {
      const identity = {...author, kind:author.kind||"model", turn:turn.id};
      await An.sendMessage(turn.text, [], identity);
      const last = gt.activeMessages.at(-1);
      if (gt.activeConversation?.id === thread && last?.role === Tr.ASSISTANT &&
          last.content && String(last.id) !== turn.head && !An.errorDialogState)
        outcome = "completed";
    } finally {
      running = false;
      result = {finished: turn.id, outcome};
    }
  }
  async function poll() {
    try {
      floor.broadcast();
      parent.postMessage({kind: "collabosm-thread", id: gt.activeConversation?.id, online, typing:floor.held()}, location.origin);
      online = false;
      if (!installed) install();
      if (!thread || !/^[a-f0-9-]{36}$/i.test(thread)) return;
      const state = snapshot();
      if (!state) return;
      const target = thread;
      const r = await fetch("/control/live/" + target + "/poll", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({...state, ...result}), cache: "no-store"
      });
      if (!r.ok) return;
      const {turn, author, context_request, working=[], owner_color, history_request, gwen_color} = await r.json();
      if (gwen_color && gwen_color!==gwenColor && /^#[0-9A-Fa-f]{6}$/.test(gwen_color)){
        gwenColor=gwen_color;
        document.documentElement.style.setProperty("--gwen-color",gwenColor);
      }
      if(history_request && target===thread && snapshot()?.head===history_request && !snapshot()?.busy){
        const rows=gwenHistory(gt.activeMessages);
        await fetch("/control/live/"+target+"/history?tab="+tab+"&head="+encodeURIComponent(history_request),
           {method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(rows)});
      }
      if(owner_color && /^#[0-9a-f]{6}$/i.test(owner_color) && target===thread && gwenHuman().color===state.owner_color){
        localStorage.setItem("collabosm.profile",JSON.stringify({name:state.owner_name,color:owner_color}));
        parent.postMessage({kind:"gwen-profile-color",thread:target},location.origin);
      }
      parent.postMessage({kind:"gwen-activity",thread:target,working},location.origin);
      if (context_request && thread === target && snapshot()?.head === state.head && !snapshot()?.busy) {
        const messages = gt.activeMessages.filter(m => !m.isSynthetic && ["user","assistant"].includes(m.role))
          .slice(-8).map(m => ({role:m.role, text:String(m.content || "").replace(/<think>[\s\S]*?<\/think>/gi,"").slice(0,6000)}));
        await fetch("/control/live/"+target+"/context/"+encodeURIComponent(context_request)+"?tab="+tab,
          {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(messages)});
      }
      online = true;
      result = {};
      if (turn) {
        // Give pending human input events a chance to run before committing.
        await new Promise(resolve => setTimeout(resolve, 250));
        const current = snapshot();
        if (updating || !author || thread !== target || !current || current.busy || current.head !== turn.head)
          result = {finished: turn.id, outcome: "conflict"};
        else void run(turn, author).catch(() => {});
      }
    } catch {
      // A transient disconnect must never cause a second send.
    } finally {
      setTimeout(poll, 1500);
    }
  }
  setTimeout(poll, 1400);
})();
