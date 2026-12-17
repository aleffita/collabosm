// Bound to the reviewed llama-ui build by live_chat.webui_bundle().
// The UI persists attribution through its own message transaction.
let gwenStreamHeaders = () => ({});
const gwenDisplay = name => /^qwen4(?:$|-)/i.test(name || "") ? "Gwen" : name;
const gwenHuman = () => {
  try {
    const p = JSON.parse(localStorage.getItem("collabosm.profile") || "{}");
    if (p.name && /^#[0-9a-f]{6}$/i.test(p.color)) return p;
  } catch {}
  return {name: "Alefita", color: "#ff1493"};
};
function gwenLabel(node, msg, assistant) {
  const model = gwenDisplay(msg.model || cr.activeModelId || "Gwen");
  // The two historical self-signed replies predate stored participant IDs.
  // This cosmetic fallback never grants membership or permission.
  const signed = !assistant && !msg.collabosmMember && /^Astra here[.,] /.test(msg.content || "");
  const who = assistant ? {name: model, color: "#2F6F6F"} :
    msg.collabosmMember || (signed ? {name: "Astra", color: "#a78bfa"} : gwenHuman());
  node.dataset.speaker = String(who.handle || who.name).slice(0, 48);
  node.dataset.localHuman = String(!assistant && !msg.collabosmMember && !signed);
  node.dataset.side = assistant ? "model" : "person";
  node.style.setProperty("--speaker-color", /^#[0-9a-f]{6}$/i.test(who.color) ? who.color : "#a78bfa");
  node.setAttribute("aria-label", node.dataset.speaker + (signed ? " (self-signed)" : "") + " · message");
}
const groupStyle = document.createElement("style");
groupStyle.textContent = `
  [data-speaker]::before {
    content: attr(data-speaker);
    color: var(--speaker-color);
    font: 700 13px/1.55 system-ui,sans-serif;
    letter-spacing: .015em;
    display: block;
    width: max-content;
    max-width: 100%;
    padding: 2px 11px;
    border-radius: 999px;
    margin: 0 0 7px;
    background: color-mix(in srgb, var(--speaker-color) 10%, transparent);
    border: 1px solid color-mix(in srgb, var(--speaker-color) 26%, transparent);
    align-self: flex-start;
  }
  [data-side="model"]::before { background: var(--speaker-color); color: white; }
  [data-side="person"]::before { margin-left:auto; align-self:flex-end; }
`;
document.head.append(groupStyle);
window.addEventListener("storage", e => {
  if (e.key === "collabosm.profile") {
    const p = gwenHuman();
    for (const node of document.querySelectorAll('[data-local-human="true"]')) {
      node.dataset.speaker = p.name;
      node.style.setProperty("--speaker-color", p.color);
      node.setAttribute("aria-label", p.name + " · message");
    }
  }
});
// An unsent draft never leaves the tab. Share only the room ID and a short
// presence lease so a second tab editing the same conversation also has priority.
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
      Qr.addServer({id, displayName: "CollabOSM · Gwen", url, enabled: true, useProxy: false});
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
    const speaker = user?.collabosmMember?.handle || user?.collabosmMember?.name || (typeof gwenHuman === "function" ? gwenHuman().name : "");
    return {tab, posted_id:user?.id || "", posted:String(user?.content || "").slice(-16032), speaker,
      head: String(last.id), role: typing ? "typing" : last.role, busy, tool,
      text: !busy && last.role === Tr.ASSISTANT ? String(last.content || "").slice(-32000) : ""};
  }
  async function run(turn, author) {
    running = true;
    let outcome = "failed";
    try {
      const identity = {...author, member: turn.member, turn: turn.id};
      await An.sendMessage("[" + (author.handle || author.name) + "] " + turn.text, [], identity);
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
      const {turn, author, context_request} = await r.json();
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
