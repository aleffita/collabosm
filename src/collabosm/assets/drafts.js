// Only the composer and the private storage endpoints see these bytes.
const gwenDrafts = new Map();
let gwenLastInput = 0;
let gwenDraftDB;
const gwenDraftRoom = t => t.getChatId() || "new";
function gwenDraftStatus(room, status) {
  parent.postMessage({kind:"collabosm-draft", room, status}, location.origin);
}
async function gwenLocalDraft(room, record) {
  gwenDraftDB ??= new Promise((resolve, reject) => {
    const open = indexedDB.open("collabosm-composer-v1", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("drafts");
    open.onsuccess = () => resolve(open.result);
    open.onerror = () => reject(open.error);
  });
  const db = await gwenDraftDB;
  return new Promise((resolve, reject) => {
    const tx = db.transaction("drafts", record === undefined ? "readonly" : "readwrite");
    const store = tx.objectStore("drafts");
    const query = record === undefined ? store.get(room) : record === null ?
      store.delete(room) : store.put(record, room);
    tx.oncomplete = () => resolve(query.result);
    tx.onabort = () => reject(tx.error);
  });
}
const gwenFileCache = new WeakMap();
function gwenDataURL(file) {
  if (!gwenFileCache.has(file)) gwenFileCache.set(file, new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result);
    r.onerror = () => reject(r.error);
    r.readAsDataURL(file);
  }));
  return gwenFileCache.get(file);
}
async function gwenPackDraft(value) {
  if (!value.message && !value.files.length) return "";
  const files = await Promise.all(value.files.map(async item => {
    const {file, preview, ...meta} = item;
    if (item.isLoading || item.loadError) throw Error("attachment pending");
    if (!file) return {...meta, preview};
    return {...meta, originalName:file.name, modified:file.lastModified, mime:file.type,
      bytes:await gwenDataURL(file), hasPreview:!!preview};
  }));
  return JSON.stringify({message:value.message, files});
}
function gwenUnpackDraft(payload) {
  if (!payload) return {message:"",files:[]};
  const value = JSON.parse(payload);
  value.files = value.files.map(item => {
    const {bytes, modified, originalName, mime, hasPreview, ...meta} = item;
    if (!bytes) return meta;
    const binary = atob(bytes.slice(bytes.indexOf(",")+1));
    const array = new Uint8Array(binary.length);
    for (let i=0;i<binary.length;i++) array[i] = binary.charCodeAt(i);
    const file = new File([array], originalName, {type:mime,lastModified:modified});
    return {...meta, file, preview:hasPreview ? bytes : undefined};
  });
  return value;
}
const gwenDraftURL = id => "/control/drafts/" + encodeURIComponent(id);
function gwenSchedule(d, ms=400) {
  clearTimeout(d.timer);
  d.timer = setTimeout(()=>void gwenFlush(d), ms);
}
async function gwenFlush(d) {
  if (d.writing || !d.loaded || !d.dirty || d.conflict) return;
  d.writing = true;
  const revision = d.change;
  try {
    const payload = await gwenPackDraft(d.value);
    if (revision !== d.change) return;
    const body = JSON.stringify({version:d.version, payload});
    const res = await fetch(gwenDraftURL(d.id), {method:"POST", body,
      keepalive:body.length < 15000, headers:{"Content-Type":"application/json"}});
    if (res.status === 409) {
      d.conflict = true;
      gwenDraftStatus(d.id, "Conflito entre abas · cópia local preservada");
      return;
    }
    if (res.status === 413) {
      d.conflict = true;
      gwenDraftStatus(d.id, "Anexo grande demais · confira a cópia local");
      return;
    }
    if (!res.ok) throw Error("draft save");
    d.version = (await res.json()).version;
    if (revision === d.change) {
      d.dirty = false;
      await gwenLocalDraft(d.id, {version:d.version, value:d.value, dirty:false}).catch(()=>{});
      if (revision === d.change) gwenDraftStatus(d.id, payload ? "Rascunho salvo" : "");
    } else {
      await gwenLocalDraft(d.id, {version:d.version, value:d.value, dirty:true}).catch(()=>{});
    }
  } catch {
    gwenDraftStatus(d.id, "Salvamento pendente");
  } finally {
    d.writing = false;
    if (d.dirty && !d.conflict) gwenSchedule(d, revision === d.change ? 4000 : 80);
  }
}
function gwenSaveChange(d, value) {
  d.value = value;
  d.change++;
  d.dirty = true;
  gwenLastInput = Date.now();
  gwenDraftStatus(d.id, d.conflict ? "Conflito entre abas" : "Salvando…");
  void gwenLocalDraft(d.id, {version:d.version, value, dirty:true}).catch(()=>{
    if (d.dirty) gwenDraftStatus(d.id, "Cópia local indisponível");
  });
  gwenSchedule(d);
}
async function gwenLoadDraft(d, t) {
  const local = await gwenLocalDraft(d.id).catch(()=>null);
  let remote;
  try {
    const response = await fetch(gwenDraftURL(d.id), {cache:"no-store"});
    if (!response.ok) throw Error("offline");
    remote = await response.json();
  } catch {
    if (!d.change && local && gwenDraftRoom(t) === d.id) {
      t.setMessage(local.value.message);
      t.setFiles(local.value.files);
    }
    gwenDraftStatus(d.id, "Servidor indisponível · sincronização pendente");
    setTimeout(()=>void gwenLoadDraft(d,t), 4000);
    return;
  }
  d.version = local?.dirty ? local.version : remote.version;
  const restored = local?.dirty ? local.value : gwenUnpackDraft(remote.payload);
  if (!d.change && gwenDraftRoom(t) === d.id && !t.getMessage() && !t.getFiles().length) {
    d.value = restored;
    t.setMessage(restored.message);
    t.setFiles(restored.files);
    if (restored.message || restored.files.length) gwenDraftStatus(d.id, "Rascunho recuperado");
  }
  d.loaded = true;
  if (local?.dirty && !d.change) {
    d.value = restored;
    d.dirty = true;
  }
  if (d.dirty) gwenSchedule(d);
}
function gwenDraftBind(t) {
  let bound;
  Kt(()=>{
    const id = gwenDraftRoom(t);
    const message = t.getMessage();
    const files = t.getFiles().map(item => ({...item}));
    if (bound !== id) {
      bound = id;
      let d = gwenDrafts.get(id);
      if (!d) {
        d = {id, change:0, version:0, dirty:false, loaded:false};
        gwenDrafts.set(id,d);
        void gwenLoadDraft(d,t);
      } else if (d.value && !message && !files.length) {
        t.setMessage(d.value.message);
        t.setFiles(d.value.files);
      }
      return;
    }
    const d = gwenDrafts.get(id);
    const old = d.value;
    if (old && old.message === message && old.files.length === files.length &&
        files.every((v,i) => ["id","name","size","isLoading","loadError","textContent","file","preview"]
          .every(key => v[key] === old.files[i][key]))) return;
    const safeFiles = files.map(item => {
      if (item.mcpPrompt) item.mcpPrompt = JSON.parse(JSON.stringify(item.mcpPrompt));
      return item;
    });
    gwenSaveChange(d, {message, files:safeFiles});
  });
}
function gwenDraftsReady() {
  return Date.now() - gwenLastInput > 3500 &&
    [...gwenDrafts.values()].every(d=>d.loaded && !d.writing && !d.dirty && !d.conflict);
}
window.addEventListener("pagehide",()=>{for(const d of gwenDrafts.values()) void gwenFlush(d)});
document.addEventListener("visibilitychange",()=>{
  if (document.hidden) for(const d of gwenDrafts.values()) void gwenFlush(d);
});
