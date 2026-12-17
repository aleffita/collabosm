const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {File} = require("node:buffer");
const source = fs.readFileSync("src/collabosm/assets/drafts.js", "utf8");

function fixture() {
  const events = [];
  const ctx = {
    window:{addEventListener(){}}, document:{addEventListener(){}}, location:{origin:"http://localhost"},
    parent:{postMessage(m){events.push(m)}}, atob, File,
    FileReader:class {
      async readAsDataURL(file){
        this.result = "data:"+file.type+";base64,"+Buffer.from(await file.arrayBuffer()).toString("base64");
        this.onload();
      }
    },
    setTimeout(){}, clearTimeout(){}
  };
  vm.runInNewContext(source + "\nthis.drafts=gwenDrafts;", ctx);
  return {ctx,events};
}

test("Draft restores Unicode text, original attachment bytes and preview", async()=>{
  const {ctx} = fixture();
  const bytes = Buffer.from([0,255,32,100,0]);
  const file = new File([bytes],"ç.png",{type:"image/png",lastModified:777});
  const message = "Alefita 🌷\nGwen";
  const data = await ctx.gwenPackDraft({message,files:[{id:"x",file,preview:"blob:expired"}]});
  const restored = ctx.gwenUnpackDraft(data);
  const [item] = restored.files;
  assert.equal(restored.message,message);
  assert.equal(item.file.name,file.name);
  assert.equal(item.file.lastModified,777);
  assert.equal(item.file.type,file.type);
  assert.deepEqual(Buffer.from(await item.file.arrayBuffer()),bytes);
  assert.match(item.preview,/^data:image\/png;base64,/);
  assert.equal(await ctx.gwenPackDraft({message:"",files:[]}),"");
  await assert.rejects(ctx.gwenPackDraft({message,files:[{isLoading:true}]}),/pending/);
});

test("Another tab's newer draft blocks overwrite and unattended upgrades", async()=>{
  const {ctx,events} = fixture();
  const draft = {id:"new", change:1, loaded:true,dirty:true,value:{message:"private",files:[]},version:1};
  ctx.drafts.set("new",draft);
  let writes=0;
  ctx.fetch = async()=>{writes++;return {status:409}};
  assert.equal(ctx.gwenDraftsReady(),false);
  await ctx.gwenFlush(draft);
  await ctx.gwenFlush(draft);
  assert.equal(writes,1);
  assert.equal(draft.conflict,true);
  assert.equal(draft.value.message,"private");
  assert.equal(ctx.gwenDraftsReady(),false);
  assert.ok(!JSON.stringify(events).includes("private"));
});
