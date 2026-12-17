const test=require("node:test"),assert=require("node:assert/strict");
const root="../src/collabosm/assets/guest/";
const render=require(root+"render.js")(require(root+"markdown-it.min.js"),require(root+"katex.min.js"));
test("Public Markdown renders formatting and math, suppresses active markup and remote images",()=>{
 const html=render("# Title\n\n**Bold**\n\n|a|b|\n|-|-|\n|1|2|\n\n~~~js\nx=2\n~~~\n\n$y^2$ and \\(x+1\\)\n\n<script>bad()</script>\n\n![private](https://example.org/image) [bad](javascript:bad)");
 for(const part of ["<h1>","<strong>Bold</strong>","<table>","<pre>","<math","&lt;script&gt;"])assert.ok(html.includes(part),part);
 assert.doesNotMatch(html,/<script>|<img|href="javascript:/);
});
test("The public branch contains visible turns only",()=>{
 const src=require("node:fs").readFileSync("src/collabosm/assets/live-chat.js","utf8");
 const c={localStorage:{getItem:()=>null}};
 require("node:vm").runInNewContext(src.slice(0,src.indexOf("const groupStyle")),c);
 const rows=c.gwenHistory([
  {id:1,role:"system",content:"secret"},
  {id:2,role:"user",content:"hello",extra:["secret"],collabosmMember:{name:"Ana",kind:"human",handle:"Ana#4567",color:"#456789",receipt:"secret"}},
  {id:3,role:"assistant",content:"<think>secret</think>**Hi**",reasoningContent:"secret"},
  {id:4,role:"tool",content:"secret"},{id:5,role:"user",isSynthetic:true,content:"secret"}
 ]);
 assert.equal(rows.length,2);assert.equal(rows[0].speaker,"Ana");assert.equal(rows[1].text,"**Hi**");
 assert.ok(!JSON.stringify(rows).includes("secret"));
});
