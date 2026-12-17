// The guest never executes user HTML, follows image embeds or loads remote math assets.
function gwenMarkdown(markdownit, katex) {
  const md=markdownit({html:false,breaks:true,linkify:true,maxNesting:32});
  md.disable("image");
  md.validateLink=url=>/^https?:\/\//i.test(url);
  md.renderer.rules.link_open=(tokens,i,opts,env,self)=>{
    tokens[i].attrSet("rel","noreferrer noopener");
    tokens[i].attrSet("target","_blank");
    return self.renderToken(tokens,i,opts);
  };
  function math(text,display){
    try{return katex.renderToString(text,{displayMode:display,output:"mathml",trust:false,throwOnError:true,maxSize:12,maxExpand:200});}
    catch{return md.utils.escapeHtml(text);}
  }
  md.inline.ruler.before("escape","formula",(state,silent)=>{
    const src=state.src,at=state.pos;
    const delimiters=[["$$","$$"],["\\[","\\]"],["\\(","\\)"],["$","$"]];
    for (const [open,close] of delimiters){
      if(!src.startsWith(open,at))continue;
      const start=at+open.length,end=src.indexOf(close,start);
      if(end<=start||end-start>4000||end+close.length>state.posMax)return false;
      const value=src.slice(start,end);
      if(open==="$" && (/^\s|\s$/.test(value)||value.includes("\n")))return false;
      if(!silent){const token=state.push("formula","math",0);token.content=value;token.markup=open;}
      state.pos=end+close.length;return true;
    }
    return false;
  });
  md.renderer.rules.formula=(tokens,i)=>math(tokens[i].content,["$$","\\["].includes(tokens[i].markup));
  return text=>md.render(text);
}
if(typeof module!=="undefined")module.exports=gwenMarkdown;
