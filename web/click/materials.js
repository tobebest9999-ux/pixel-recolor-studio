const el = id => document.getElementById(id);
const popup = document.createElement('dialog');
popup.id='materials';
popup.innerHTML=`<header><button id="back-root">素材库</button><strong></strong><button id="close-lib">关闭</button></header>
<div class="items"></div><footer><span></span><button class="export" id="open-item" disabled>打开</button></footer>`;
document.body.append(popup);
const style = document.createElement("link");
style.rel="stylesheet"; style.href="/assets/materials.css"; document.head.append(style);
const board=popup.querySelector(".items"), info=popup.querySelector("footer span");
const open=el("open-item");
let target, dir, chosen, groups;
function button(text,id,parent,fn){
 const b=document.createElement("button"); b.type="button"; b.id=id; b.textContent=text; b.onclick=fn; parent.append(b);return b;
}
function src(name){return "/assets/素材库/"+encodeURIComponent(dir)+"/"+encodeURIComponent(name)}
function show(folder){
 dir=folder; chosen=null; open.disabled=true;
 board.replaceChildren();
 popup.querySelector("strong").textContent=folder?" / "+folder:"";
 el("back-root").disabled=!folder;
 info.textContent=folder?"选择 PNG 图片":"选择文件夹";
 const items=folder?groups[dir]:Object.keys(groups);
 for(const [i,name] of items.entries()){
  const b=button(name,"item-"+i,board,()=>{
   if(!dir) return show(name);
   chosen=name;open.disabled=false; info.textContent=name;
   for(const opt of board.children)opt.setAttribute("aria-pressed",String(opt===b));
  });
  if(folder){
   const img=new Image();img.src=src(name);img.alt="";b.prepend(img);
   b.ondblclick=()=>open.click();
  }else{
   b.className="folder";
   const emoji=document.createElement("span");emoji.textContent="📁";b.prepend(emoji);
  }
 }
}
el("back-root").onclick=()=>show(null);
el("close-lib").onclick=()=>popup.close();
open.onclick=async()=>{
 if(!chosen||open.disabled)return;
 const name=chosen, dest=target;
 open.disabled=true;
 try{
  const response=await fetch(src(name));
  if(!response.ok)throw Error();
  const dt=new DataTransfer();
  dt.items.add(new File([await response.blob()],name,{type:"image/png"}));
  if(!popup.open||name!==chosen||dest!==target)return;
  dest.files=dt.files;
  popup.close();
  for(const key of ["input","change"])dest.dispatchEvent(new Event(key,{bubbles:true}));
 }catch{info.textContent="读取失败，请重新选择。";open.disabled=false}
};
async function browse(id){
 target=el(id);
 try{
  const data=await fetch('/api/materials',{cache:'no-store'});
  if(!data.ok)throw Error();
  groups=await data.json();show(null);popup.showModal();
 }catch{target.click()}
}
const lib=button("打开素材库","lib",document.querySelector(".file-actions"),()=>browse('file'));
el("sample").after(lib);
if(el("grid-file")){
 const b=button("素材库","sheet-lib",el("grid-file").parentElement,()=>browse("grid-file"));
 el("grid-file").before(b);
}
const swatches=document.createElement('div');swatches.id="quick-colors";
el('paint-color').after(swatches);
for(const [id,hex,label] of [['red','#d12348','红色'],['blue','#2357cb','蓝色'],['purple','#7240cf','紫色'],['green','#138667','绿色']]){
 const b=button('',id+'-swatch',swatches,()=>{
  const c=el('paint-color');if(c.disabled)return;
  c.value=hex;c.dispatchEvent(new Event('input',{bubbles:true}));
 });
 b.setAttribute("aria-label",label);b.style.background=hex;
}
