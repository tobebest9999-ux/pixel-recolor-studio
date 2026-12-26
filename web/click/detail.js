"use strict";

window.detailView = (() => {
  let current = null;
  let pending = null;
  let cached = null;
  let flagged = [];
  let lastReview = "";
  const lens = document.createElement("canvas");
  lens.width = lens.height = 216;
  lens.id = "detail-lens";
  lens.hidden = true;
  lens.setAttribute("aria-hidden", "true");

  async function prepare(input, width, height) {
    if (width !== height || width < 64 || width > 1280) {
      throw Error("请上传边长 64 至 1280 像素的正方形 PNG。");
    }
    if (width === 64) {
      const bitmap = await createImageBitmap(input);
      const test = document.createElement("canvas").getContext("2d");
      test.drawImage(bitmap, 0, 0);
      bitmap.close();
      const rgba = test.getImageData(0, 0, 64, 64).data;
      if (rgba.some((v, i) => i % 4 === 3 && !v)) return null;
    }
    const form = new FormData();
    form.set("image", input);
    const response = await fetch("/api/source", {method: "POST", body: form});
    const info = await response.json();
    if (!response.ok) throw Error(info.error);
    const image = new Image();
    image.src = info.original;
    await image.decode();
    const blob = await (await fetch(info.proxy)).blob();
    const proxy = new File([blob], input.name, {type: "image/png"});
    return {input, proxy, image, width, white: info.white};
  }

  function attach(next) {
    pending?.abort();
    pending = cached = null;
    current = next;
    lens.hidden = true;
    source.style.backgroundImage = current ? 'url("' + current.image.src + '")' : "";
    source.style.backgroundSize = "100% 100%";
  }

  function formFields(form) {
    form.set("image", current.input);
    form.set("mask", selection.mask);
    if(selection.fine) form.set("fine",JSON.stringify(selection.fine));
    form.set("edited", packBits(selection.edits));
  }

  function showCutout(info) {
    $("fine-open").hidden = false;
    if (!variant) $("result").src = info.png;
    download.href = info.png;
    download.setAttribute("aria-disabled", "false");
    $("count").textContent = info.pixels.toLocaleString() + " 像素";
  }

  async function exportSelection(key) {
    const controller = new AbortController();
    pending = controller;
    const form = new FormData();
    formFields(form);
    try {
      const response = await fetch("/api/detail", {method:"POST", body:form, signal:controller.signal});
      const info = await response.json();
      if (!response.ok) throw Error(info.error);
      if (pending !== controller) return;
      cached = {key, info};
      if (!busy) showCutout(info);
    } catch (error) {
      if (!controller.signal.aborted) message("原尺寸导出失败，请重试。" + error.message, true);
    } finally {
      if (pending === controller) pending = null;
    }
  }

  let pendingKey = "";
  function update() {
    $("fine-open").hidden = true;
    const review = selection.review || "";
    if (lastReview !== review) {
      lastReview = review;
      flagged = [];
      const packed = atob(review);
      for (let i = 0; i < packed.length * 8; i++) {
        if (packed.charCodeAt(i >> 3) & (128 >> (i & 7))) flagged.push(i);
      }
    }
    $("review-wrap").hidden = !flagged.length;
    $("review-count").textContent = "橙色提示 " + flagged.length + " 个待核对点";
    if (!current) return;
    $("filename").textContent = file.name + " · " + current.width + "×" + current.width;
    if (!selection.pixels) {
      pending?.abort();
      pending = null;
      return;
    }
    const key = selection.mask + packBits(selection.edits) + JSON.stringify(selection.fine);
    if (pending && key !== pendingKey) {
      pending.abort();
      pending = null;
    }
    if (busy) return;
    if (cached?.key === key) {
      showCutout(cached.info);
      return;
    }
    download.removeAttribute("href");
    download.setAttribute("aria-disabled", "true");
    $("count").textContent = "正在细化原图边缘…";
    if (!pending) {
      pendingKey = key;
      exportSelection(key);
    }
  }

  function paintReview(ctx) {
    if (!overlay || !$("review-toggle")?.checked) return;
    ctx.fillStyle = "#ff9725";
    for (const i of flagged) ctx.fillRect(i % 64, i >> 6, 1, 1);
  }

  function magnify(event) {
    if (!sprite || event.pointerType === "touch" || !$("lens-toggle").checked) return;
    const rect = source.getBoundingClientRect();
    const x = (event.clientX - rect.left) / rect.width;
    const y = (event.clientY - rect.top) / rect.height;
    const view = $("viewport").getBoundingClientRect();
    if (event.clientX < view.left || event.clientX > view.right ||
        event.clientY < view.top || event.clientY > view.bottom) {
      lens.hidden = true;
      return;
    }
    const image = current?.image || sprite;
    const ctx = lens.getContext("2d");
    const span = image.width * 9 / 64;
    ctx.imageSmoothingEnabled = false;
    ctx.clearRect(0, 0, 216, 216);
    ctx.drawImage(image, x * image.width - span / 2, y * image.height - span / 2, span, span, 0, 0, 216, 216);
    const left = 108 - (x * 64 % 1) * 24;
    const top = 108 - (y * 64 % 1) * 24;
    ctx.strokeStyle = "#fff";
    ctx.lineWidth = 3;
    ctx.strokeRect(left, top, 24, 24);
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = "#006955";
    ctx.strokeRect(left, top, 24, 24);
    lens.hidden = false;
    const roomOnLeft = view.left > lens.offsetWidth + 12;
    const offset = event.clientX + lens.offsetWidth + 28 < innerWidth ? 22 : -lens.offsetWidth - 22;
    lens.style.left = (roomOnLeft ? view.left - lens.offsetWidth - 10 : Math.max(0, event.clientX + offset)) + "px";
    lens.style.top = Math.max(0, Math.min(innerHeight - lens.offsetHeight, event.clientY - lens.offsetHeight / 2)) + "px";
  }

  async function editFine() {
    if (!cached || busy || !current) return;
    const n = current.width, before = selection, cut = new Image();
    cut.src = cached.info.png;
    await cut.decode();
    if (selection !== before || busy) return;
    const panel = document.createElement("dialog");
    panel.id = "fine-editor";
    panel.style.cssText = "border:1px solid #acc9c1;border-radius:12px;max-width:92vw;color:#153c34";
    panel.innerHTML = '<strong>原图修边</strong>　绿色为选区，左键补选，右键擦除。<p><button id="fine-add">补选</button> <button id="fine-sub">擦除</button> <button id="fine-undo">撤销一笔</button> <select id="fine-zoom" aria-label="放大倍数"></select> <button id="fine-close">取消</button> <button id="fine-save">应用</button></p><div style="overflow:auto;max-height:64vh;max-width:86vw;background:#dedede"><canvas style="display:block;image-rendering:pixelated;touch-action:none;cursor:crosshair"></canvas></div><output></output>';
    document.body.append(panel);
    panel.onclose = () => panel.remove();
    const c = panel.querySelector("canvas"), ctx = c.getContext("2d");
    c.width = c.height = n;
    ctx.drawImage(cut,0,0);
    const mask = ctx.getImageData(0,0,n,n).data;
    ctx.clearRect(0,0,n,n);
    ctx.drawImage(current.image,0,0);
    const pixels = ctx.getImageData(0,0,n,n);
    const marks = new Map((selection.fine || []).map(i=>[Math.abs(i)-1,i>0]));
    let count = cached.info.pixels, add = true, last = null;
    const stack = [];
    function draw(i,on) {
      const j = 4*i, a = pixels.data;
      ctx.fillStyle = on ? "rgb("+[a[j]*.4,a[j+1]*.4+140,a[j+2]*.4+103]+")" : "rgb("+[a[j],a[j+1],a[j+2]]+")";
      ctx.fillRect(i%n,Math.floor(i/n),1,1);
    }
    ctx.putImageData(pixels,0,0);
    for(let i=0;i<n*n;i++) if(mask[4*i+3]) draw(i,true);
    const zoom = $("fine-zoom");
    for(const z of [1,2,4,8,12]) zoom.add(new Option(z+"×",z));
    zoom.value = n<=128 ? 4 : n<=256 ? 2 : 1;
    zoom.onchange = () => c.style.width = n*zoom.value+"px";
    zoom.onchange();
    function status() {
      panel.querySelector("output").textContent = count+" 像素 · "+(add?"补选":"擦除")+(marks.size>25000?" · 修改过多，请撤销":"");
      $("fine-save").disabled = !count || marks.size>25000;
      $("fine-undo").disabled = !stack.length;
    }
    function line(e) {
      if (!last) return;
      const r=c.getBoundingClientRect(), x=Math.floor((e.clientX-r.left)*n/r.width), y=Math.floor((e.clientY-r.top)*n/r.height);
      const steps=Math.max(1,Math.abs(x-last.x),Math.abs(y-last.y));
      for(let t=1;t<=steps;t++) {
        const u=Math.round(last.x+(x-last.x)*t/steps), v=Math.round(last.y+(y-last.y)*t/steps);
        if(u<0||v<0||u>=n||v>=n) continue;
        const i=v*n+u;
        if(!pixels.data[4*i+3] || (marks.get(i) ?? Boolean(mask[4*i+3]))===last.on) continue;
        stack.at(-1).push([i,marks.get(i),!last.on]);
        marks.set(i,last.on);
        count+=last.on?1:-1;
        draw(i,last.on);
      }
      Object.assign(last,{x,y});
      status();
    }
    c.onpointerdown=e=>{
      if(last || e.button===1)return;
      c.setPointerCapture(e.pointerId);
      stack.push([]);
      last={x:Math.floor(e.offsetX*n/c.clientWidth),y:Math.floor(e.offsetY*n/c.clientHeight),on:e.button===2?false:add};
      line(e);
    };
    c.onpointermove=line;
    c.onlostpointercapture=()=>{last=null;if(!stack.at(-1)?.length)stack.pop();status()};
    c.oncontextmenu=e=>e.preventDefault();
    $("fine-add").onclick=()=>{add=true;status()};
    $("fine-sub").onclick=()=>{add=false;status()};
    $("fine-undo").onclick=()=>{
      for(const [i,prev,on] of stack.pop().reverse()){
        if(prev===undefined)marks.delete(i);else marks.set(i,prev);
        count+=on?1:-1;
        draw(i,on);
      }
      status();
    };
    $("fine-close").onclick=()=>panel.close();
    $("fine-save").onclick=()=>{
      layers.checkpoint();
      selection={...selection,fine:Array.from(marks,([i,on])=>on?i+1:-i-1)};
      variant="";
      layers.setTint(null);
      panel.close();
      sync();
      message("修边已应用到右侧预览和导出，左侧仍显示粗选区。");
    };
    status();
    panel.showModal();
  }

  function init() {
    download.insertAdjacentHTML("beforebegin",'<button id="fine-open" hidden>原图修边</button>');
    $("fine-open").onclick=editFine;
    document.body.append(lens);
    $("grid").closest("label").insertAdjacentHTML("beforebegin",
      '<label><input id="lens-toggle" type="checkbox" checked> 放大镜</label>');
    $("hint").insertAdjacentHTML("beforebegin",
      '<label id="review-wrap" hidden title="模型对这些边缘像素的判断接近分界值，可用画笔修正"><input id="review-toggle" type="checkbox"> <span id="review-count"></span></label>');
    $("review-toggle").onchange = paint;
    source.addEventListener("pointermove", magnify);
    const hide = () => { lens.hidden = true; };
    source.addEventListener("pointerleave", hide);
    window.addEventListener("scroll", hide, true);
    window.addEventListener("blur", hide);
    $("lens-toggle").onchange = hide;
  }

  return {init, prepare, attach, update, formFields, paintReview, active: () => Boolean(current)};
})();
