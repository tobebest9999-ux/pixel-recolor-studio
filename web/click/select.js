"use strict";

const size = 64;
const $ = (id) => document.getElementById(id);
const source = $("source");
const context = source.getContext("2d", { willReadFrequently: true });
const download = $("download");
const downloadVariant = $("download-variant");
const emptySelection = () => ({ clicks: [], mask: "", png: "", pixels: 0, edits: new Uint8Array(size * size / 8) });

let file = null;
let sprite = null;
let original = null;
let selection = emptySelection();
let history = [];
let future = [];
let overlay = true;
let stroke = null;
const packBits = (bits) => btoa(String.fromCharCode(...bits));
const pixelIndex = (point) => point.y * size + point.x;
let positive = true;
let pixelEdit = false;
let busy = false;
let editVersion = 0;
let keyboardPixel = null;
let variant = "";

function message(text, error = false) {
  $("message").textContent = text;
  $("message").classList.toggle("error", error);
}

function sync() {
  window.studio?.sync();
  source.setAttribute("aria-busy", String(busy));
  $("undo").disabled = busy || history.length === 0;
  $("redo").disabled = busy || !future.length;
  $("scope").disabled = busy || pixelEdit;
  $("model").disabled = busy || !$("model").value;
  $("change").textContent = selection.delta || "";
  source.classList.toggle("brush", pixelEdit);
  $("overlay").textContent = overlay ? "隐藏标记" : "显示标记";
  $("overlay").setAttribute("aria-pressed", String(overlay));
  $("clear").disabled = busy || !selection.mask;
  $("region").setAttribute("aria-pressed", String(!pixelEdit));
  $("pixel").setAttribute("aria-pressed", String(pixelEdit));
  $("include").setAttribute("aria-pressed", String(positive));
  $("exclude").setAttribute("aria-pressed", String(!positive));
  $("color-assist").disabled = busy || pixelEdit;
  $("hint").textContent = pixelEdit
    ? "点一下修改单个像素，按住拖动连续涂抹。每笔可整笔撤销，透明背景自动跳过。"
    : ["v7", "v8", "v9"].includes($("model").value)
      ? "点选部件后，点遗漏处加选，右键点多选处减选。自动纠错会保护旧选点和手涂像素。"
    : $("color-assist").checked
      ? "先点部件，再加选或减选。增强版及各专项版从第 3 个点起自动精修，补大片时可切回「区域」。"
      : "先点选部件，再点漏选处加选或多选处减选。纠错只调整模型预测的连续区域。";
  $("count").textContent = selection.pixels + " 个像素";
  $("result").hidden = !selection.png;
  $("empty-result").hidden = Boolean(selection.png);
  download.setAttribute("aria-disabled", String(!selection.pixels || busy));
  if (selection.pixels && !busy) {
    download.href = selection.png;
    download.download = file.name.replace(/\.png$/i, "") + "-选区.png";
  } else {
    download.removeAttribute("href");
  }
  if (selection.png) $("result").src = variant || selection.png;
  $("result-heading").textContent = variant ? "当前选区换色预览" : "当前选区";
  $("result").alt = variant ? "完整角色换色预览" : "选区导出预览";
  $("recolor").textContent = variant ? "返回选区" : "预览换色";
  $("recolor").disabled = busy || selection.pixels === 0;
  downloadVariant.hidden = !variant || busy;
  if (variant && !busy) {
    downloadVariant.href = variant;
    downloadVariant.download = file.name.replace(/\.png$/i, "") + "-换色.png";
  } else {
    downloadVariant.removeAttribute("href");
  }
  renderChoices();
  layers.render();
  window.studio?.afterSync?.();
  paint();
}

function paint() {
  context.clearRect(0, 0, size, size);
  if (!sprite) return;
  if (!window.detailView?.active()) context.drawImage(sprite, 0, 0);
  if (overlay) layers.draw(context);
  if (overlay && selection.mask) {
    const bytes = Uint8Array.from(atob(selection.mask), (character) => character.charCodeAt(0));
    const hasPixel = (index) => Boolean(bytes[index >> 3] & (128 >> (index & 7)));
    for (let index = 0; index < size * size; index++) {
      if (!hasPixel(index)) continue;
      const x = index % size;
      const y = Math.floor(index / size);
      const edge = x === 0 || x === size - 1 || y === 0 || y === size - 1
        || !hasPixel(index - 1) || !hasPixel(index + 1) || !hasPixel(index - size) || !hasPixel(index + size);
      context.fillStyle = edge ? "#21b192" : "rgba(40, 224, 172, .30)";
      context.fillRect(x, y, 1, 1);
    }
  }
  const markers = window.studio?.simple ? selection.clicks.slice(-1) : selection.clicks;
  for (const click of pixelEdit || !overlay ? [] : markers) {
    context.fillStyle = "#fff";
    context.fillRect(click.x - 1, click.y - 1, 3, 3);
    context.fillStyle = click.positive ? "#006555" : "#b22e22";
    context.fillRect(click.x, click.y, 1, 1);
  }
  window.studio?.paint(context);
  if (stroke?.bulk && stroke.bounds) {
    const {left, top, width, height} = stroke.bounds;
    context.strokeStyle = stroke.add ? "#007862" : "#cb3528";
    context.lineWidth = .28;
    context.strokeRect(left, top, width, height);
  }
  if (stroke) {
    context.fillStyle = stroke.add ? "#00b884" : "#db5334";
    for (const index of stroke.points) context.fillRect(index % size, Math.floor(index / size), 1, 1);
  }
  if (keyboardPixel) {
    context.strokeStyle = "#182d60";
    context.lineWidth = .55;
    context.strokeRect(keyboardPixel.x - 1, keyboardPixel.y - 1, 3, 3);
  }
}

async function loadImage(nextFile, doc = null) {
  if (!doc && /\.zip$/i.test(nextFile.name)) {
    if (window.studio?.simple) return message("请上传 64×64 透明 PNG 图片。", true);
    return layers.openProject(nextFile);
  }
  if (nextFile.size > 2 * 1024 * 1024) return message("请选择 2 MB 以内的 PNG 图片。", true);
  const version = ++editVersion;
  stroke = null;
  busy = true;
  sync();
  let loaded;
  try {
    const bytes = new Uint8Array(await nextFile.arrayBuffer());
    const signature = bytes.slice(0, 8);
    if (signature.join(",") !== "137,80,78,71,13,10,26,10") throw new Error("请选择 PNG 文件。");
    if (bytes.length < 33) throw new Error("PNG 文件不完整。");
    const chunks = new DataView(bytes.buffer);
    const width = chunks.getUint32(16), height = chunks.getUint32(20);
    if (!window.detailView && (width !== size || height !== size)) throw new Error(`图片是 ${width}×${height}，请选择 64×64 透明 PNG。`);
    for (let at = 8; at + 12 <= bytes.length; at += chunks.getUint32(at) + 12) {
      if (chunks.getUint32(at + 4) === 0x6163544c) throw new Error("请上传单帧 PNG。");
    }
    const detail = await window.detailView?.prepare(nextFile, width, height);
    if (version !== editVersion) return;
    if (detail) nextFile = detail.proxy;
    loaded = await createImageBitmap(nextFile);
    if (loaded.width !== size || loaded.height !== size) {
      throw new Error(`图片是 ${loaded.width}×${loaded.height}，请选择 64×64 透明 PNG。`);
    }
    if (version !== editVersion) {
      loaded.close();
      return;
    }
    context.clearRect(0, 0, size, size);
    context.drawImage(loaded, 0, 0);
    const pixels = context.getImageData(0, 0, size, size).data;
    const opaque = pixels.reduce((count, alpha, offset) => count + (offset % 4 === 3 && alpha > 0), 0);
    if (opaque < 16 || opaque > size * size - 64) throw new Error("请选择有透明背景的完整角色图。");
    if (sprite) sprite.close();
    window.detailView?.attach(detail);
    sprite = loaded;
    original = pixels;
    file = nextFile;
    layers.load(doc);
    if (window.studio && $("search-state")) $("search-state").textContent = "";
    history = [];
    future = [];
    overlay = true;
    $("zoom").value = "1";
    resizeCanvas();
    positive = true;
    pixelEdit = false;
    keyboardPixel = null;
    $("filename").textContent = file.name;
    $("empty-source").hidden = true;
    const uploadNote = detail ? (detail.white ? "已去除与边缘连通的纯白背景。" : "") +
      "在 64×64 网格上选取，按原图 " + width + "×" + height + " 导出。" : "";
    message(doc ? "已打开项目，图层、颜色和选区均已恢复。" : uploadNote);
  } catch (error) {
    if (loaded) loaded.close();
    if (version !== editVersion) return;
    message(error.message || "无法读取该图片。", true);
  }
  busy = false;
  sync();
}

async function loadSample(kind = "character") {
  $("sample").disabled = true;
  $("sample-wings").disabled = true;
  const version = editVersion;
  try {
    const response = await fetch("/api/sample?kind=" + kind);
    if (!response.ok) throw new Error("示例暂时无法加载。");
    const blob = await response.blob();
    const name = kind === "wings" ? "示例角色_2.png" : "示例角色_1.png";
    if (version === editVersion) await loadImage(new File([blob], name, { type: "image/png" }));
  } catch (error) {
    if (version === editVersion) {
      $("empty-source").textContent = "上传 64×64 透明 PNG";
      message(error.message, true);
    }
  } finally {
    $("sample").disabled = false;
    $("sample-wings").disabled = false;
  }
}

async function mark(x, y, brush = null, add = positive, probe = null) {
  if (probe && (!selection.pixels || pixelEdit || layers.full() || selection.clicks.length >= 32)) return;
  if (busy || !original) return;
  if (layers.full()) return message("图层已满，请先编辑或移除一个图层。", true);
  if (layers.locked(y * size + x)) return message("该像素已存入图层，请在下方选择编辑。", true);
  if (original[(y * size + x) * 4 + 3] === 0) {
    message("请点在角色的可见像素上。", true);
    return;
  }
  const manual = Boolean(brush) || pixelEdit;
  const point = { x, y, positive: brush ? brush.add : add };
  const touched = brush ? brush.points : new Set([pixelIndex(point)]);
  const prior = selection.clicks.filter((old) => !touched.has(pixelIndex(old)));
  const clicks = manual ? [point] : [...prior, point];
  const edits = selection.edits.slice();
  const pixels = new Uint8Array(edits.length);
  for (const index of touched) {
    const bit = 128 >> (index & 7);
    if (manual) {
      // A box is a rough selection. Later AI clicks may refine its boundary.
      if (brush?.bulk) edits[index >> 3] &= ~bit;
      else edits[index >> 3] |= bit;
      pixels[index >> 3] |= bit;
    } else edits[index >> 3] &= ~bit;
  }
  if (!manual && !selection.pixels && !clicks.some((click) => click.positive)) {
    message("请先用加选点标记要保留的部件。", true);
    return;
  }
  if (clicks.length > 32) {
    message(window.studio?.simple ? "选点已达上限，请撤销或点「重选」后继续。" : "已达到 32 个选点，请撤销或清空后继续。", true);
    return;
  }
  const version = editVersion;
  if (!probe) {
    busy = true;
    sync();
    message("正在更新选区…");
  }
  const form = new FormData();
  form.set("image", file);
  form.set("clicks", JSON.stringify(clicks));
  form.set("mode", manual ? "pixel" : "region");
  form.set("previous", selection.mask);
  if (!manual && !selection.pixels && clicks.length === 1) form.set("choices", "1");
  layers.exclude(form);
  if (manual) form.set("stroke", packBits(pixels));
  if ($("model").value) form.set("model", $("model").value);
  form.set("scope", $("scope").value);
  window.studio?.options(form);
  form.set("color_assist", $("color-assist").checked ? "1" : "0");
  if (!manual && edits.some(Boolean)) form.set("protected", packBits(edits));
  try {
    const response = await fetch("/api/select", { method: "POST", body: form, signal: probe?.signal });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "无法更新选区。");
    if (version !== editVersion) return;
    if (probe) { probe.show(result); return; }
    const diff = result.pixels - selection.pixels;
    if (result.levels) { result.candidates = result.levels; delete result.levels; }
    if (result.choices && result.choices.length) {
      const { choices, ...main } = result;
      result.candidates = [main, ...choices];
      delete result.choices;
    }
    result.delta = diff === 0 ? "选区未变" : (diff > 0 ? "+" : "−") + Math.abs(diff) + " 像素";
    layers.checkpoint();
    overlay = true;
    selection = { ...result, fine: result.pixels ? selection.fine : null, edits, clicks: result.pixels ? (manual ? prior : clicks) : [] };
    if (!result.pixels) { layers.reset(); selection.png = ""; }
    variant = "";
    message(window.studio?.simple
      ? (brush?.bulk ? "已更新框选范围，可撤销。" : manual ? "已完成画笔补擦" : "已更新选区")
      : (manual ? `本笔经过 ${touched.size} 个可见像素` : `智能选区 · ${clicks.length} / 32 个选点`));
  } catch (error) {
    if (!probe && version === editVersion) message(error.message, true);
  } finally {
    if (!probe && version === editVersion) {
      busy = false;
      sync();
    }
  }
}

function renderChoices() {
  if (window.studio?.renderChoices?.()) return;
  const box = $("candidates");
  box.hidden = !selection.candidates;
  if (!selection.candidates) {
    box.replaceChildren();
    return;
  }
  const title = document.createElement("span");
  title.textContent = window.studio ? (selection.ranked ? "按推荐顺序 · 滚轮向下看下一项" : "滚轮切换 · 从小到大") : "首点候选";
  const buttons = selection.candidates.map((option, index) => {
    const button = document.createElement("button");
    button.type = "button";
    const chosen = option.mask === selection.mask;
    button.setAttribute("aria-pressed", String(chosen));
    button.disabled = busy;
    const thumb = new Image(40, 40);
    thumb.src = option.png;
    thumb.alt = "";
    const label = option.name || (index === 0 ? "推荐" : "备选 " + index);
    button.title = label + " · " + option.pixels + " 像素";
    button.append(thumb, label);
    if (window.studio) {
      const peek=()=>{
        if (busy||stroke||chosen||variant) return;
        $("result").src=option.png;
        $("result-heading").textContent="候选预览 · "+label;
        $("count").textContent=option.pixels+" 个像素 · 点击采用";
        download.setAttribute("aria-disabled","true");
        download.removeAttribute("href");
      };
      const reset=()=>{
        if (!button.isConnected||busy||variant) return;
        $("result").src=selection.png;
        $("result-heading").textContent="当前选区";
        $("count").textContent=selection.pixels+" 个像素";
        download.setAttribute("aria-disabled","false");
        download.href=selection.png;
      };
      button.onpointerenter=peek;button.onpointerleave=reset;
    }
    button.onclick = () => {
      if (busy || stroke || chosen) return;
      layers.checkpoint();
      const delta = option.pixels - selection.pixels;
      selection = { ...selection, png: option.png, mask: option.mask, pixels: option.pixels, delta: (delta > 0 ? "+" : "") + delta + " 像素" };
      variant = "";
      overlay = true;
      message("已采用" + label + "，可继续加选或减选。");
      sync();
    };
    return button;
  });
  box.replaceChildren(title, ...buttons);
}

async function previewRecolor() {
  if (busy || !selection.pixels) return;
  if (variant) {
    variant = "";
    if (window.studio?.simple) message("");
    sync();
    return;
  }
  busy = true;
  sync();
  const version = editVersion;
  const color = $("paint-color").value;
  const form = new FormData();
  form.set("image", file);
  form.set("mask", selection.mask);
  form.set("color", color);
  const style = window.studio?.style() || null;
  if (style) form.set("style", JSON.stringify(style));
  try {
    const native = window.detailView?.active();
    if (native) window.detailView.formFields(form);
    const response = await fetch(native ? "/api/detail" : "/api/recolor", { method: "POST", body: form });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || "无法预览换色。");
    if (version === editVersion && color === $("paint-color").value) {
      layers.checkpoint();
      layers.setTint(color, style);
      variant = result.png;
      message(window.studio?.simple ? "已生成换色预览，可下载换色整图。" : "当前选区已换色，存为图层时会保留该颜色。");
    }
  } catch (error) {
    if (version === editVersion) message(error.message, true);
  } finally {
    if (version === editVersion) {
      busy = false;
      sync();
    }
  }
}

$("file").addEventListener("change", (event) => {
  if (event.target.files[0]) loadImage(event.target.files[0]);
  event.target.value = "";
});
$("sample").addEventListener("click", () => loadSample());
$("sample-wings").addEventListener("click", () => loadSample("wings"));
$("recolor").addEventListener("click", previewRecolor);
$("paint-color").addEventListener("input", () => { variant = ""; layers.setTint(null); if (window.studio?.simple) message(""); sync(); });
$("color-assist").addEventListener("change", sync);
$("region").addEventListener("click", () => { pixelEdit = false; sync(); });
$("pixel").addEventListener("click", () => { pixelEdit = true; sync(); });
$("include").addEventListener("click", () => { positive = true; sync(); });
$("exclude").addEventListener("click", () => { positive = false; sync(); });
function restore(from, to, text) {
  if (busy || stroke || !from.length) return;
  to.push(layers.snapshot());
  layers.restore(from.pop());
  overlay = true;
  message(text);
  sync();
}

$("undo").addEventListener("click", () => restore(history, future, "已撤销。"));
$("redo").addEventListener("click", () => restore(future, history, "已重做。"));
$("clear").addEventListener("click", () => {
  if (busy || stroke) return;
  layers.checkpoint();
  layers.reset();
  selection = emptySelection();
  variant = "";
  positive = true;
  message(window.studio?.simple ? "已清空当前选区，可撤销。" : "已清空，仍可撤销。");
  sync();
});
$("overlay").addEventListener("click", () => { overlay = !overlay; sync(); });
$("grid").addEventListener("change", () => $("drawing").classList.toggle("grid", $("grid").checked));
$("model").addEventListener("change", () => {
  sync();
  message(["long", "v10"].includes($("model").value) ? "双塔融合 · Qwen 与 DINOv2 共同预测。首次加载可能需要数十秒。" :
    $("model").value === "v9" ? "首点与纹理融合一致。自动纠错扩展更广，可能多选，可撤销后换回纹理融合。" :
    ["v7", "v8"].includes($("model").value) ? "智能融合自动综合多个模型。清空后可重新点选。" :
    $("model").value === "v6" ? "适合上衣和行走姿势。鞋靴建议用日式像素版。重新选取前请清空。" :
    "下次选点将使用新模型。要重新选取，请先清空。");
});
function resizeCanvas() {
  const viewport = $("viewport");
  const cx = (viewport.scrollLeft + viewport.clientWidth / 2) / viewport.scrollWidth;
  const cy = (viewport.scrollTop + viewport.clientHeight / 2) / viewport.scrollHeight;
  $("drawing").style.width = (100 * Number($("zoom").value)) + "%";
  viewport.scrollLeft = viewport.scrollWidth * cx - viewport.clientWidth / 2;
  viewport.scrollTop = viewport.scrollHeight * cy - viewport.clientHeight / 2;
}
$("zoom").addEventListener("change", resizeCanvas);

function locate(event, clamp = false) {
  const rect = source.getBoundingClientRect();
  const x = Math.floor((event.clientX - rect.left) * size / rect.width);
  const y = Math.floor((event.clientY - rect.top) * size / rect.height);
  if (clamp) return { x: Math.max(0, Math.min(size - 1, x)), y: Math.max(0, Math.min(size - 1, y)) };
  return x >= 0 && x < size && y >= 0 && y < size ? { x, y } : null;
}
function extendRectangle(point) {
  const start = stroke.start;
  stroke.points.clear();
  stroke.bounds = null;
  if (Math.max(Math.abs(point.x - start.x), Math.abs(point.y - start.y)) >= 2) {
    const left = Math.min(start.x, point.x), top = Math.min(start.y, point.y);
    const width = Math.abs(point.x - start.x) + 1, height = Math.abs(point.y - start.y) + 1;
    stroke.bounds = {left, top, width, height};
    for (let y = top; y < top + height; y++) {
      for (let x = left; x < left + width; x++) {
        const i = y * size + x;
        if (original[i * 4 + 3] && !layers.locked(i)) stroke.points.add(i);
      }
    }
  }
  paint();
}

function extendStroke(point) {
  if (stroke.bulk) {
    if (point) extendRectangle(point);
    return;
  }
  if (!point) { stroke.last = null; return; }
  const last = stroke.last || point;
  const dx = point.x - last.x;
  const dy = point.y - last.y;
  const steps = Math.max(1, Math.abs(dx), Math.abs(dy));
  for (let i = 1; i <= steps; i++) {
    const cx = Math.round(last.x + dx * i / steps);
    const cy = Math.round(last.y + dy * i / steps);
    const radius = (Number($("brush-size")?.value || 1) - 1) / 2;
    for (let y = Math.max(0, cy-radius); y <= Math.min(size-1, cy+radius); y++) {
      for (let x = Math.max(0, cx-radius); x <= Math.min(size-1, cx+radius); x++) {
        if (Math.hypot(x-cx, y-cy) > radius + .4) continue;
        const index = y * size + x;
        if (original[index * 4 + 3] && !layers.locked(index)) stroke.points.add(index);
      }
    }
  }
  stroke.last = point;
  paint();
}
source.addEventListener("pointerdown", (event) => {
  if (busy || stroke || !original || ![0, 2].includes(event.button)) return;
  if (!pixelEdit && !window.studio?.simple) return;
  const start = locate(event);
  if (!start) return;
  keyboardPixel = null;
  source.setPointerCapture(event.pointerId);
  stroke = { id: event.pointerId, start, bulk: !pixelEdit, points: new Set(), add: event.button === 2 ? false : positive };
  extendStroke(locate(event));
});
source.addEventListener("pointermove", (event) => {
  const point = locate(event);
  $("position").textContent = point ? "X " + point.x + "　Y " + point.y : "X –　Y –";
  if (stroke && stroke.id === event.pointerId) extendStroke(stroke.bulk ? locate(event, true) : point);
});
source.addEventListener("pointerup", (event) => {
  if (!stroke || stroke.id !== event.pointerId) return;
  extendStroke(locate(event, stroke.bulk));
  const brush = stroke;
  stroke = null;
  paint();
  if (brush.bulk && !brush.bounds) {
    if (locate(event)) mark(brush.start.x, brush.start.y, null, brush.add);
    return;
  }
  if (brush.bulk && !brush.add && !selection.pixels) return message("请先选中要修改的部件。");
  if (!brush.points.size) return message(window.studio?.simple ? "请在角色的可见像素上涂抹。" : "请点在尚未存入图层的可见像素上。", true);
  const first = brush.points.values().next().value;
  mark(first % size, Math.floor(first / size), brush);
});
source.addEventListener("lostpointercapture", (event) => {
  if (stroke && stroke.id === event.pointerId) { stroke = null; paint(); }
});
source.addEventListener("contextmenu", event => {
  event.preventDefault();
  if (window.studio?.simple || pixelEdit || busy || !original || stroke) return;
  const point = locate(event);
  if (point) mark(point.x, point.y, null, false);
});
source.addEventListener("click", (event) => {
  if (pixelEdit || window.studio?.simple) return;
  const point = locate(event);
  keyboardPixel = null;
  if (event.shiftKey && window.studio && !window.studio.simple) return window.studio.colorPick(point);
  if (point) mark(point.x, point.y);
});
document.addEventListener("keydown", (event) => {
  if (document.querySelector("#fine-editor[open]")) return;
  if (event.target.matches("input, select, textarea") || stroke || event.altKey) return;
  const key = event.key.toLowerCase();
  if ((event.ctrlKey || event.metaKey) && (key === "z" || key === "y")) {
    if (window.studio?.simple && (key === "y" || event.shiftKey)) return;
    event.preventDefault();
    $(key === "y" || event.shiftKey ? "redo" : "undo").click();
  } else if (window.studio?.simple) return;
  else if (key === "b" && !event.ctrlKey && !event.metaKey && !event.repeat && !busy) $(pixelEdit ? "region" : "pixel").click();
  else if (key === "h" && !event.ctrlKey && !event.metaKey) $("overlay").click();
});
document.addEventListener("dragover", (event) => {
  event.preventDefault();
  document.body.classList.add("dragging");
});
document.addEventListener("dragleave", (event) => {
  if (!event.relatedTarget) document.body.classList.remove("dragging");
});
document.addEventListener("drop", (event) => {
  event.preventDefault();
  document.body.classList.remove("dragging");
  if (event.dataTransfer.files[0]) loadImage(event.dataTransfer.files[0]);
});
document.addEventListener("paste", (event) => {
  const png = Array.from(event.clipboardData.files).find(f => f.type === "image/png");
  if (png) loadImage(png);
});
async function loadModels() {
  try {
    const response = await fetch("/api/status");
    const status = await response.json();
    const labels = { long: "双塔 · 2400 步", v10: "双塔融合", v9: "扩展纠错", v8: "纹理融合", v7: "智能融合", v6: "上衣版", v5: "日式像素版", v4: "服饰版", v3: "增强版", v2: "经典版" };
    $("model").replaceChildren(...status.models.slice().reverse().map(key => new Option(labels[key] || key, key)));
    $("model").value = status.default;
    window.studio?.onModelsLoaded?.(status);
    $("engine").textContent = window.studio && status.models.includes("v10") ? "本机推理 · 双塔模型可用" : status.ready ? "本机推理 · DINOv2 + U-Net" : "模型文件缺失，可使用逐像素编辑";
    sync();
  } catch {
    $("engine").textContent = "未能读取模型状态，请检查本地服务";
  }
}
source.addEventListener("keydown", (event) => {
  if (window.studio?.simple) return;
  const direction = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
  if (stroke) return;
  if (!direction && event.key !== "Enter" && event.key !== " ") return;
  event.preventDefault();
  if (!keyboardPixel) keyboardPixel = { x: 32, y: 32 };
  if (direction) {
    keyboardPixel.x = Math.max(0, Math.min(size - 1, keyboardPixel.x + direction[0]));
    keyboardPixel.y = Math.max(0, Math.min(size - 1, keyboardPixel.y + direction[1]));
    paint();
  } else {
    mark(keyboardPixel.x, keyboardPixel.y);
  }
});
source.addEventListener("blur", () => { keyboardPixel = null; paint(); });
window.studio?.init();
layers.init();
loadModels();
loadSample();
