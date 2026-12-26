"use strict";

// Layers are immutable snapshots. Undo stores references, never a second copy of the image.
const layers = (() => {
  let saved = [];
  let reserved = new Uint8Array(512);
  let tint = null;
  let paintStyle = null;
  let combined = "";
  let rendered = null;
  let lastBusy = null;
  let active = false;
  let revision = 0;
  const limit = 32;

  function snapshot() {
    return { selection, saved, tint, paintStyle, controls: window.studio?.style(), variant, name: $("layer-name").value, color: $("paint-color").value };
  }

  function checkpoint() {
    history.push(snapshot());
    if (history.length > 100) history.shift();
    future = [];
  }

  function setSaved(items) {
    saved = items;
    reserved = new Uint8Array(512);
    for (const item of saved) {
      const mask = atob(item.mask);
      for (let i = 0; i < mask.length; i++) reserved[i] |= mask.charCodeAt(i);
    }
    combined = "";
    const token = ++revision;
    if (!saved.length) return;
    const data = new FormData();
    data.set("image", file);
    data.set("project", JSON.stringify(documentData(false)));
    fetch("/api/project/preview", { method: "POST", body: data })
      .then(resultJSON)
      .then(result => {
        if (token !== revision) return;
        combined = result.png;
        sync();
      }).catch(error => { if (token === revision) message(error.message, true); });
  }

  function restore(state) {
    selection = state.selection;
    variant = state.variant;
    tint = state.tint;
    paintStyle = state.paintStyle;
    window.studio?.restore(state.controls);
    $("layer-name").value = state.name;
    $("paint-color").value = state.color;
    if (saved !== state.saved) setSaved(state.saved);
  }

  function reset() {
    tint = null;
    paintStyle = null;
    $("layer-name").value = "";
  }

  function clear() {
    selection = emptySelection();
    variant = "";
    positive = true;
    reset();
  }

  function load(doc) {
    clear();
    const revive = row => ({
      ...row, edits: Uint8Array.from(atob(row.protected), c => c.charCodeAt(0))
    });
    setSaved(doc ? doc.layers.map(revive) : []);
    if (doc && doc.active) {
      selection = revive(doc.active);
      tint = selection.color;
      paintStyle = selection.style || null;
      if (tint) window.studio?.restore(paintStyle);
      if (tint) $("paint-color").value = tint;
      $("layer-name").value = selection.name;
    }
  }

  function activeName() {
    return $("layer-name").value.trim() || "部件 " + (saved.length + 1);
  }

  function record(row) {
    return { name: row.name, mask: row.mask, color: row.color, style: row.style || null, clicks: row.clicks, protected: packBits(row.edits) };
  }

  function current() {
    // Alternatives are only valid against the particular reserved mask at first click.
    const { candidates, ...fixed } = selection;
    return { ...fixed, name: activeName(), color: tint, style: tint ? paintStyle : null };
  }

  function documentData(includeActive) {
    return { format: "pixel-layers/1", layers: saved.map(record),
      active: includeActive && selection.pixels ? record(current()) : null };
  }

  function locked(index) {
    return Boolean(reserved[index >> 3] & (128 >> (index & 7)));
  }

  function exclude(form) {
    if (saved.length) form.set("reserved", packBits(reserved));
  }

  function draw(ctx) {
    if (!saved.length) return;
    ctx.fillStyle = "rgba(242,246,244,.60)";
    for (let i = 0; i < 4096; i++) if (locked(i)) ctx.fillRect(i % 64, Math.floor(i / 64), 1, 1);
  }

  function save() {
    if (!selection.pixels || busy || stroke || saved.length >= limit) return;
    checkpoint();
    const entry = current();
    setSaved([...saved, entry]);
    clear();
    pixelEdit = false;
    overlay = true;
    message("已保存「" + entry.name + "」，继续选择下一个部件。下载项目 ZIP 可保留全部图层。");
    sync();
  }

  function change(index, edit) {
    if (busy || stroke || (edit && selection.pixels)) return;
    checkpoint();
    const row = saved[index];
    setSaved(saved.filter((_, i) => i !== index));
    if (edit) {
      selection = { ...row, clicks: row.clicks.filter(c => !locked(pixelIndex(c))), delta: "" };
      variant = "";
      tint = row.color;
      paintStyle = row.style || null;
      if (tint) window.studio?.restore(paintStyle);
      $("layer-name").value = row.name;
      if (tint) $("paint-color").value = tint;
      positive = true;
      overlay = true;
      message("正在编辑「" + row.name + "」。完成后再存为图层。");
    } else message("已移除「" + row.name + "」，可撤销。");
    sync();
  }

  async function resultJSON(response) {
    if (!(response.headers.get("content-type") || "").includes("application/json")) {
      throw new Error("服务无法读取项目，请检查启动窗口。");
    }
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "项目操作失败。");
    return data;
  }

  async function downloadProject() {
    if (busy || !file || (!saved.length && !selection.pixels) || stroke) return;
    const version = editVersion;
    busy = true;
    sync();
    const form = new FormData();
    form.set("image", file);
    form.set("project", JSON.stringify(documentData(true)));
    try {
      const response = await fetch("/api/project/export", { method: "POST", body: form });
      if (!response.ok) await resultJSON(response);
      const blob = await response.blob();
      if (version !== editVersion) return;
      const a = document.createElement("a");
      a.download = file.name.replace(/\.png$/i, "") + "-图层.zip";
      a.href = URL.createObjectURL(blob);
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 30000);
      message("项目已打包，含原图、透明图层、余下像素、合成预览和可编辑选区。");
    } catch (error) {
      if (version === editVersion) message(error.message, true);
    } finally {
      if (version === editVersion) { busy = false; sync(); }
    }
  }

  async function openProject(input) {
    if (input.size > 2 * 1024 * 1024) return message("请选择本应用导出的 2 MB 以内项目 ZIP。", true);
    const version = ++editVersion;
    stroke = null;
    busy = true;
    sync();
    const form = new FormData();
    form.set("project", input);
    try {
      const result = await resultJSON(await fetch("/api/project/open", { method: "POST", body: form }));
      const raw = Uint8Array.from(atob(result.image.split(",")[1]), c => c.charCodeAt(0));
      if (version !== editVersion) return;
      const name = input.name.replace(/(-图层)?\.zip$/i, "") + ".png";
      await loadImage(new File([raw], name, { type: "image/png" }), result.project);
    } catch (error) {
      if (version === editVersion) message(error.message, true);
    } finally {
      if (version === editVersion) { busy = false; sync(); }
    }
  }

  function rowView(row, i) {
    const li = document.createElement("li");
    const image = new Image(48, 48);
    image.src = row.png;
    image.alt = "";
    const details = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = row.name;
    const info = document.createElement("small");
    info.textContent = row.pixels + " 像素 · " + (row.color || "原色");
    if (row.color) {
      const swatch = document.createElement("i");
      swatch.style.background = row.color;
      info.append(swatch);
    }
    details.append(title, info);
    const edit = document.createElement("button");
    edit.textContent = "编辑";
    edit.disabled = busy || Boolean(selection.pixels);
    edit.title = selection.pixels ? "请先保存或清空当前选区" : "重新编辑选区、名称和颜色";
    edit.onclick = () => change(i, true);
    const remove = document.createElement("button");
    remove.textContent = "移除";
    remove.disabled = busy;
    remove.onclick = () => change(i, false);
    li.append(image, details, edit, remove);
    return li;
  }

  function render() {
    const editing = Boolean(selection.pixels);
    $("save-layer").disabled = busy || !editing || saved.length >= limit;
    $("layer-name").disabled = busy || !editing;
    $("layer-name").placeholder = "部件 " + (saved.length + 1);
    $("export-project").disabled = busy || (!saved.length && !editing);
    $("layer-count").textContent = saved.length + " / " + limit;
    $("layer-note").textContent = saved.length
      ? "已存像素在原图中淡显并锁定。编辑前请先保存或清空当前选区。"
      : "保存后可继续选择其他部件。项目 ZIP 可重新打开，也包含尚未保存的当前选区。";
    $("layer-list").hidden = !saved.length;
    if (rendered !== saved || busy !== lastBusy || active !== editing) {
      $("layer-list").replaceChildren(...saved.map(rowView));
      rendered = saved;
      lastBusy = busy;
      active = editing;
    }
    $("reset-color").hidden = !tint;
    $("reset-color").style.boxShadow = tint ? "inset 0 -3px " + tint : "";
    $("reset-color").disabled = busy;
    $("reset-color").title = tint ? "当前图层颜色 " + tint + "，点击恢复原色" : "";
    $("download-combined").hidden = !combined || busy;
    if (combined && !busy) {
      $("download-combined").href = combined;
      $("download-combined").download = file.name.replace(/\.png$/i, "") + "-合成.png";
      if (!editing) {
        $("result").hidden = false;
        $("result").src = combined;
        $("result").alt = "已存图层合成预览";
        $("empty-result").hidden = true;
        $("result-heading").textContent = "已存图层合成预览";
      }
    } else $("download-combined").removeAttribute("href");
  }

  function init() {
    $("save-layer").onclick = save;
    $("export-project").onclick = downloadProject;
    $("open-project").onchange = event => {
      if (event.target.files[0]) openProject(event.target.files[0]);
      event.target.value = "";
    };
    $("reset-color").onclick = () => {
      if (busy || !tint) return;
      checkpoint();
      tint = null;
      variant = "";
      message("当前选区已恢复原色。");
      sync();
    };
    $("layer-name").onkeydown = e => { if (e.key === "Enter" && !e.isComposing) save(); };
  }

  return { init, render, draw, exclude, locked, reset, load, openProject, snapshot, restore, checkpoint,
    setTint: (color, style = null) => { tint = color; paintStyle = style; }, full: () => saved.length >= limit };
})();
