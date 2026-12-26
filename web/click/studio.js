"use strict";

window.studio = (() => {
  const simple = true;
  const defaultControls = {
    mode: "relative",
    strength: 100,
    brightness: 0,
    contrast: 100,
    saturation: 100,
    steps: 6,
    outline: false,
    highlight: false
  };
  let currentStyle = { ...defaultControls };

  function style() {
    return { ...currentStyle };
  }

  function restore(savedStyle) {
    currentStyle = { ...defaultControls, ...(savedStyle || {}) };
  }

  function options(form) {
    form.set("review", "1");
    if ($("detail448")?.checked) form.set("detail448", "1");
    form.set("tolerance", "32");
    // A box or brush may supply the entire selection without a positive AI seed.
    if (form.get("mode") === "region" && selection.pixels && form.get("scope") === "guided") {
      const clicks = JSON.parse(form.get("clicks"));
      if (!clicks.some(point => point.positive)) form.set("scope", "fine");
      else if ($("guard-fill")?.checked) form.set("scope", "guarded");
    }
  }

  function colorPick() {}
  function paintDelta(ctx) { window.detailView?.paintReview(ctx); }

  function onModelsLoaded(status) {
    if (status?.models?.includes("v8")) {
      $("model").value = "v8";
    }
    if ($("scope")) {
      $("scope").value = status.models.includes("v9") ? "guided" : "auto";
    }
  }

  function update() {
    syncSheet();
    const paintColor = $("paint-color");
    if (paintColor) paintColor.disabled = busy;
    const resultPanel = $("result")?.closest(".panel");
    if (resultPanel) resultPanel.classList.toggle("tinted", Boolean(variant));
  }

  function afterSync() {
    const brushWrap = $("brush-wrap");
    if (brushWrap) brushWrap.hidden = !pixelEdit;
    const brushSize = $("brush-size");
    if (brushSize) brushSize.disabled = busy;

    if (pixelEdit) {
      $("hint").textContent = positive ? "拖动画笔补选，按住右键擦除。" : "拖动画笔擦除多选的像素。";
    } else if (!positive) {
      $("hint").textContent = "点击或拖框去掉多选的部分。";
    } else {
      $("hint").textContent = selection.pixels ? "点击或拖框补选，按右键点击或拖框减选。" : "点击部件让 AI 选取，也可拖框直接选中。";
    }
    $("reset-color").hidden = true;
    $("result-heading").textContent = variant ? "换色预览" : "选中部件";
    $("result").alt = variant ? "角色换色整图预览" : "透明部件预览";
    $("recolor").textContent = variant ? "查看部件" : "预览换色";
    $("count").textContent = selection.pixels ? `${selection.pixels} 像素` : "未选择";
    $("download").textContent = "下载透明部件";
    $("download-variant").textContent = "下载换色整图";
    $("reset-color").textContent = "恢复原色";
    $("clear").textContent = "重选";
    $("empty-result").textContent = "在原图上点一下，选中的部件会显示在这里";
    window.detailView?.update();
  }

  function renderChoices() {
    const box = $("candidates");
    const list = selection.candidates;
    if (!list || list.length <= 1) {
      box.hidden = true;
      box.replaceChildren();
      return true;
    }
    box.hidden = false;
    let idx = list.findIndex((c) => c.mask === selection.mask);
    if (idx < 0) idx = 0;

    const apply = (nextIdx) => {
      if (busy || stroke || nextIdx < 0 || nextIdx >= list.length || nextIdx === idx) return;
      const option = list[nextIdx];
      layers.checkpoint();
      const delta = option.pixels - selection.pixels;
      selection = {
        ...selection,
        review: "",
        png: option.png,
        mask: option.mask,
        pixels: option.pixels,
        delta: (delta > 0 ? "+" : "") + delta + " 像素"
      };
      variant = "";
      overlay = true;
      message("");
      sync();
    };

    const label = document.createElement("span");
    label.className = "cand-label";
    label.textContent = "调整选中范围";

    const prev = document.createElement("button");
    prev.type = "button";
    prev.className = "cand-step";
    prev.textContent = "选少一点";
    prev.disabled = busy || idx <= 0;
    prev.onclick = () => apply(idx - 1);

    const next = document.createElement("button");
    next.type = "button";
    next.className = "cand-step";
    next.textContent = "选多一点";
    next.disabled = busy || idx >= list.length - 1;
    next.onclick = () => apply(idx + 1);

    box.replaceChildren(label, prev, next);
    const family = list.findIndex(option => option.name === "同色系");
    const recommended = list.findIndex(option => option.name === "推荐");
    const target = idx === family ? recommended : family;
    if (target >= 0 && target !== idx) {
      const toggle = document.createElement("button");
      toggle.className = "cand-step";
      toggle.textContent = target === family ? "选同色系" : "回到推荐";
      toggle.disabled = busy;
      toggle.onclick = () => apply(target);
      box.append(toggle);
    }
    return true;
  }

  function init() {
    document.body.classList.add("studio-simple");
    document.title = "像素工作台";

    const h1 = document.querySelector(".page-title h1");
    if (h1) h1.innerHTML = '<span class="glyph" aria-hidden="true"></span>像素工作台';
    const subtitle = document.querySelector(".page-title p");
    if (subtitle) subtitle.textContent = window.detailView
      ? "支持 64 至 1280 像素的正方形 PNG，透明或纯白背景。"
      : "当前窗口支持 64×64 透明 PNG。请重新启动工作台以使用原尺寸导出。";

    $("sample").textContent = "示例图";
    $("region").textContent = "AI 点选";
    $("pixel").textContent = "画笔";
    $("clear").textContent = "重选";
    $("source-heading").textContent = "原图";
    $("result-heading").textContent = "选中部件";
    $("empty-result").textContent = "在原图上点一下，选中的部件会显示在这里";
    $("download").textContent = "下载透明部件";
    $("download-variant").textContent = "下载换色整图";
    const colorLabel = document.querySelector('label[for="paint-color"]');
    if (colorLabel) colorLabel.textContent = "颜色";

    // 仅在画笔模式显示的笔宽选择器
    $("pixel").parentElement.insertAdjacentHTML(
      "afterend",
      '<label id="brush-wrap" class="brush-control" hidden>笔宽 ' +
      '<select id="brush-size" aria-label="画笔宽度">' +
      '<option value="1">1px</option><option value="3">3px</option>' +
      '<option value="5">5px</option><option value="7">7px</option>' +
      "</select></label>"
    );
    $("brush-size").onchange = () => {
      if (!pixelEdit) $("pixel").click();
    };

    // 默认开启 guided 局部补正
    const scope = $("scope");
    if (scope) {
      if (!Array.from(scope.options).some((o) => o.value === "guided")) {
        scope.add(new Option("AI 局部补正", "guided"));
      }
      $("undo").insertAdjacentHTML("beforebegin",
        '<label title="限制同色区域扩展。若漏选细长部件，可撤销后取消勾选再点。"><input type="checkbox" id="guard-fill"> 防串色</label>');
      $("undo").insertAdjacentHTML("beforebegin",
        '<label title="提高视觉特征采样分辨率。适合试选复杂服装，首点较慢。建议清空选区再对比。"><input type="checkbox" id="detail448"> 细节模式</label>');
      scope.value = "guided";
    }
    if ($("color-assist")) $("color-assist").checked = true;

    // 隐藏主界面冗余控件与术语（保留 DOM 避免破坏现有脚本依赖）
    [
      $("sample-wings"),
      $("open-project"),
      document.querySelector('label[for="open-project"]'),
      $("scope")?.closest("label"),
      $("color-assist")?.closest("label"),
      $("redo"),
      $("model")?.closest("label"),
      $("overlay"),
      $("position"),
      $("change"),
      document.querySelector(".layer-save"),
      document.querySelector(".layers"),
      document.querySelector("footer")
    ].forEach((el) => {
      if (el) el.classList.add("studio-hidden");
    });

    window.detailView?.init();
    initSheet();
    afterSync();
  }

  return {
    simple,
    init,
    style,
    restore,
    options,
    colorPick,
    sync: update,
    afterSync,
    renderChoices,
    onModelsLoaded,
    paint: paintDelta
  };
})();

let gridReference = null;
let gridPending = false;
let gridPreview = null;

function sheetKey() {
  return JSON.stringify([
    selection.mask,
    $("paint-color").value,
    window.studio.style(),
    $("grid-shared").checked,
    $("grid-edges").checked,
    $("grid-band").checked,
  ]);
}

function syncSheet() {
  if (!$("grid-load")) return;
  const ready = gridReference && file === gridReference;
  $("grid-load").disabled = busy || gridPending || !$("grid-file").files.length;
  $("grid-run").disabled = busy || gridPending || !ready || !selection.pixels;
  $("grid-output").hidden = !ready || !gridPreview || gridPreview !== sheetKey();
}

function initSheet() {
  const anchor = $("message") || document.querySelector(".panels");
  if (!anchor) return;
  anchor.insertAdjacentHTML(
    "afterend",
    `
    <details id="grid-panel">
      <summary>精灵表批量换色 <span class="sub-tag">可选</span></summary>
      <div class="grid-tools">
        <input type="file" id="grid-file" accept="image/png" aria-label="选择精灵表 PNG">
        <label>格宽 <input type="number" id="grid-width" min="1" max="64" value="64"></label>
        <label>格高 <input type="number" id="grid-height" min="1" max="64" value="64"></label>
        <label>参考帧 <input type="number" id="grid-index" min="1" max="256" value="1"></label>
        <button type="button" id="grid-load">载入参考帧</button>
        <label title="当所选部件与其他部位颜色相同时，仅在相近高度区间内同步换色，避免误染其他部位"><input type="checkbox" id="grid-band" checked> 按高度匹配共用色</label>
        <label title="在多帧中核对靠近已选部件的共用颜色"><input type="checkbox" id="grid-edges" checked> 跨帧补边</label>
        <label title="不区分部位，整张精灵表中与选区相同的颜色全部替换"><input type="checkbox" id="grid-shared"> 包含全部共用色</label>
        <button type="button" class="export" id="grid-run">生成整表预览</button>
      </div>
      <p>上传多格透明 PNG，载入参考帧并在上方选好部件和目标颜色后，即可批量换色并下载整表。</p>
      <div id="grid-state" role="status"></div>
      <div id="grid-output" hidden>
        <a id="grid-save" class="button export">下载换色精灵表</a>
        <p id="grid-info"></p>
        <img id="grid-image" alt="整表换色结果">
      </div>
    </details>`
  );

  const panel = $("grid-panel");
  panel.oninput = (event) => {
    if (event.target.id === "grid-shared") {
      $("grid-edges").disabled = event.target.checked;
      $("grid-band").disabled = event.target.checked;
    } else if (event.target.id !== "grid-edges" && event.target.id !== "grid-band") {
      gridReference = null;
      $("grid-state").textContent = "";
    }
    syncSheet();
  };

  async function processGrid(extract) {
    const sheet = $("grid-file").files[0];
    if (!sheet) return;
    const key = sheetKey();
    const version = editVersion;
    const status = $("grid-state");
    const form = new FormData();
    form.set("image", sheet);
    for (const name of ["width", "height", "index"]) form.set(name, $("grid-" + name).value);
    if (!extract) {
      form.set("mask", selection.mask);
      form.set("color", $("paint-color").value);
      form.set("style", JSON.stringify(window.studio.style()));
      form.set("shared", $("grid-shared").checked ? "1" : "0");
      form.set("edges", $("grid-edges").checked && !$("grid-shared").checked ? "1" : "0");
      form.set("band", $("grid-band").checked && !$("grid-shared").checked ? "1" : "0");
    }
    gridPending = true;
    gridPreview = null;
    panel.querySelectorAll("input").forEach((el) => { el.disabled = true; });
    status.textContent = "处理中…";
    syncSheet();
    try {
      const response = await fetch(extract ? "/api/frame" : "/api/sheet", { method: "POST", body: form });
      const result = await response.json();
      if (!response.ok) throw new Error(result.error || "处理失败。");
      const name = sheet.name.replace(/\.png$/i, "");
      if (version !== editVersion || key !== sheetKey()) throw new Error("画布已变更，请重试。");
      if (extract) {
        const blob = await (await fetch(result.png)).blob();
        if (version !== editVersion) throw new Error("画布已变更，请重试。");
        gridReference = new File([blob], `${name}-${form.get("index")}.png`, { type: "image/png" });
        await loadImage(gridReference);
        if (file !== gridReference) throw new Error("参考帧加载失败。");
        $("grid-index").max = String(result.count);
        status.textContent = `已载入第 ${form.get("index")} 格（共 ${result.count} 格），请在上方点选部件并选色。`;
      } else {
        gridPreview = key;
        $("grid-image").src = $("grid-save").href = result.png;
        $("grid-save").download = name + "-换色.png";
        const otherTotal = Math.max(0, result.count - 1);
        const otherChanged = result.other_changed ?? Math.max(0, result.changed - 1);
        const otherPixels = result.other_pixels ?? 0;
        const refPixels = result.ref_pixels ?? 0;
        const skipped = result.skipped_shared ?? 0;
        const details = [`匹配 ${result.used} 种颜色`];
        if (result.band_used > 0) details.push(`高度区命中 ${result.band_used} 种共用色`);
        if (skipped > 0) details.push(`跳过 ${skipped} 种共用色`);
        $("grid-info").textContent =
          `已同步 ${result.changed} / ${result.count} 格（其余 ${otherChanged} / ${otherTotal} 格共改色 ${otherPixels} 像素；${details.join("，")}）。`;
        const lowCoverage = otherTotal > 0 && (
          otherChanged === 0 || (refPixels > 0 && otherPixels < refPixels * Math.max(1, otherTotal * 0.15))
        );
        if (lowCoverage && skipped > 0) {
          status.textContent =
            `提示：其余帧换色像素极少（有 ${skipped} 种颜色与选区外共用被跳过），可开启「按高度匹配共用色」或「包含全部共用色」重试。`;
        } else if (otherTotal > 0 && otherChanged === 0) {
          status.textContent = "提示：除参考帧外，其余帧未找到匹配的待换色像素。";
        } else {
          status.textContent = "";
        }
      }
    } catch (error) {
      status.textContent = error.message;
    } finally {
      gridPending = false;
      panel.querySelectorAll("input").forEach((el) => { el.disabled = false; });
      $("grid-edges").disabled = $("grid-shared").checked;
      $("grid-band").disabled = $("grid-shared").checked;
      syncSheet();
    }
  }

  $("grid-load").onclick = () => processGrid(true);
  $("grid-run").onclick = () => processGrid(false);
}

window.addEventListener("DOMContentLoaded", () => import("/assets/materials.js"))
