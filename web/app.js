(() => {
  const dropzone = document.getElementById("dropzone");
  const fileInput = document.getElementById("file-input");
  const btnChoose = document.getElementById("btn-choose");
  const btnSample = document.getElementById("btn-sample");
  const btnDownloadZip = document.getElementById("btn-download-zip");
  const errorBox = document.getElementById("error-box");
  const infoBox = document.getElementById("info-box");
  const statusPill = document.getElementById("model-status");
  const statusText = document.getElementById("model-status-text");
  const resultsPanel = document.getElementById("results-panel");
  const resultMeta = document.getElementById("result-meta");
  const imgInput = document.getElementById("img-input");
  const inputStats = document.getElementById("input-stats");
  const layersGrid = document.getElementById("layers-grid");
  const bgChips = Array.from(document.querySelectorAll(".chip[data-bg]"));

  let currentBg = "light";
  let lastZipData = null;
  let isBusy = false;
  let sampleAvailable = false;

  function showError(message) {
    errorBox.textContent = message;
    errorBox.hidden = false;
  }

  function clearError() {
    errorBox.textContent = "";
    errorBox.hidden = true;
  }

  function showInfo(message) {
    infoBox.textContent = message;
    infoBox.hidden = false;
  }

  function clearInfo() {
    infoBox.textContent = "";
    infoBox.hidden = true;
  }

  function setBusy(busy) {
    isBusy = busy;
    btnChoose.disabled = busy;
    btnSample.disabled = busy || !sampleAvailable;
    btnDownloadZip.disabled = busy || !lastZipData;
  }

  function applyBackground(bgMode) {
    currentBg = bgMode;
    bgChips.forEach((chip) => {
      chip.classList.toggle("active", chip.dataset.bg === bgMode);
    });
    document.querySelectorAll(".canvas-stage").forEach((stage) => {
      stage.classList.toggle("bg-light", bgMode === "light");
      stage.classList.toggle("bg-dark", bgMode === "dark");
    });
  }

  function base64ToBlob(base64Str, mimeType) {
    const binary = atob(base64Str);
    const len = binary.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Blob([bytes], { type: mimeType });
  }

  function renderResult(data) {
    resultsPanel.hidden = false;
    imgInput.src = data.input.data_url;
    inputStats.textContent = `前景 ${data.input.foreground_pixels} px · 透明 ${data.input.transparent_pixels} px`;
    resultMeta.textContent = `来源：${data.source_name} · 推理耗时 ${data.elapsed_ms} ms · ZIP 大小 ${(data.zip.size_bytes / 1024).toFixed(1)} KB`;

    layersGrid.innerHTML = "";
    data.layers.forEach((layer) => {
      const card = document.createElement("article");
      card.className = "sprite-card";

      const head = document.createElement("div");
      head.className = "card-head";
      head.innerHTML = `<span class="card-title">${layer.label}</span><span class="badge">${layer.name}</span>`;

      const stage = document.createElement("div");
      stage.className = `canvas-stage bg-${currentBg}`;

      const img = document.createElement("img");
      img.className = "pixel-art";
      img.src = layer.data_url;
      img.alt = `${layer.label} (${layer.name})`;
      stage.appendChild(img);

      const foot = document.createElement("div");
      foot.className = "card-foot";

      const statSpan = document.createElement("span");
      statSpan.textContent = `${layer.pixel_count} px (${layer.ratio_percent}%)`;

      const dlLink = document.createElement("a");
      dlLink.className = "link-btn";
      dlLink.href = layer.data_url;
      dlLink.download = `${layer.name}.png`;
      dlLink.textContent = "保存 PNG";

      foot.appendChild(statSpan);
      foot.appendChild(dlLink);

      card.appendChild(head);
      card.appendChild(stage);
      card.appendChild(foot);
      layersGrid.appendChild(card);
    });

    lastZipData = data.zip;
    btnDownloadZip.disabled = false;
  }

  async function runPredict(formData, labelText) {
    if (isBusy) return;
    clearError();
    showInfo(`正在推理：${labelText}…`);
    setBusy(true);

    try {
      const resp = await fetch("/api/predict", {
        method: "POST",
        body: formData,
      });
      const data = await resp.json().catch(() => ({ ok: false, error: `服务器返回异常状态（HTTP ${resp.status}）` }));

      if (!resp.ok || !data.ok) {
        showError(data.error || `推理失败（HTTP ${resp.status}）`);
        return;
      }
      renderResult(data);
    } catch (err) {
      showError(`网络请求失败：${err.message || err}`);
    } finally {
      clearInfo();
      setBusy(false);
    }
  }

  function handleSelectedFile(file) {
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".png") && file.type && file.type !== "image/png") {
      showError(`仅支持 PNG 格式图片，当前文件为：${file.name}`);
      return;
    }
    const formData = new FormData();
    formData.append("file", file);
    runPredict(formData, file.name);
  }

  async function refreshStatus() {
    try {
      const resp = await fetch("/api/status");
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        throw new Error("无法获取服务状态");
      }

      if (data.model.ready) {
        statusPill.dataset.state = "ready";
        statusText.textContent = "模型已就绪";
      } else {
        statusPill.dataset.state = "warn";
        statusText.textContent = data.model.message || "模型未就绪";
      }

      const style = data.constraints?.style;
      if (style) {
        document.getElementById("subtitle-style").textContent = style;
        document.getElementById("constraint-style").textContent = style;
      }
      sampleAvailable = Boolean(data.sample && data.sample.available);
      if (data.sample.label) btnSample.textContent = data.sample.label;
      btnSample.disabled = isBusy || !sampleAvailable;
      btnSample.title = sampleAvailable
        ? `使用内置示例 ${data.sample.path} 进行拆层`
        : `示例文件 ${data.sample.path} 暂未就绪`;
    } catch (_err) {
      statusPill.dataset.state = "warn";
      statusText.textContent = "状态检查失败";
    }
  }

  btnChoose.addEventListener("click", () => {
    fileInput.value = "";
    fileInput.click();
  });

  dropzone.addEventListener("click", () => {
    fileInput.value = "";
    fileInput.click();
  });

  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.value = "";
      fileInput.click();
    }
  });

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0];
    handleSelectedFile(file);
  });

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });

  dropzone.addEventListener("dragleave", () => {
    dropzone.classList.remove("dragover");
  });

  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    const file = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
    handleSelectedFile(file);
  });

  btnSample.addEventListener("click", () => {
    if (!sampleAvailable) return;
    const formData = new FormData();
    formData.append("use_sample", "true");
    runPredict(formData, "samples/input.png");
  });

  btnDownloadZip.addEventListener("click", () => {
    if (!lastZipData) return;
    const blob = base64ToBlob(lastZipData.base64, "application/zip");
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = lastZipData.filename || "layers.zip";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  });

  bgChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      applyBackground(chip.dataset.bg);
    });
  });

  refreshStatus();
})();
