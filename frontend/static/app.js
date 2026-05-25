const state = {
  bootstrap: null,
  tasks: [],
  selectedTaskId: null,
  pollTimer: null,
  openClassIndex: null,
  classConfigs: [],
  legendScrollTop: 0,
  resultOverlayVisible: false,
  resultOverlayOpacity: 0.5,
  previews: {
    imageA: null,
    imageB: null,
  },
  resultOverlay: null,
  diagnostics: [],
};

function el(id) {
  return document.getElementById(id);
}

function pushDiagnostic(message, detail = "") {
  const text = String(message || "Unknown error");
  const extra = detail ? String(detail) : "";
  if (!extra && state.diagnostics.some((item) => item.message === text && !item.detail)) {
    return;
  }
  state.diagnostics.unshift({
    time: new Date().toISOString(),
    message: text,
    detail: extra,
  });
  state.diagnostics = state.diagnostics.slice(0, 8);
  renderDiagnostics();
}

function renderDiagnostics() {
  const panel = el("run-status-panel");
  if (!panel || state.diagnostics.length === 0) {
    return;
  }
  const items = state.diagnostics.map((item) => `
    <div class="artifact-item">
      <strong>${item.message}</strong>
      <span>${item.time}</span>
      ${item.detail ? `<pre class="artifact-code">${item.detail}</pre>` : ""}
    </div>
  `).join("");
  panel.classList.remove("empty");
  panel.innerHTML = `
    <div class="task-detail-card status-card">
      <div class="artifact-group">
        <h4>运行时诊断</h4>
        <div class="artifact-list">${items}</div>
      </div>
    </div>
  `;
}

window.addEventListener("error", (event) => {
  pushDiagnostic(event.message || "前端脚本错误", event.error?.stack || "");
});

window.addEventListener("unhandledrejection", (event) => {
  const reason = event.reason;
  if (reason instanceof Error) {
    pushDiagnostic(reason.message || "未处理的 Promise 异常", reason.stack || "");
  } else {
    let detail = "";
    if (typeof reason === "string") {
      detail = reason;
    } else {
      try {
        detail = JSON.stringify(reason);
      } catch (error) {
        detail = String(reason);
      }
    }
    pushDiagnostic("未处理的 Promise 异常", detail);
  }
});

async function fetchJson(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || `Request failed: ${response.status}`);
  }
  return response.json();
}

function optionNode(value, label) {
  const option = document.createElement("option");
  option.value = value;
  option.textContent = label;
  return option;
}

function setupCustomSelect(selectId) {
  const nativeSelect = el(selectId);
  const wrapper = document.querySelector(`.custom-select[data-select='${selectId}']`);
  const trigger = el(`${selectId}-trigger`);
  const menu = el(`${selectId}-menu`);
  if (!nativeSelect || !wrapper || !trigger || !menu) return;

  const sync = () => {
    const activeOption = nativeSelect.options[nativeSelect.selectedIndex];
    trigger.textContent = activeOption ? activeOption.textContent : "请选择";
    menu.innerHTML = "";
    Array.from(nativeSelect.options).forEach((option) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `custom-select-option ${option.value === nativeSelect.value ? "active" : ""}`;
      btn.textContent = option.textContent;
      btn.addEventListener("click", () => {
        nativeSelect.value = option.value;
        sync();
        wrapper.classList.remove("open");
        nativeSelect.dispatchEvent(new Event("change"));
      });
      menu.appendChild(btn);
    });
  };

  if (!wrapper.dataset.bound) {
    trigger.addEventListener("click", () => {
      document.querySelectorAll(".custom-select.open").forEach((node) => {
        if (node !== wrapper) node.classList.remove("open");
      });
      wrapper.classList.toggle("open");
    });

    document.addEventListener("click", (event) => {
      if (!wrapper.contains(event.target)) {
        wrapper.classList.remove("open");
      }
    });
    wrapper.dataset.bound = "true";
  }

  sync();
}

async function uploadRasterFile(file, targetId) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch("/api/uploads", {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    const detail = await response.text();
    throw new Error(detail || "upload failed");
  }
  const payload = await response.json();
  el(targetId).value = payload.path;
  const labelId = `${targetId}-label`;
  const labelNode = document.getElementById(labelId);
  if (labelNode) {
    labelNode.textContent = `${payload.filename} · ${(payload.size / 1024 / 1024).toFixed(2)} MB`;
  }
  const card = document.querySelector(`.upload-card[data-target='${targetId}']`);
  if (card) {
    card.classList.add("has-file");
  }
  if (targetId === "image-a") {
    state.previews.imageA = payload.preview || null;
  }
  if (targetId === "image-b") {
    state.previews.imageB = payload.preview || null;
  }
  if (payload.preview_error) {
    pushDiagnostic(`预览生成失败: ${payload.filename}`, payload.preview_error);
  }
  renderWorkspacePreview();
  return payload;
}

function updateImageAreaLabels() {
  const modeNode = el("task-mode");
  const imageATitle = el("image-a-title");
  const imageBTitle = el("image-b-title");
  const imageAInput = el("image-a");
  const imageBInput = el("image-b");
  const imageALabel = el("image-a-label");
  const imageBLabel = el("image-b-label");
  if (!modeNode || !imageATitle || !imageBTitle || !imageAInput || !imageBInput || !imageALabel || !imageBLabel) {
    return;
  }
  const mode = modeNode.value;
  const isPairTask = mode === "building_change" || mode === "semantic_change";
  imageATitle.textContent = isPairTask ? "影像 A" : "单期影像";
  imageBTitle.textContent = "影像 B";

  if (!imageAInput.value) {
    imageALabel.textContent = "";
  }
  if (!imageBInput.value) {
    imageBLabel.textContent = "";
  }
}

function renderWorkspacePreview() {
  const modeNode = el("task-mode");
  if (!modeNode) {
    return;
  }
  const mode = modeNode.value;
  const single = document.getElementById("preview-single");
  const compare = document.getElementById("preview-compare");
  const meta = document.getElementById("preview-meta");
  const previewSingleImage = document.getElementById("preview-single-image");
  const previewSingleOverlay = document.getElementById("preview-single-overlay");
  const previewImageA = document.getElementById("preview-image-a");
  const previewImageB = document.getElementById("preview-image-b");
  const previewCompareOverlay = document.getElementById("preview-compare-overlay");
  if (!single || !compare || !meta || !previewSingleImage || !previewSingleOverlay || !previewImageA || !previewImageB || !previewCompareOverlay) {
    return;
  }

  single.classList.add("hidden");
  compare.classList.add("hidden");
  meta.classList.add("hidden");
  previewSingleOverlay.classList.add("hidden");
  previewCompareOverlay.classList.add("hidden");

  if (mode === "segmentation" && state.previews.imageA?.preview_url) {
    previewSingleImage.src = state.previews.imageA.preview_url;
    if (state.resultOverlayVisible && state.resultOverlay?.preview_url) {
      previewSingleOverlay.src = state.resultOverlay.preview_url;
      previewSingleOverlay.style.opacity = String(state.resultOverlayOpacity);
      previewSingleOverlay.classList.remove("hidden");
    }
    single.classList.remove("hidden");
    updatePreviewMeta(state.previews.imageA);
    meta.classList.remove("hidden");
    return;
  }

  if ((mode === "building_change" || mode === "semantic_change")
      && state.previews.imageA?.preview_url
      && state.previews.imageB?.preview_url) {
    previewImageA.src = state.previews.imageA.preview_url;
    previewImageB.src = state.previews.imageB.preview_url;
    if (state.resultOverlayVisible && state.resultOverlay?.preview_url) {
      previewCompareOverlay.src = state.resultOverlay.preview_url;
      previewCompareOverlay.style.opacity = String(state.resultOverlayOpacity);
      previewCompareOverlay.classList.remove("hidden");
    }
    compare.classList.remove("hidden");
    updatePreviewSlider();
    updatePreviewMeta(state.previews.imageA);
    meta.classList.remove("hidden");
    return;
  }

}

function updatePreviewSlider() {
  const slider = document.getElementById("preview-slider");
  const clip = document.getElementById("preview-clip");
  const divider = document.getElementById("preview-divider");
  if (!slider || !clip || !divider) {
    return;
  }
  const value = Number(slider.value);
  clip.style.clipPath = `inset(0 ${100 - value}% 0 0)`;
  divider.style.left = `${value}%`;
}

function updatePreviewMeta(preview) {
  const top = document.getElementById("preview-meta-top");
  const bottom = document.getElementById("preview-meta-bottom");
  if (!top || !bottom) {
    return;
  }
  if (!preview) {
    top.textContent = "CRS / 分辨率";
    bottom.textContent = "坐标";
    return;
  }
  const res = preview.resolution ? `${preview.resolution[0].toFixed(2)} × ${preview.resolution[1].toFixed(2)}` : "-";
  top.textContent = `${preview.crs || "Unknown CRS"} · ${res}`;
  bottom.textContent = "移动鼠标查看坐标";
}

function updatePreviewCoordinate(clientX, clientY) {
  const mode = el("task-mode").value;
  const container = mode === "segmentation"
    ? document.getElementById("preview-single")
    : document.getElementById("preview-compare");
  const preview = state.previews.imageA;
  const bottom = document.getElementById("preview-meta-bottom");

  if (!container || !preview?.bounds_4326) {
    return;
  }

  const rect = container.getBoundingClientRect();
  const imageAspect = preview.width / preview.height;
  const containerAspect = rect.width / rect.height;
  let drawWidth;
  let drawHeight;
  let offsetX;
  let offsetY;

  if (imageAspect > containerAspect) {
    drawWidth = rect.width;
    drawHeight = rect.width / imageAspect;
    offsetX = 0;
    offsetY = (rect.height - drawHeight) / 2;
  } else {
    drawHeight = rect.height;
    drawWidth = rect.height * imageAspect;
    offsetX = (rect.width - drawWidth) / 2;
    offsetY = 0;
  }

  const localX = clientX - rect.left - offsetX;
  const localY = clientY - rect.top - offsetY;
  if (localX < 0 || localY < 0 || localX > drawWidth || localY > drawHeight) {
    bottom.textContent = "移动鼠标查看坐标";
    return;
  }

  const [minLon, minLat, maxLon, maxLat] = preview.bounds_4326;
  const lon = minLon + (localX / drawWidth) * (maxLon - minLon);
  const lat = maxLat - (localY / drawHeight) * (maxLat - minLat);
  bottom.textContent = `Lon ${lon.toFixed(6)} · Lat ${lat.toFixed(6)}`;
}

function bindPreviewInteractions() {
  const single = document.getElementById("preview-single");
  const compare = document.getElementById("preview-compare");
  const divider = document.getElementById("preview-divider");
  const slider = document.getElementById("preview-slider");

  if (!single || !compare || !divider || !slider) {
    return;
  }

  [single, compare].forEach((node) => {
    node.addEventListener("dragstart", (event) => event.preventDefault());
    node.addEventListener("mousedown", (event) => {
      if (event.target !== divider && !divider.contains(event.target)) {
        event.preventDefault();
      }
    });
  });

  [single, compare].forEach((node) => {
    node.addEventListener("mousemove", (event) => updatePreviewCoordinate(event.clientX, event.clientY));
    node.addEventListener("mouseleave", () => {
      const bottom = document.getElementById("preview-meta-bottom");
      bottom.textContent = "移动鼠标查看坐标";
    });
  });

  let dragging = false;
  divider.addEventListener("pointerdown", () => {
    dragging = true;
    document.body.classList.add("preview-dragging");
  });
  window.addEventListener("pointerup", () => {
    dragging = false;
    document.body.classList.remove("preview-dragging");
  });
  window.addEventListener("pointermove", (event) => {
    if (!dragging || compare.classList.contains("hidden")) {
      return;
    }
    const rect = compare.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (event.clientX - rect.left) / rect.width));
    slider.value = String(Math.round(ratio * 100));
    updatePreviewSlider();
  });
}

function bindUploadCard(targetId) {
  const card = document.querySelector(`.upload-card[data-target='${targetId}']`);
  const fileInput = el(`${targetId}-file`);
  const browseBtn = el(`${targetId}-browse`);

  if (!card || !fileInput || !browseBtn) {
    return;
  }

  browseBtn.addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", async (event) => {
    const [file] = event.target.files || [];
    if (!file) return;
    try {
      await uploadRasterFile(file, targetId);
    } catch (error) {
      alert(`上传失败: ${error.message}`);
    }
  });

  ["dragenter", "dragover"].forEach((type) => {
    card.addEventListener(type, (event) => {
      event.preventDefault();
      card.classList.add("dragover");
    });
  });

  ["dragleave", "drop"].forEach((type) => {
    card.addEventListener(type, (event) => {
      event.preventDefault();
      if (type === "drop") {
        const [file] = event.dataTransfer?.files || [];
        if (file) {
          uploadRasterFile(file, targetId).catch((error) => {
            alert(`上传失败: ${error.message}`);
          });
        }
      }
      card.classList.remove("dragover");
    });
  });
}

function renderModes() {
  const select = el("task-mode");
  select.innerHTML = "";
  state.bootstrap.task_modes.forEach((mode) => {
    select.appendChild(optionNode(mode.id, mode.label));
  });
}

function renderPresets() {
  return;
}

function renderMergeMethods() {
  const select = el("merge-method");
  select.innerHTML = "";
  state.bootstrap.merge_methods.forEach((item) => {
    select.appendChild(optionNode(item.id, item.label));
  });
}

function renderOutputFormats() {
  const wrap = el("output-formats");
  wrap.innerHTML = "";
  state.bootstrap.output_formats.forEach((fmt) => {
    const label = document.createElement("label");
    label.className = "chip";
    label.innerHTML = `<input type="checkbox" value="${fmt.id}" checked /> <span>${fmt.label}</span>`;
    wrap.appendChild(label);
  });
}

function addPromptRow(promptList, value = "") {
  const row = document.createElement("div");
  row.className = "prompt-row";
  row.innerHTML = `
    <input type="text" class="prompt-input" placeholder="例如 river" value="${value}" />
    <button type="button" class="icon-btn prompt-remove-btn" aria-label="删除提示词">×</button>
  `;
  row.querySelector(".prompt-remove-btn").addEventListener("click", () => {
    row.remove();
  });
  promptList.appendChild(row);
}

function renderPresetClasses(presetId = null) {
  const effectivePresetId = presetId;
  const preset = state.bootstrap.presets.find((item) => item.id === effectivePresetId);
  if (!preset) {
    return;
  }
  state.classConfigs = preset.classes.map((item) => ({
    name: item.name || "",
    display_name: item.display_name || "",
    color: item.color || "#3c96ff",
    prompts: item.prompts?.length ? [...item.prompts] : [""],
    enabled: item.enabled ?? true,
    source: item.source || "preset",
  }));
  state.openClassIndex = null;
  renderClassSummary();
}

function renderClassSummary() {
  const classes = state.classConfigs;
  const enabledClasses = classes.filter((item) => item.enabled);
  el("class-section-count").textContent = `${enabledClasses.length} 类`;

  const names = enabledClasses.map((item) => item.display_name);
  el("class-summary-text").textContent = enabledClasses.length
    ? `已启用：${names.join("、")}`
    : "当前未启用任何地物类别。背景类默认隐式保留。";

  const wrap = el("class-summary-table");
  wrap.innerHTML = "";
  el("class-list").innerHTML = "";

  classes.forEach((item, index) => {
    const row = document.createElement("div");
    row.className = "class-summary-row";
    const displayName = item.display_name || item.name || "未命名类别";
    row.innerHTML = `
      <label class="class-row-check">
        <input type="checkbox" class="summary-check-input" ${item.enabled ? "checked" : ""} />
        <span class="class-check-box summary"></span>
      </label>
      <span class="class-color-dot" style="background:${item.color}"></span>
      <span class="class-summary-name">${displayName}</span>
      <div class="class-summary-actions">
        <button type="button" class="row-action-btn edit-btn">编辑</button>
      </div>
    `;
      row.querySelector(".summary-check-input").addEventListener("change", (event) => {
      state.classConfigs[index].enabled = event.target.checked;
      renderClassSummary();
    });
    row.querySelector(".edit-btn").addEventListener("click", () => {
      state.openClassIndex = state.openClassIndex === index ? null : index;
      renderClassSummary();
    });
    wrap.appendChild(row);

    if (state.openClassIndex === index) {
      const editor = buildClassEditor(item, index);
      row.insertAdjacentElement("afterend", editor);
    }
  });
}

function buildClassEditor(item, index) {
  const tpl = el("class-card-template");
  const node = tpl.content.firstElementChild.cloneNode(true);
  node.classList.add("open");
  node.querySelector(".class-card-title").textContent = item.display_name || item.name || "类别编辑";
  node.querySelector(".class-name-input").value = item.name || "";
  node.querySelector(".class-display-input").value = item.display_name || "";
  node.querySelector(".class-color-input").value = item.color || "#3c96ff";

  node.querySelector(".class-name-input").addEventListener("input", (event) => {
    state.classConfigs[index].name = event.target.value;
  });
  node.querySelector(".class-display-input").addEventListener("input", (event) => {
    state.classConfigs[index].display_name = event.target.value;
  });
  node.querySelector(".class-color-input").addEventListener("input", (event) => {
    state.classConfigs[index].color = event.target.value;
    renderClassSummary();
  });

  const promptList = node.querySelector(".prompt-list");
  promptList.innerHTML = "";
  item.prompts.forEach((prompt, promptIndex) => {
    const row = document.createElement("div");
    row.className = "prompt-row";
    row.innerHTML = `
      <input type="text" class="prompt-input" placeholder="例如 river" value="${prompt}" />
      <button type="button" class="icon-btn prompt-remove-btn" aria-label="删除提示词">×</button>
    `;
    row.querySelector(".prompt-input").addEventListener("input", (event) => {
      state.classConfigs[index].prompts[promptIndex] = event.target.value;
    });
    row.querySelector(".prompt-remove-btn").addEventListener("click", () => {
      state.classConfigs[index].prompts.splice(promptIndex, 1);
      if (state.classConfigs[index].prompts.length === 0) {
        state.classConfigs[index].prompts.push("");
      }
      renderClassSummary();
    });
    promptList.appendChild(row);
  });

  node.querySelector(".prompt-add-btn").addEventListener("click", () => {
    state.classConfigs[index].prompts.push("");
    renderClassSummary();
  });

  node.querySelector(".class-card-close").addEventListener("click", () => {
    state.openClassIndex = null;
    renderClassSummary();
  });

  return node;
}

function updatePresetForMode() {
  const mode = el("task-mode").value;
  const modeConfig = state.bootstrap.task_modes.find((item) => item.id === mode);
  if (!modeConfig?.preset_key) {
    return;
  }
  renderPresetClasses(modeConfig.preset_key);
}

function applyDefaults() {
  const defaults = state.bootstrap.default_form;
  el("tile-size").value = defaults.tile_size;
  el("overlap").value = defaults.overlap;
  el("min-area-px").value = defaults.min_area_px;
  el("simplify-tolerance").value = defaults.simplify_tolerance;
  el("merge-method").value = defaults.merge_method;
  el("save-tiles").checked = defaults.save_tiles;
}

function updatePairVisibility() {
  const mode = el("task-mode").value;
  const pairOnly = document.querySelectorAll(".pair-only");
  const needsPair = mode === "building_change" || mode === "semantic_change";
  pairOnly.forEach((node) => {
    node.style.display = needsPair ? "block" : "none";
  });
  updateImageAreaLabels();
  renderWorkspacePreview();
  if (mode === "building_change") {
    pushDiagnostic("建筑变化检测支持 tif/tiff/png/jpg/jpeg。普通图片可直接检测，但不包含地理参考信息。");
  }
}

function updateAlignmentHint() {
  el("alignment-state").textContent = el("alignment-enabled").checked
    ? "当前会先进入转换 / 对齐阶段"
    : "当前未启用转换";
}

function modeLabel(modeId) {
  return state.bootstrap.task_modes.find((item) => item.id === modeId)?.label || modeId;
}

function stageLabel(stage) {
  const labels = {
    queued: "等待执行",
    prepared: "配置已就绪",
    initializing: "初始化运行环境",
    model_init: "加载模型",
    tiling: "切块推理",
    vectorizing: "矢量导出",
    completed: "已完成",
    failed: "执行失败",
  };
  return labels[stage] || stage;
}

function statusDotClass(status) {
  if (status === "failed") return "status-dot failed";
  if (status === "pending") return "status-dot pending";
  return "status-dot";
}

function renderTasks() {
  // 右侧不再展示传统任务队列列表，改为结果面板。
}

async function renderTaskDetail(taskId) {
  const statusPanel = el("run-status-panel");
  const visualPanel = el("visualization-panel");
  const task = await fetchJson(`/api/tasks/${taskId}`);
  const selectedClasses = task.runtime?.selected_classes || [];
  const canRun = task.status !== "running" && task.status !== "completed";
  const patchProgressText = task.status === "running"
    ? `${Math.round(task.progress * 100)}% · ${stageLabel(task.stage)}`
    : `${Math.round(task.progress * 100)}%`;
  const errorText = task.runtime?.error || "";
  const tracebackText = task.runtime?.traceback || "";

  statusPanel.classList.remove("empty");
  visualPanel.classList.remove("empty");

  statusPanel.innerHTML = `
    <div class="task-detail-card status-card">
      <div class="task-detail-top">
        <div>
          <h3>${task.name}</h3>
          <p class="detail-copy">${modeLabel(task.mode)}</p>
          <p class="detail-time">${task.created_at}</p>
        </div>
        <div class="detail-stage">
          <span class="${statusDotClass(task.status)}"></span>
          <span>${stageLabel(task.stage)}</span>
        </div>
      </div>

      <div class="detail-progress">
        <div class="detail-progress-row">
          <strong>${task.message}</strong>
          <span>${patchProgressText}</span>
        </div>
        <div class="progress-track">
          <div class="progress-fill" style="width:${Math.max(4, task.progress * 100)}%"></div>
        </div>
      </div>

      <div class="detail-grid">
        <div class="detail-metric">
          <span>阶段</span>
          <strong>${stageLabel(task.stage)}</strong>
        </div>
        <div class="detail-metric">
          <span>状态</span>
          <strong>${task.status}</strong>
        </div>
        <div class="detail-metric">
          <span>类别数</span>
          <strong>${selectedClasses.length || 0}</strong>
        </div>
        <div class="detail-metric">
          <span>切块</span>
          <strong>${task.tiling.tile_size}px</strong>
        </div>
      </div>

      <div class="detail-actions">
        ${canRun ? '<button id="run-selected-task-btn" class="secondary-btn subtle" type="button">运行当前任务</button>' : ""}
      </div>
      ${errorText ? `
        <div class="artifact-group">
          <h4>错误信息</h4>
          <p>${errorText}</p>
        </div>
      ` : ""}
      ${tracebackText ? `
        <div class="artifact-group">
          <h4>Traceback</h4>
          <pre class="artifact-code">${tracebackText}</pre>
        </div>
      ` : ""}
    </div>
  `;

  const legends = buildLegends(task);
  state.resultOverlay = task.runtime?.result?.previews?.overlay || null;
  visualPanel.innerHTML = `
    <div class="task-detail-card">
      <label class="legend-toggle">
        <input id="overlay-visibility-toggle" type="checkbox" ${state.resultOverlayVisible ? "checked" : ""} />
        <span>叠加显示结果</span>
      </label>
      <div class="overlay-opacity">
        <span>透明度</span>
        <input id="overlay-opacity-slider" type="range" min="0" max="100" value="${Math.round(state.resultOverlayOpacity * 100)}" />
        <strong>${Math.round(state.resultOverlayOpacity * 100)}%</strong>
      </div>
      <div class="artifact-group">
        <h4>图例</h4>
        <div class="legend-list">
          ${legends.map((item) => `
            <label class="legend-item">
              <input type="checkbox" checked />
              <span class="legend-swatch" style="background:${item.color}"></span>
              <span class="legend-text">${item.label}</span>
            </label>
          `).join("")}
        </div>
      </div>
      <div class="artifact-group">
        <h4>渲染说明</h4>
        <p>${task.mode === "segmentation"
          ? "语义分割按类别颜色渲染，可勾选控制类别显示。"
          : task.mode === "semantic_change"
            ? "语义变化使用随机转移色展示，可滚动查看完整图例。"
            : "建筑变化使用黑白二值结果展示。"}
        </p>
      </div>
    </div>
  `;

  const legendList = visualPanel.querySelector(".legend-list");
  if (legendList) {
    legendList.scrollTop = state.legendScrollTop;
    legendList.addEventListener("scroll", () => {
      state.legendScrollTop = legendList.scrollTop;
    });
  }

  const overlayToggle = document.getElementById("overlay-visibility-toggle");
  if (overlayToggle) {
    overlayToggle.addEventListener("change", (event) => {
      state.resultOverlayVisible = event.target.checked;
      renderWorkspacePreview();
    });
  }

  const opacitySlider = document.getElementById("overlay-opacity-slider");
  if (opacitySlider) {
    opacitySlider.addEventListener("input", (event) => {
      state.resultOverlayOpacity = Number(event.target.value) / 100;
      const valueNode = opacitySlider.parentElement.querySelector("strong");
      if (valueNode) valueNode.textContent = `${Math.round(state.resultOverlayOpacity * 100)}%`;
      renderWorkspacePreview();
    });
  }

  renderWorkspacePreview();

  const runBtn = document.getElementById("run-selected-task-btn");
  if (runBtn) {
    runBtn.addEventListener("click", async () => {
      try {
        await startTask(task.id);
      } catch (error) {
        alert(`启动任务失败: ${error.message}`);
      }
    });
  }
}

function buildLegends(task) {
  if (task.mode === "segmentation") {
    return (task.classes || [])
      .filter((item) => item.enabled)
      .map((item) => ({ label: item.display_name, color: item.color }));
  }

  if (task.mode === "building_change") {
    return [
      { label: "未变化", color: "#111111" },
      { label: "变化", color: "#FFFFFF" },
    ];
  }

  if (task.mode === "semantic_change") {
    const classes = (task.classes || []).filter((item) => item.enabled);
    const legends = [];
    let index = 0;
    for (let i = 0; i < classes.length; i += 1) {
      for (let j = 0; j < classes.length; j += 1) {
        if (i === j) continue;
        const hue = (index * 47) % 360;
        legends.push({
          label: `${classes[i].display_name} / ${classes[j].display_name}`,
          color: `hsl(${hue} 68% 58%)`,
        });
        index += 1;
      }
    }
    return legends;
  }

  return [];
}

async function startTask(taskId) {
  await fetchJson(`/api/tasks/${taskId}/start`, { method: "POST" });
  const localTask = state.tasks.find((item) => item.id === taskId);
  if (localTask) {
    localTask.status = "pending";
    localTask.progress = Math.max(localTask.progress || 0, 0.02);
    localTask.stage = "queued";
    localTask.message = "任务已进入执行队列";
  }
  state.selectedTaskId = taskId;
  await renderTaskDetail(taskId);
  await refreshTasks(true);
}

function gatherClasses() {
  return state.classConfigs.map((item) => ({
    name: item.name.trim(),
    display_name: item.display_name.trim(),
    color: item.color,
    prompts: item.prompts.map((prompt) => prompt.trim()).filter(Boolean),
    enabled: item.enabled,
    source: item.source || "mixed",
  })).filter((item) => item.name && item.display_name);
}

function gatherOutputFormats() {
  return Array.from(document.querySelectorAll("#output-formats input[type='checkbox']:checked"))
    .map((node) => node.value);
}

async function createTask() {
  const mode = el("task-mode").value;
  const payload = {
    name: el("task-name").value.trim() || `未命名任务-${Date.now()}`,
    mode,
    image_a: el("image-a").value.trim(),
    image_b: el("image-b").value.trim() || null,
    classes: gatherClasses(),
    preset_id: state.bootstrap.task_modes.find((item) => item.id === mode)?.preset_key || null,
    tiling: {
      tile_size: Number(el("tile-size").value),
      overlap: Number(el("overlap").value),
      merge_method: el("merge-method").value,
      min_area_px: Number(el("min-area-px").value),
      simplify_tolerance: Number(el("simplify-tolerance").value),
    },
    outputs: {
      output_formats: gatherOutputFormats(),
      save_tiles: el("save-tiles").checked,
      vector_format: gatherOutputFormats().filter((item) => item !== "geotiff"),
    },
    alignment: {
      enabled: el("alignment-enabled").checked,
      reference_image: el("image-a").value.trim() || null,
      resampling: "bilinear",
      target_crs: null,
    },
    notes: "",
  };

  return fetchJson("/api/tasks", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

async function refreshTasks(keepSelection = false) {
  state.tasks = await fetchJson("/api/tasks");
  const runningTask = state.tasks.find((task) => task.status === "running");
  if (runningTask) {
    state.selectedTaskId = runningTask.id;
  } else if (keepSelection && state.selectedTaskId && !state.tasks.find((task) => task.id === state.selectedTaskId)) {
    state.selectedTaskId = state.tasks[0]?.id || null;
  }
  renderTasks();
  if (state.selectedTaskId) {
    await renderTaskDetail(state.selectedTaskId);
  } else {
    el("run-status-panel").className = "result-panel empty";
    el("visualization-panel").className = "result-panel empty";
    el("run-status-panel").textContent = "任务开始执行后显示运行状态。";
    el("visualization-panel").textContent = "任务执行后显示图例与叠加控制。";
    state.resultOverlay = null;
    state.resultOverlayVisible = false;
    renderWorkspacePreview();
  }
}

function startPolling() {
  if (state.pollTimer) {
    clearInterval(state.pollTimer);
  }
  state.pollTimer = setInterval(() => {
    refreshTasks(true).catch((error) => console.error(error));
  }, 3000);
}

async function bootstrap() {
  state.bootstrap = await fetchJson("/api/bootstrap");
  renderModes();
  renderPresets();
  renderMergeMethods();
  renderOutputFormats();
  applyDefaults();
  updatePresetForMode();
  updatePairVisibility();
  updateAlignmentHint();
  bindUploadCard("image-a");
  bindUploadCard("image-b");
  updateImageAreaLabels();
  document.getElementById("preview-slider")?.addEventListener("input", updatePreviewSlider);
  bindPreviewInteractions();
  setupCustomSelect("task-mode");
  setupCustomSelect("merge-method");
  renderWorkspacePreview();

  el("task-mode")?.addEventListener("change", () => {
    updatePairVisibility();
    updatePresetForMode();
    setupCustomSelect("task-mode");
  });
  el("alignment-enabled")?.addEventListener("change", updateAlignmentHint);
  el("add-class-btn")?.addEventListener("click", () => {
    state.classConfigs.push({
      name: `custom_${state.classConfigs.length + 1}`,
      display_name: "自定义类别",
      color: "#7F8B86",
      prompts: [""],
      enabled: true,
      source: "custom",
    });
    state.openClassIndex = state.classConfigs.length - 1;
    renderClassSummary();
  });
  el("create-run-task-btn")?.addEventListener("click", async () => {
    try {
      const task = await createTask();
      state.tasks.unshift(task);
      state.selectedTaskId = task.id;
      await renderTaskDetail(task.id);
      await startTask(task.id);
    } catch (error) {
      alert(`创建并运行失败: ${error.message}`);
    }
  });

  await refreshTasks();
  startPolling();
}

bootstrap().catch((error) => {
  console.error(error);
  alert(`初始化失败: ${error.message}`);
});
