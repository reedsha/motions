// Offline, zero-dependency UI controller for the local `motions` workbench.
(() => {
  const state = {
    activeTab: "testing",
    index: null,
    selectedQuality: "good",
    markStartMs: 0,
    markEndMs: 0,
    playing: false,
    playbackTimer: null,
    activeDotTable: null,
    lastSentFrameIdx: -1,
    wsLive: null,
    webcamStream: null,
    lastResult: null,
    jobRunning: false,
    bundleLoaded: false,
    bundleInfo: null,
    labelPlaying: false,
    labelDotTable: null,
    labelCurrentVideoId: null,
    labelTimelineTimer: null,
    benchmarkRows: [],
    downloadableModels: [],
    downloadingModelId: null,
    settings: null,
    settingsDirty: false,
    stepWasDone: {},
    stepManualState: {},
    trainingManualOverride: false,
    importSubmitting: false,
    labelManualOverride: false,
    settingsManualEdit: false,
    settingsSaving: false,
    registerSubmitting: false,
    pipelineStatus: null,
    agentLogEntries: [],
    labelQueueSummary: null,
    repCards: [],
    labelMonitorLabels: [],
    labelStatusFilter: "all",
    selectedRepKey: null,
    calibrationReport: null,
    calibrationError: null,
    resolvingLabel: false,
  };

  const MANAGED_LOCK_TOOLTIP = "Managed by AI agents — click Manual Override to edit manually";

  const $ = (id) => document.getElementById(id);

  // ==================== COLLAPSIBLE SIDEBAR ====================
  const SIDEBAR_STORAGE_KEY = "motions-sidebar-collapsed";

  function readStoredSidebarCollapsed() {
    try {
      return localStorage.getItem(SIDEBAR_STORAGE_KEY) === "true";
    } catch {
      return false;
    }
  }

  function applySidebarCollapsed(collapsed, persist = false) {
    const shell = $("appShell");
    if (!shell) return;
    shell.classList.toggle("sidebar-collapsed", collapsed);
    const btn = $("btnToggleSidebar");
    if (btn) {
      const label = collapsed ? "Expand sidebar" : "Collapse sidebar";
      btn.setAttribute("aria-expanded", String(!collapsed));
      btn.setAttribute("aria-label", label);
      btn.title = `${label} (Ctrl+B)`;
    }
    if (persist) {
      try {
        localStorage.setItem(SIDEBAR_STORAGE_KEY, String(collapsed));
      } catch {
        // Ignore storage failures (private mode or disabled storage).
      }
    }
  }

  function toggleSidebar() {
    const shell = $("appShell");
    if (!shell) return;
    applySidebarCollapsed(!shell.classList.contains("sidebar-collapsed"), true);
  }

  applySidebarCollapsed(readStoredSidebarCollapsed(), false);
  const btnToggleSidebar = $("btnToggleSidebar");
  if (btnToggleSidebar) btnToggleSidebar.addEventListener("click", toggleSidebar);

  // ==================== TOASTS ====================
  function showToast(message, tone = "info") {
    const region = $("toastRegion");
    const el = document.createElement("div");
    el.className = `toast ${tone} entering`;
    el.textContent = message;
    region.appendChild(el);
    requestAnimationFrame(() => {
      el.classList.remove("entering");
    });
    setTimeout(() => {
      el.classList.add("leaving");
      setTimeout(() => el.remove(), 240);
    }, 3400);
  }

  function showInlineBanner(id, message, tone = "error") {
    const el = $(id);
    if (!el) return;
    if (!message) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.className = `inline-banner ${tone}`;
    el.textContent = message;
  }

  // ==================== ACCESSIBLE VERTICAL TABS + HASH SYNC ====================
  const tabButtons = [...document.querySelectorAll('.tab[role="tab"]')];

  function normalizeTabFromHash(rawHash) {
    const h = String(rawHash || "").replace(/^#/, "").trim().toLowerCase();
    if (h === "training/labeling") return "labeling";
    if (["testing", "training", "labeling", "settings"].includes(h)) return h;
    return null;
  }

  function setActiveTab(name, updateHash = true) {
    const allowed = new Set(["testing", "training", "labeling", "settings"]);
    const target = allowed.has(name) ? name : "testing";
    if (state.activeTab === "testing" && target !== "testing" && state.playing) stopPlayback();
    if (state.activeTab === "labeling" && target !== "labeling" && state.labelPlaying) stopLabelPlayback();
    state.activeTab = target;
    const shell = $("appShell");
    if (shell) shell.dataset.view = target;
    for (const btn of tabButtons) {
      let isActive = false;
      if (btn.id === "tab-btn-pipeline") {
        isActive = target === "training";
      } else if (btn.id === "tab-btn-training") {
        isActive = false;
      } else {
        isActive = btn.dataset.tab === target;
      }
      const isParent = btn.id === "tab-btn-training" && (target === "training" || target === "labeling");
      btn.classList.toggle("active", isActive);
      btn.classList.toggle("has-active-child", isParent);
      btn.setAttribute("aria-selected", String(isActive));
      btn.tabIndex = isActive || (btn.id === "tab-btn-training" && target === "labeling") ? 0 : -1;
    }
    document.querySelectorAll(".page").forEach((panel) => {
      const isMatch = panel.id === `panel-${target}`;
      panel.classList.toggle("active", isMatch);
      panel.hidden = !isMatch;
    });
    if (updateHash && location.hash !== `#${target}`) {
      history.replaceState(null, "", `#${target}`);
    }
    if (target === "training") {
      fetchPipelineStatus();
      fetchAgentLog();
    } else if (target === "labeling") {
      refreshLabelMonitor();
    } else if (target === "settings") {
      applySettingsLock();
    }
  }

  tabButtons.forEach((btn, idx) => {
    btn.addEventListener("click", () => setActiveTab(btn.dataset.tab));
    btn.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const forward = e.key === "ArrowDown";
        const nextIdx = (idx + (forward ? 1 : tabButtons.length - 1)) % tabButtons.length;
        tabButtons[nextIdx].focus();
        setActiveTab(tabButtons[nextIdx].dataset.tab);
      } else if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        const target = e.key === "Home" ? tabButtons[0] : tabButtons[tabButtons.length - 1];
        target.focus();
        setActiveTab(target.dataset.tab);
      }
    });
  });

  window.addEventListener("hashchange", () => {
    const target = normalizeTabFromHash(location.hash);
    if (target) setActiveTab(target, false);
  });

  // ==================== SETTINGS CATEGORY NAVIGATION ====================
  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function setActivePrefNav(targetId) {
    document.querySelectorAll(".settings-nav-item[data-pref-target]").forEach((item) => {
      const isActive = item.dataset.prefTarget === targetId;
      item.classList.toggle("active", isActive);
      if (isActive) item.setAttribute("aria-current", "true");
      else item.removeAttribute("aria-current");
    });
  }

  function scrollPaneToElement(pane, target, offset = 0, smooth = true) {
    if (!pane || !target) return;
    const top = target.getBoundingClientRect().top - pane.getBoundingClientRect().top + pane.scrollTop - offset;
    pane.scrollTo({ top: Math.max(0, top), behavior: smooth && !prefersReducedMotion() ? "smooth" : "auto" });
  }

  function scrollSettingsTo(targetId, smooth = true) {
    const pane = document.querySelector(".settings-detail");
    scrollPaneToElement(pane, $(targetId), 10, smooth);
  }

  document.querySelectorAll(".settings-nav-item[data-pref-target]").forEach((item) => {
    item.addEventListener("click", () => {
      setActivePrefNav(item.dataset.prefTarget);
      scrollSettingsTo(item.dataset.prefTarget, true);
    });
  });

  const settingsDetailPane = document.querySelector(".settings-detail");
  if (settingsDetailPane) {
    const prefIds = ["pref-models", "pref-bridge", "pref-tracker", "pref-bundle", "pref-env"];
    let scrollTicking = false;
    settingsDetailPane.addEventListener("scroll", () => {
      if (scrollTicking) return;
      scrollTicking = true;
      requestAnimationFrame(() => {
        scrollTicking = false;
        if (state.activeTab !== "settings") return;
        if (settingsDetailPane.scrollTop + settingsDetailPane.clientHeight >= settingsDetailPane.scrollHeight - 4) {
          setActivePrefNav("pref-env");
          return;
        }
        const paneTop = settingsDetailPane.getBoundingClientRect().top;
        let current = prefIds[0];
        for (const id of prefIds) {
          const el = $(id);
          if (el && el.getBoundingClientRect().top - paneTop <= 48) current = id;
        }
        setActivePrefNav(current);
      });
    }, { passive: true });
  }

  // ==================== API HELPER ====================
  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Request failed (HTTP ${res.status})`);
    return data;
  }

  // ==================== HEALTH & INDEX ====================
  function syncBundleUI() {
    const loaded = Boolean(state.bundleLoaded);
    const info = state.bundleInfo || null;

    const sidebarState = $("sidebarBundleState");
    if (sidebarState) sidebarState.textContent = loaded ? "Ready" : "Not trained";

    const pill = $("trainedModelPill");
    if (pill) {
      pill.textContent = loaded ? "Trained model ready" : "No trained model";
      pill.className = `badge ${loaded ? "ok" : "neutral"}`;
    }

    const status = $("testBundleStatus");
    if (status) status.textContent = loaded ? "Loaded & verified" : "Not loaded";

    const version = $("testBundleVersion");
    if (version) version.textContent = loaded && info?.bundle_version ? info.bundle_version : "--";

    const file = $("testBundleFile");
    if (file) {
      const path = info?.judging_model_path || info?.pose_model_id || "";
      file.textContent = loaded && path ? String(path) : "--";
      file.title = loaded && path ? String(path) : "";
    }

    const skeleton = $("testBundleSkeleton");
    if (skeleton) skeleton.textContent = loaded && info?.skeleton_id ? info.skeleton_id : "--";

    const gate = $("testingGateActions");
    if (gate) {
      const engine = $("testEngine")?.value || "onnx";
      gate.classList.toggle("hidden", !(engine === "onnx" && !loaded));
    }

    const testBtn = $("btnGoTestingTrained");
    if (testBtn) testBtn.disabled = !loaded;
  }

  async function refreshHealth() {
    try {
      const h = await api("/api/health");
      state.bundleLoaded = Boolean(h.bundle_loaded);
      state.bundleInfo = h.bundle_info || null;
      $("healthDot").className = `status-dot ${h.bundle_loaded ? "ok" : "warn"}`;
      $("healthText").textContent = `Bridge v${h.bridge_version} · ${h.bundle_loaded ? "ONNX ready" : "Bundle unloaded"}`;
      const envState = $("envBundleState");
      if (envState) envState.textContent = state.bundleLoaded ? "Loaded & verified" : "Not loaded";
      syncBundleUI();
      updateWorkflowState();
    } catch {
      state.bundleLoaded = false;
      state.bundleInfo = null;
      $("healthDot").className = "status-dot error";
      $("healthText").textContent = "Server offline";
      syncBundleUI();
    }
  }

  async function refreshIndex() {
    try {
      const data = await api("/api/index");
      state.index = data;
      state.downloadableModels = data.downloadable_models || [];
      renderSplitBanner(data.split_health);
      renderVideos(data.videos || []);
      renderModels(data.models || []);
      syncModelSelectors(data.models || []);
      renderDownloadableModels(state.downloadableModels, data.models || []);
      renderLabels(data.labels || []);
      populateSourceSelect(data.videos || []);
      populateLabelSourceSelect(data.videos || []);
      updateWorkflowState();
      renderLabelBrowser();
    } catch (err) {
      showInlineBanner("splitBanner", `Could not load project index: ${err.message}. Check that the local server is running.`, "error");
      renderVideosError(err.message);
    }
  }

  function renderSplitBanner(health) {
    if (health && health.ok) {
      const sum = health.summary;
      const msg = sum && sum.total_recordings > 0
        ? `Split health OK — ${sum.total_recordings} recordings, ${sum.unique_people} unique people, zero leakage.`
        : "Split health OK — no videos imported yet. Every imported clip requires an anonymous person_id.";
      showInlineBanner("splitBanner", msg, "ok");
    } else {
      showInlineBanner(
        "splitBanner",
        `Split leakage error: ${health?.error || "unknown"}. Run Auto-Assign Splits before training.`,
        "error"
      );
    }
  }

  function renderVideosError(message) {
    const tbody = $("videosTbody");
    tbody.innerHTML = "";
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 7;
    td.className = "empty-cell";
    td.textContent = `Failed to load videos: ${message}`;
    tr.appendChild(td);
    tbody.appendChild(tr);
  }

  function renderVideos(videos) {
    $("videosCount").textContent = String(videos.length);
    const tbody = $("videosTbody");
    tbody.innerHTML = "";
    if (videos.length === 0) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "empty-cell";
      td.textContent = "No local videos imported yet. Add a clip path and anonymous person_id above to get started.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    for (const v of videos) {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td class="mono">${escapeHtml(v.video_id)}</td>
        <td>${escapeHtml(v.filename)}</td>
        <td class="mono">${escapeHtml(v.person_id)}</td>
        <td>${escapeHtml(formatExercise(v.exercise_id))}</td>
        <td><span class="badge neutral">${escapeHtml(v.split)}</span></td>
        <td class="num">${v.width}×${v.height} @ ${Number(v.fps).toFixed(1)}</td>
        <td class="center">${v.dot_table_path ? checkSvg() : emptyDashSvg()}</td>
      `;
      tbody.appendChild(tr);
    }
  }

  function renderModels(models) {
    const wrap = $("modelsList");
    wrap.innerHTML = "";
    if (models.length === 0) {
      wrap.innerHTML = `<p class="empty-inline">No local seeing models registered yet. Download a recommended Apache-2.0 model below or register a local .onnx pose file.</p>`;
      return;
    }
    const activeId = state.index?.active_pose_model_id || "";
    for (const m of models) {
      const row = document.createElement("div");
      row.className = "model-row";
      const badgeClass = m.commercial_ok ? "ok" : "warn";
      const isActive = m.model_id === activeId;
      const activeControl = isActive
        ? `<span class="badge accent">Active</span>`
        : `<button type="button" class="btn btn-secondary btn-sm" data-activate-model="${escapeHtml(m.model_id)}">Use</button>`;
      row.innerHTML = `
        <span class="model-title-row"><strong>${escapeHtml(m.name)}</strong> <span class="badge neutral">${escapeHtml(m.architecture)}</span></span>
        <span class="model-meta">
          <span class="badge ${badgeClass}">${escapeHtml(m.licence)}</span>
          <span class="badge neutral">${escapeHtml(m.status)}</span>
          ${activeControl}
        </span>
      `;
      const useBtn = row.querySelector("[data-activate-model]");
      if (useBtn) {
        useBtn.addEventListener("click", () => {
          if (!state.settingsManualEdit) {
            showToast("Settings are read-only. Unlock Manual Edit to switch models.", "info");
            return;
          }
          activateSeeingModel(useBtn.dataset.activateModel);
        });
      }
      wrap.appendChild(row);
    }
    applySettingsLock();
  }

  function syncModelSelectors(models) {
    const activeId = state.index?.active_pose_model_id || "";
    const fill = (sel, includeEmptyOption) => {
      if (!sel) return;
      sel.innerHTML = "";
      if (models.length === 0) {
        if (includeEmptyOption) {
          const opt = document.createElement("option");
          opt.value = "";
          opt.textContent = "No models installed";
          sel.appendChild(opt);
        }
        sel.disabled = true;
        return;
      }
      sel.disabled = false;
      for (const m of models) {
        const opt = document.createElement("option");
        opt.value = m.model_id;
        opt.textContent = m.name || m.model_id;
        sel.appendChild(opt);
      }
      if (activeId && models.some((m) => m.model_id === activeId)) {
        sel.value = activeId;
      }
    };
    fill($("activeModelSelect"), true);
    fill($("step1ModelSelect"), false);
    applyTrainingManualLock();
    applySettingsLock();
  }

  function renderDownloadableModels(catalog, installedModels) {
    const wrap = $("downloadableModelsList");
    if (!wrap) return;
    wrap.innerHTML = "";
    if (!catalog || catalog.length === 0) {
      wrap.innerHTML = `<p class="empty-inline">No downloadable seeing models listed by the local server.</p>`;
      return;
    }
    const installedIds = new Set(installedModels.map((m) => m.model_id));
    for (const item of catalog) {
      const row = document.createElement("div");
      row.className = "model-row model-download-row";
      const installed = installedIds.has(item.model_id);
      const thisDownloading = state.downloadingModelId === item.model_id;
      const anotherDownloading = Boolean(state.downloadingModelId) && !thisDownloading;
      const sizeLabel = `${(item.size_bytes / 1_000_000).toFixed(1)} MB`;
      let actionHtml;
      if (installed) {
        actionHtml = `<span class="badge ok">Downloaded</span>`;
      } else if (thisDownloading) {
        actionHtml = `<button type="button" class="btn btn-primary btn-sm" disabled>Downloading...</button>`;
      } else {
        actionHtml = `<button type="button" class="btn btn-primary btn-sm" data-download-model="${escapeHtml(item.model_id)}"${anotherDownloading ? " disabled" : ""}>Download</button>`;
      }
      row.innerHTML = `
        <div class="model-download-copy">
          <div class="model-title-row">
            <strong>${escapeHtml(item.name)}</strong>
            <span class="badge ok">Apache-2.0</span>
            <span class="badge neutral mono">${escapeHtml(sizeLabel)}</span>
          </div>
          <p class="model-desc">${escapeHtml(item.description)}</p>
        </div>
        <div class="model-download-action">${actionHtml}</div>
      `;
      const dlBtn = row.querySelector("[data-download-model]");
      if (dlBtn) {
        dlBtn.addEventListener("click", () => downloadSeeingModel(dlBtn.dataset.downloadModel));
      }
      wrap.appendChild(row);
    }
    applySettingsLock();
  }

  async function activateSeeingModel(modelId) {
    if (!modelId) return;
    try {
      await api("/api/models/active", {
        method: "PUT",
        body: JSON.stringify({ model_id: modelId }),
      });
      showToast("Active seeing model updated.", "ok");
      await refreshIndex();
    } catch (err) {
      showToast(`Could not switch seeing model: ${err.message}`, "error");
      syncModelSelectors(state.index?.models || []);
    }
  }

  async function downloadSeeingModel(modelId) {
    if (!state.settingsManualEdit) {
      showToast("Settings are read-only. Unlock Manual Edit to download models.", "info");
      return;
    }
    if (!modelId || state.downloadingModelId) return;
    state.downloadingModelId = modelId;
    const installed = state.index?.models || [];
    renderDownloadableModels(state.downloadableModels, installed);
    const wrap = $("modelDownloadWrap");
    wrap.classList.remove("hidden");
    $("modelDownloadProgress").style.transform = "scaleX(0.05)";
    $("modelDownloadPct").textContent = "0%";
    const spec = state.downloadableModels.find((m) => m.model_id === modelId);
    $("modelDownloadStatus").textContent = `Preparing download for ${spec?.name || modelId}...`;
    try {
      const res = await api("/api/models/download", {
        method: "POST",
        body: JSON.stringify({ model_id: modelId }),
      });
      watchDownloadJob(res.job_id, modelId);
    } catch (err) {
      state.downloadingModelId = null;
      wrap.classList.add("hidden");
      renderDownloadableModels(state.downloadableModels, installed);
      showToast(`Could not start seeing model download: ${err.message}`, "error");
    }
  }

  function watchDownloadJob(jobId, modelId) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/jobs/${encodeURIComponent(jobId)}`);
    const spec = state.downloadableModels.find((m) => m.model_id === modelId);
    const modelLabel = spec?.name || modelId;
    let settled = false;

    setJobButtonsDisabled(true);
    $("jobLogs").textContent = "";
    $("jobProgress").style.transform = "scaleX(0.05)";
    $("jobStatusBadge").className = "badge warn";
    $("jobStatusBadge").textContent = "Running";
    $("modelDownloadProgress").style.transform = "scaleX(0.05)";
    $("modelDownloadPct").textContent = "0%";
    $("modelDownloadStatus").textContent = `Downloading ${modelLabel}...`;

    const finish = (ok, message) => {
      if (settled) return;
      settled = true;
      state.downloadingModelId = null;
      $("modelDownloadWrap").classList.add("hidden");
      setJobButtonsDisabled(false);
      $("jobStatusBadge").className = `badge ${ok ? "ok" : "error"}`;
      $("jobStatusBadge").textContent = ok ? "Succeeded" : "Failed";
      showToast(message, ok ? "ok" : "error");
      renderDownloadableModels(state.downloadableModels, state.index?.models || []);
      refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
      ws.close();
    };

    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      const pct = Math.max(0.05, Math.min(1, data.progress || 0));
      $("jobProgress").style.transform = `scaleX(${pct})`;
      $("modelDownloadProgress").style.transform = `scaleX(${pct})`;
      $("modelDownloadPct").textContent = `${Math.round(pct * 100)}%`;
      if (data.line) {
        $("jobLogs").textContent += `${data.line}\n`;
        $("jobLogs").scrollTop = $("jobLogs").scrollHeight;
        $("modelDownloadStatus").textContent = data.line;
      }
      if (data.status === "succeeded") {
        $("modelDownloadProgress").style.transform = "scaleX(1)";
        $("modelDownloadPct").textContent = "100%";
        finish(true, `${modelLabel} downloaded, verified, and ready to use.`);
      } else if (data.status === "failed") {
        finish(false, "Seeing model download failed — check Activity Log.");
      }
    };
    ws.onerror = () => {
      finish(false, "Lost connection while downloading seeing model.");
    };
    ws.onclose = () => {
      if (!settled) finish(false, "Download stream closed before completion.");
    };
  }

  function renderLabels(labels) {
    $("labelsCount").textContent = String(labels.length);
    const wrap = $("savedLabels");
    wrap.innerHTML = "";
    if (labels.length === 0) {
      wrap.innerHTML = `<p class="empty-inline">No rep labels saved yet.</p>`;
      return;
    }
    for (const l of labels.slice().reverse()) {
      const row = document.createElement("div");
      row.className = "label-row";
      const qLabel = l.quality === "good" ? "Good" : "Needs Work";
      const faults = (l.fault_joints || []).length ? ` · ${l.fault_joints.join(", ")}` : "";
      row.innerHTML = `
        <div class="label-meta">
          <strong>${escapeHtml(formatExercise(l.exercise_id))} · ${qLabel}</strong>
          <span class="mono">${(l.start_ms / 1000).toFixed(1)}s–${(l.end_ms / 1000).toFixed(1)}s${escapeHtml(faults)}</span>
        </div>
      `;
      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "icon-btn";
      delBtn.setAttribute("aria-label", `Delete label ${l.label_id}`);
      delBtn.disabled = !state.labelManualOverride;
      delBtn.innerHTML = trashSvg();
      delBtn.addEventListener("click", async () => {
        if (!state.labelManualOverride) return;
        try {
          await api(`/api/labels/${encodeURIComponent(l.label_id)}`, { method: "DELETE" });
          showToast("Rep label deleted.", "ok");
          await refreshIndex();
        } catch (err) {
          showToast(err.message, "error");
        }
      });
      row.appendChild(delBtn);
      wrap.appendChild(row);
    }
  }

  function syncLabelControls() {
    const sel = $("labelSourceSelect");
    const hasClip = Boolean(sel && sel.value);
    const canEdit = hasClip && state.labelManualOverride;
    $("btnSaveLabel").disabled = !canEdit;
    $("btnLabelTogglePlay").disabled = !canEdit;
    $("labelScrubber").disabled = !canEdit;
    document.querySelectorAll("#savedLabels .icon-btn").forEach((btn) => {
      btn.disabled = !state.labelManualOverride;
    });
    if (hasClip && state.labelManualOverride) {
      showInlineBanner("labelError", "");
    }
  }

  function populateSourceSelect(videos) {
    const sel = $("sourceSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    if (videos.length === 0) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "No imported videos yet";
      sel.appendChild(emptyOpt);
    } else {
      for (const v of videos) {
        const opt = document.createElement("option");
        opt.value = `video:${v.video_id}`;
        const suffix = v.dot_table_path ? "" : " — dots pending";
        opt.textContent = `${v.filename} (${v.person_id})${suffix}`;
        sel.appendChild(opt);
      }
    }
    const camOpt = document.createElement("option");
    camOpt.value = "webcam";
    camOpt.textContent = "Local Webcam (preview)";
    sel.appendChild(camOpt);

    if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
    syncLabelControls();
  }

  function populateLabelSourceSelect(videos) {
    const sel = $("labelSourceSelect");
    const prev = sel.value;
    sel.innerHTML = "";
    if (videos.length === 0) {
      const opt = document.createElement("option");
      opt.value = "";
      opt.textContent = "No imported videos yet";
      sel.appendChild(opt);
      sel.disabled = true;
    } else {
      sel.disabled = false;
      for (const v of videos) {
        const opt = document.createElement("option");
        opt.value = v.video_id;
        const suffix = v.dot_table_path ? "" : " — dots pending";
        opt.textContent = `${v.filename} (${v.person_id})${suffix}`;
        sel.appendChild(opt);
      }
      if ([...sel.options].some((o) => o.value === prev)) sel.value = prev;
    }
    const nextId = sel.value;
    if (nextId !== state.labelCurrentVideoId) {
      loadLabelClip(nextId);
    } else if (state.labelManualOverride && nextId && !$("labelVideo").getAttribute("src")) {
      loadLabelClip(nextId);
    } else {
      const current = videos.find((v) => v.video_id === nextId);
      if (state.labelManualOverride && current?.dot_table_path && !state.labelDotTable) loadLabelDots(nextId);
      syncLabelControls();
    }
  }

  $("labelSourceSelect").addEventListener("change", () => {
    loadLabelClip($("labelSourceSelect").value);
  });

  $("sourceSelect").addEventListener("change", () => {
    if (state.playing) stopPlayback();
    syncLabelControls();
  });

  async function refreshBenchmark() {
    const tbody = $("benchmarkTbody");
    tbody.innerHTML = `<tr class="skeleton-row"><td colspan="6"><span class="skeleton-line"></span></td></tr>`;
    try {
      const report = await api("/api/benchmark");
      const rows = report.results || [];
      state.benchmarkRows = rows;
      tbody.innerHTML = "";
      if (rows.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No benchmark results recorded yet.</td></tr>`;
        updateWorkflowState();
        return;
      }
      const bestPhase = Math.max(...rows.map((r) => r.phase_accuracy || 0));
      const bestQual = Math.max(...rows.map((r) => r.quality_f1 || 0));
      for (const row of rows) {
        const tr = document.createElement("tr");
        const phaseCls = row.phase_accuracy === bestPhase && bestPhase > 0 ? "num best-val" : "num";
        const qualCls = row.quality_f1 === bestQual && bestQual > 0 ? "num best-val" : "num";
        tr.innerHTML = `
          <td>${escapeHtml(formatModelName(row.model))}</td>
          <td class="num">${row.label_budget > 0 ? `${Math.round(row.label_budget * 100)}%` : "Rule"}</td>
          <td class="${phaseCls}">${(row.phase_accuracy * 100).toFixed(1)}%</td>
          <td class="num">${Number(row.rep_count_mae).toFixed(2)}</td>
          <td class="${qualCls}">${(row.quality_f1 * 100).toFixed(1)}%</td>
          <td class="num">${(row.fault_f1 * 100).toFixed(1)}%</td>
        `;
        tbody.appendChild(tr);
      }
    } catch {
      state.benchmarkRows = [];
      tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No comparison results yet. Complete Step 5 above to train and compare models.</td></tr>`;
    }
    updateWorkflowState();
  }

  // ==================== GUIDED TRAINING WORKFLOW ====================
  function setStepCollapsed(stepNum, collapsed) {
    const card = $(`wf-step-${stepNum}`);
    if (!card) return;
    card.classList.toggle("is-collapsed", collapsed);
    const toggle = card.querySelector(".step-toggle");
    if (toggle) toggle.setAttribute("aria-expanded", String(!collapsed));
    const body = $(`wf-step-${stepNum}-body`);
    if (body) body.hidden = collapsed;
  }

  function setStepVisual(stepNum, isDone, currentStep, subText) {
    const card = $(`wf-step-${stepNum}`);
    const badge = $(`wfStep${stepNum}Badge`);
    const dot = $(`stepperDot${stepNum}`);
    const sub = $(`stepperSub${stepNum}`);
    const item = document.querySelector(`.stepper-item[data-jump-step="${stepNum}"]`);
    const isCurrent = !isDone && currentStep === stepNum;

    if (card) {
      card.classList.toggle("is-done", isDone);
      card.classList.toggle("is-current", isCurrent);
    }
    if (badge) {
      if (isDone) {
        badge.className = "badge ok";
        badge.textContent = "Done";
      } else if (isCurrent) {
        badge.className = "badge warn";
        badge.textContent = "Current step";
      } else {
        badge.className = "badge neutral";
        badge.textContent = "Up next";
      }
    }
    if (item) {
      item.classList.toggle("is-done", isDone);
      item.classList.toggle("is-current", isCurrent);
    }
    if (dot) {
      if (isDone) {
        dot.innerHTML = checkSvg();
      } else {
        dot.textContent = String(stepNum);
      }
    }
    if (sub && subText != null) {
      sub.textContent = subText;
    }

    const summary = $(`wfStep${stepNum}Summary`);
    if (summary) summary.textContent = subText || "";

    const prevDone = state.stepWasDone[stepNum];
    if (isDone && prevDone !== true) {
      delete state.stepManualState[stepNum];
      setStepCollapsed(stepNum, true);
    } else if (!isDone && prevDone === true) {
      delete state.stepManualState[stepNum];
      setStepCollapsed(stepNum, false);
    } else if (state.stepManualState[stepNum]) {
      setStepCollapsed(stepNum, state.stepManualState[stepNum] === "collapsed");
    } else {
      setStepCollapsed(stepNum, isDone);
    }
    state.stepWasDone[stepNum] = isDone;
  }

  function updateWorkflowState() {
    const idx = state.index;
    const videos = idx?.videos || [];
    const labels = idx?.labels || [];
    const models = idx?.models || [];
    const activeModel = idx?.active_pose_model_id
      ? models.find((m) => m.model_id === idx.active_pose_model_id && m.local_path)
      : null;

    const uniquePeople = new Set(videos.map((v) => v.person_id)).size;
    const extractedCount = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const hasTrain = videos.some((v) => v.split === "train");
    const hasTest = videos.some((v) => v.split === "test");
    const splitReady = Boolean(idx?.split_health?.ok && hasTrain && hasTest);

    const step1Done = Boolean(activeModel);
    const step2Done = videos.length > 0;
    const step3Done = videos.length > 0 && extractedCount === videos.length;
    const step4Done = labels.length > 0 && splitReady;
    const step5Done = Boolean(state.bundleLoaded || state.benchmarkRows.length > 0);

    const statuses = [step1Done, step2Done, step3Done, step4Done, step5Done];
    const doneCount = statuses.filter(Boolean).length;
    const firstOpen = statuses.indexOf(false);
    const currentStep = firstOpen === -1 ? null : firstOpen + 1;

    const pSteps = Array.isArray(state.pipelineStatus?.steps) ? state.pipelineStatus.steps : [];
    const pDone = pSteps.filter((s) => s.done).length;

    const pill = $("workflowProgressPill");
    if (pill) {
      if (pSteps.length > 0) {
        pill.textContent = `${pDone} of ${pSteps.length} agent steps done`;
        pill.classList.toggle("live", pDone === pSteps.length);
      } else {
        pill.textContent = `${doneCount} of 5 manual steps done`;
        pill.classList.toggle("live", doneCount === 5);
      }
    }

    const videoCountEl = $("sidebarVideoCount");
    const labelCountEl = $("sidebarLabelCount");
    const modelNameEl = $("sidebarModelName");
    const trainingBadgeEl = $("sidebarTrainingBadge");
    const labelBadgeEl = $("sidebarLabelBadge");
    if (videoCountEl) videoCountEl.textContent = String(videos.length);
    if (labelCountEl) labelCountEl.textContent = String(labels.length);
    if (modelNameEl) {
      modelNameEl.textContent = activeModel ? activeModel.model_id : "None";
      modelNameEl.title = activeModel ? (activeModel.name || activeModel.model_id) : "No seeing model registered";
    }
    if (trainingBadgeEl) trainingBadgeEl.textContent = pSteps.length > 0 ? `${pDone}/${pSteps.length}` : `${doneCount}/5`;
    if (labelBadgeEl) labelBadgeEl.textContent = String(labels.length);

    setStepVisual(1, step1Done, currentStep, step1Done ? activeModel.model_id : "Not registered");
    setStepVisual(
      2,
      step2Done,
      currentStep,
      videos.length === 0 ? "0 videos" : `${videos.length} video${videos.length === 1 ? "" : "s"} · ${uniquePeople} ${uniquePeople === 1 ? "person" : "people"}`
    );
    setStepVisual(3, step3Done, currentStep, `${extractedCount} of ${videos.length} done`);
    setStepVisual(
      4,
      step4Done,
      currentStep,
      `${labels.length} label${labels.length === 1 ? "" : "s"}${splitReady ? " · splits ready" : ""}`
    );
    setStepVisual(
      5,
      step5Done,
      currentStep,
      step5Done ? "Bundle exported" : "Waiting"
    );

    // Step 1 copy & button
    const s1Copy = $("wfStep1Copy");
    const s1Btn = $("btnGoSettingsModel");
    if (s1Copy && s1Btn) {
      if (step1Done) {
        s1Copy.textContent = `Active seeing model: ${activeModel.name} (${activeModel.skeleton_id}).`;
        s1Btn.textContent = "Download / Manage Models";
        s1Btn.className = "btn btn-secondary btn-sm";
      } else {
        s1Copy.textContent = "No seeing model yet. Download a recommended Apache-2.0 model or register a local .onnx file in Settings.";
        s1Btn.textContent = "Download or Register Model";
        s1Btn.className = "btn btn-primary btn-sm";
      }
    }
    const step1Picker = $("step1ModelPicker");
    if (step1Picker) step1Picker.classList.toggle("hidden", models.length <= 1);

    // Step 2 helper tip when only 1 person is imported
    const s2Tip = $("wfStep2Tip");
    if (s2Tip) {
      if (videos.length > 0 && uniquePeople < 2) {
        s2Tip.textContent = "Tip: You have clips from only 1 person so far. Import clips from at least 2 different people so Step 4 can hold out an unseen test person.";
        s2Tip.classList.remove("hidden");
      } else {
        s2Tip.classList.add("hidden");
      }
    }

    // Step 3 copy & button
    const s3Copy = $("wfStep3Copy");
    const btnExtract = $("btnExtractAll");
    if (s3Copy && btnExtract) {
      btnExtract.disabled = state.jobRunning || !step1Done || !step2Done || !state.trainingManualOverride;
      if (!step1Done && !step2Done) {
        s3Copy.textContent = "Complete Steps 1 and 2 first.";
      } else if (!step1Done) {
        s3Copy.textContent = "Register a local seeing model in Step 1 first.";
      } else if (!step2Done) {
        s3Copy.textContent = "Import at least one local video in Step 2 first.";
      } else if (step3Done) {
        s3Copy.textContent = `All ${videos.length} video${videos.length === 1 ? "" : "s"} have extracted body dots. Re-run anytime after importing more clips.`;
      } else {
        const pending = videos.length - extractedCount;
        s3Copy.textContent = `Ready to extract body dots for ${pending} pending video${pending === 1 ? "" : "s"}.`;
      }
    }

    // Step 4 copy & button
    const s4Labels = $("wfStep4LabelsCopy");
    const s4Split = $("wfStep4SplitCopy");
    const btnSplit = $("btnAutoSplit");
    if (s4Labels) {
      s4Labels.textContent =
        labels.length === 0
          ? "No rep labels saved yet. Open Labeling after Step 3 to mark sample reps."
          : `${labels.length} rep label${labels.length === 1 ? "" : "s"} saved locally.`;
    }
    if (s4Split) {
      if (!step2Done) {
        s4Split.textContent = "Import videos in Step 2 first.";
      } else if (splitReady) {
        s4Split.textContent = `Train and test groups are separated across ${uniquePeople} unique people.`;
      } else if (uniquePeople < 2) {
        s4Split.textContent = "Need at least 2 different people before training and test sets can be separated.";
      } else {
        s4Split.textContent = "Click Auto-Assign Splits to separate people into train, validation, and test groups.";
      }
    }
    if (btnSplit) btnSplit.disabled = !step2Done || !state.trainingManualOverride;

    // Step 5 copy & button
    const s5Copy = $("wfStep5Copy");
    const btnTrain = $("btnRunTrain");
    const btnTestTrained = $("btnGoTestingTrained");
    if (btnTestTrained) {
      btnTestTrained.disabled = !state.bundleLoaded;
    }
    if (s5Copy && btnTrain) {
      const canTrain = step1Done && extractedCount > 0 && step4Done;
      btnTrain.disabled = state.jobRunning || !canTrain || !state.trainingManualOverride;
      if (!step1Done) {
        s5Copy.textContent = "Register a seeing model in Step 1 before training.";
      } else if (extractedCount === 0) {
        s5Copy.textContent = "Extract body dots in Step 3 before training.";
      } else if (labels.length === 0) {
        s5Copy.textContent = "Save at least one rep label in Step 4 before training.";
      } else if (!splitReady) {
        s5Copy.textContent = "Separate people into train and test groups in Step 4 first.";
      } else {
        s5Copy.textContent = `Ready to train on ${labels.length} labeled rep${labels.length === 1 ? "" : "s"} across ${uniquePeople} people.`;
      }
    }

    applyTrainingManualLock();
  }

  // ==================== JOBS & WEBSOCKET LOGS ====================
  function setJobButtonsDisabled(disabled) {
    state.jobRunning = disabled;
    if (disabled) {
      $("btnExtractAll").disabled = true;
      $("btnRunTrain").disabled = true;
    } else {
      updateWorkflowState();
    }
  }

  function watchJob(jobId) {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/jobs/${encodeURIComponent(jobId)}`);
    setJobButtonsDisabled(true);
    $("jobLogs").textContent = "";
    $("jobProgress").style.transform = "scaleX(0.05)";
    $("jobStatusBadge").className = "badge warn";
    $("jobStatusBadge").textContent = "Running";

    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      const pct = Math.max(0.05, Math.min(1, data.progress || 0));
      $("jobProgress").style.transform = `scaleX(${pct})`;
      if (data.line) {
        $("jobLogs").textContent += `${data.line}\n`;
        $("jobLogs").scrollTop = $("jobLogs").scrollHeight;
      }
      if (data.status === "succeeded" || data.status === "failed") {
        setJobButtonsDisabled(false);
        $("jobStatusBadge").className = `badge ${data.status === "succeeded" ? "ok" : "error"}`;
        $("jobStatusBadge").textContent = data.status === "succeeded" ? "Succeeded" : "Failed";
        showToast(
          data.status === "succeeded" ? "Background job completed." : "Background job failed — check logs.",
          data.status === "succeeded" ? "ok" : "error"
        );
        refreshIndex();
        refreshBenchmark();
        refreshHealth();
        fetchPipelineStatus();
        fetchAgentLog();
        ws.close();
      }
    };
    ws.onerror = () => {
      setJobButtonsDisabled(false);
      $("jobStatusBadge").className = "badge error";
      $("jobStatusBadge").textContent = "Disconnected";
      showToast("Lost connection to job log stream.", "error");
    };
  }

  // ==================== TRAINING ACTIONS ====================
  $("btnGoSettingsModel").addEventListener("click", () => {
    setActiveTab("settings");
    setActivePrefNav("pref-models");
    requestAnimationFrame(() => {
      const target = $("regModelId");
      if (target) target.focus({ preventScroll: true });
      scrollSettingsTo("pref-models", false);
    });
  });

  $("btnGoLabeling").addEventListener("click", () => {
    setActiveTab("labeling");
  });

  $("btnSwitchToLabeling").addEventListener("click", () => {
    setActiveTab("labeling");
  });

  $("btnSwitchToPipeline").addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnGoTestingTrained").addEventListener("click", () => {
    if (!state.bundleLoaded) return;
    $("testEngine").value = "onnx";
    $("activeEngineTag").textContent = engineTagLabel("onnx");
    syncBundleUI();
    setActiveTab("testing");
  });

  $("btnTestingGoTraining").addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnInspectorGoTraining").addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnLabelGoPipeline").addEventListener("click", () => {
    setActiveTab("training");
  });

  document.querySelectorAll(".step-toggle[data-step-toggle]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const stepNum = btn.dataset.stepToggle;
      const card = $(`wf-step-${stepNum}`);
      if (!card) return;
      const willCollapse = !card.classList.contains("is-collapsed");
      state.stepManualState[stepNum] = willCollapse ? "collapsed" : "expanded";
      setStepCollapsed(stepNum, willCollapse);
    });
  });

  document.querySelectorAll(".stepper-item[data-jump-step]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const stepNum = btn.dataset.jumpStep;
      const card = $(`wf-step-${stepNum}`);
      const pane = document.querySelector(".workflow-pane");
      if (!card || !pane) return;
      if (card.classList.contains("is-collapsed")) {
        state.stepManualState[stepNum] = "expanded";
        setStepCollapsed(stepNum, false);
      }
      scrollPaneToElement(pane, card, 0, true);
    });
  });

  $("importForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.trainingManualOverride || state.importSubmitting) {
      if (!state.trainingManualOverride) showToast(MANAGED_LOCK_TOOLTIP, "info");
      return;
    }
    showInlineBanner("importError", "");
    const btn = $("btnImportVideo");
    state.importSubmitting = true;
    btn.disabled = true;
    try {
      await api("/api/videos/import", {
        method: "POST",
        body: JSON.stringify({
          path: $("importPath").value.trim(),
          person_id: $("importPerson").value.trim(),
          exercise_id: $("importExercise").value,
        }),
      });
      $("importPath").value = "";
      showToast("Local video imported.", "ok");
      await refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
    } catch (err) {
      showInlineBanner("importError", `${err.message}. Check that the file exists on this host and is readable by ffmpeg.`, "error");
    } finally {
      state.importSubmitting = false;
      applyTrainingManualLock();
    }
  });

  $("registerModelForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.settingsManualEdit || state.registerSubmitting) return;
    showInlineBanner("modelError", "");
    state.registerSubmitting = true;
    applySettingsLock();
    try {
      await api("/api/models/register", {
        method: "POST",
        body: JSON.stringify({
          model_id: $("regModelId").value.trim(),
          name: $("regModelId").value.trim(),
          local_path: $("regModelPath").value.trim(),
          skeleton_id: "coco17",
          licence: "Apache-2.0 (user supplied)",
          commercial_ok: true,
        }),
      });
      $("regModelId").value = "";
      $("regModelPath").value = "";
      showToast("Local ONNX model registered with SHA-256 checksum.", "ok");
      await refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
    } catch (err) {
      showInlineBanner("modelError", `${err.message}. Confirm the .onnx path exists locally.`, "error");
    } finally {
      state.registerSubmitting = false;
      applySettingsLock();
    }
  });

  $("activeModelSelect").addEventListener("change", (e) => {
    if (!state.settingsManualEdit) {
      applySettingsLock();
      return;
    }
    activateSeeingModel(e.target.value);
  });

  $("step1ModelSelect").addEventListener("change", (e) => {
    if (!state.trainingManualOverride) {
      e.target.value = state.index?.active_pose_model_id || "";
      applyTrainingManualLock();
      return;
    }
    activateSeeingModel(e.target.value);
  });

  $("btnAutoSplit").addEventListener("click", async () => {
    if (!state.trainingManualOverride) {
      showToast(MANAGED_LOCK_TOOLTIP, "info");
      return;
    }
    try {
      await api("/api/splits/auto", { method: "POST", body: JSON.stringify({}) });
      showToast("Person-level splits assigned with zero leakage.", "ok");
      await refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btnExtractAll").addEventListener("click", async () => {
    if (!state.trainingManualOverride) {
      showToast(MANAGED_LOCK_TOOLTIP, "info");
      return;
    }
    try {
      const res = await api("/api/jobs/extract", { method: "POST", body: JSON.stringify({}) });
      watchJob(res.job_id);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btnRunTrain").addEventListener("click", async () => {
    if (!state.trainingManualOverride) {
      showToast(MANAGED_LOCK_TOOLTIP, "info");
      return;
    }
    try {
      const res = await api("/api/jobs/train", { method: "POST", body: JSON.stringify({}) });
      watchJob(res.job_id);
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btnVerifyBundle").addEventListener("click", async () => {
    if (!state.settingsManualEdit) return;
    $("bundleStatus").textContent = "Verifying bundle checksums and ONNX smoke inference...";
    try {
      const r = await api("/api/bundle/verify");
      $("bundleStatus").textContent = JSON.stringify(r, null, 2);
      showToast("Bundle checksums and smoke inference verified.", "ok");
    } catch (err) {
      $("bundleStatus").textContent = `Verification failed: ${err.message}`;
      showToast("Bundle verification failed.", "error");
    }
  });

  async function reloadBundle() {
    try {
      const r = await api("/api/bundle/load", { method: "POST" });
      const bundleStatus = $("bundleStatus");
      if (bundleStatus) bundleStatus.textContent = JSON.stringify(r, null, 2);
      showInlineBanner("stageError", "");
      showToast("ONNX bundle reloaded.", "ok");
      await refreshHealth();
    } catch (err) {
      const bundleStatus = $("bundleStatus");
      if (bundleStatus) bundleStatus.textContent = `Reload failed: ${err.message}`;
      showToast(err.message, "error");
    }
  }

  $("btnReloadBundle").addEventListener("click", () => {
    if (state.settingsManualEdit) reloadBundle();
  });
  $("btnTestingReloadBundle").addEventListener("click", reloadBundle);
  $("btnInspectorReloadBundle").addEventListener("click", reloadBundle);

  $("btnRetryBenchmark").addEventListener("click", refreshBenchmark);

  // ==================== SETTINGS ====================
  function setSettingsDirty(dirty) {
    state.settingsDirty = dirty;
    const badge = $("settingsDirtyBadge");
    badge.className = `badge ${dirty ? "warn" : "neutral"}`;
    badge.textContent = dirty ? "Unsaved changes" : "Saved";
    const dot = $("sidebarSettingsDot");
    if (dot) dot.classList.toggle("hidden", !dirty);
  }

  function populateSettingsForm(settings, runtime) {
    state.settings = settings;
    const b = settings.bridge;
    const w = b.window;
    const tr = settings.tracker;

    const fmt2 = (v) => Number(Number(v).toFixed(2));
    $("setWindowMs").value = w.duration_ms;
    $("setNumSteps").value = w.num_steps;
    $("setSampleHz").value = fmt2(w.sample_rate_hz);
    $("setStrideMs").value = w.step_stride_ms;
    $("setMinKpScore").value = fmt2(b.min_keypoint_score);
    $("setMinCoreVis").value = fmt2(b.min_core_visibility_fraction);
    $("setEdgeMargin").value = (b.edge_margin_ratio * 100).toFixed(1);
    $("setMaxTiltDeg").value = Math.round((b.max_camera_tilt_rad * 180) / Math.PI);
    $("setMaxJump").value = fmt2(b.max_step_jump_norm);
    $("setMinScalePx").value = fmt2(b.min_scale_px);
    $("setScaleFloorPx").value = fmt2(b.scale_floor_px);

    $("setRedetectInterval").value = tr.re_detect_interval;
    $("setMinDetScore").value = fmt2(tr.min_detection_score);
    $("setCropPad").value = Math.round(tr.crop_pad_ratio * 100);
    $("setMaxMissed").value = tr.max_missed_frames;

    $("setEpochs").value = settings.default_train_epochs;
    $("setDefaultEngine").value = settings.default_judging_engine;
    $("setTrainRatio").value = fmt2(settings.split_train_ratio);
    $("setValRatio").value = fmt2(settings.split_val_ratio);
    $("setSplitSeed").value = settings.split_seed;
    $("setBundleDir").value = settings.bundle_dir;
    if ($("setConsensusMinVotes")) $("setConsensusMinVotes").value = settings.consensus_min_votes ?? 2;
    if ($("setLabelLeaseSecs")) $("setLabelLeaseSecs").value = settings.label_lease_secs ?? 300;

    if (runtime) {
      $("envBridgeVer").textContent = `v${runtime.bridge_version}`;
      $("envDataDir").textContent = runtime.data_dir;
      $("envBundleState").textContent = runtime.bundle_loaded ? "Loaded & verified" : "Not loaded";
    }
    if (!state.playing) {
      $("testEngine").value = settings.default_judging_engine === "baseline" ? "baseline" : "onnx";
      $("activeEngineTag").textContent = engineTagLabel($("testEngine").value);
      syncBundleUI();
    }
    setSettingsDirty(false);
    applySettingsLock();
  }

  function collectSettingsPayload() {
    const base = state.settings;
    return {
      ...base,
      bridge: {
        ...base.bridge,
        window: {
          duration_ms: Math.round(Number($("setWindowMs").value)),
          num_steps: Math.round(Number($("setNumSteps").value)),
          sample_rate_hz: Number($("setSampleHz").value),
          step_stride_ms: Math.round(Number($("setStrideMs").value)),
        },
        min_keypoint_score: Number($("setMinKpScore").value),
        min_core_visibility_fraction: Number($("setMinCoreVis").value),
        edge_margin_ratio: Number($("setEdgeMargin").value) / 100,
        max_camera_tilt_rad: (Number($("setMaxTiltDeg").value) * Math.PI) / 180,
        max_step_jump_norm: Number($("setMaxJump").value),
        min_scale_px: Number($("setMinScalePx").value),
        scale_floor_px: Number($("setScaleFloorPx").value),
      },
      tracker: {
        ...base.tracker,
        re_detect_interval: Math.round(Number($("setRedetectInterval").value)),
        min_detection_score: Number($("setMinDetScore").value),
        crop_pad_ratio: Number($("setCropPad").value) / 100,
        max_missed_frames: Math.round(Number($("setMaxMissed").value)),
      },
      default_train_epochs: Math.round(Number($("setEpochs").value)),
      default_judging_engine: $("setDefaultEngine").value,
      split_train_ratio: Number($("setTrainRatio").value),
      split_val_ratio: Number($("setValRatio").value),
      split_seed: Math.round(Number($("setSplitSeed").value)),
      bundle_dir: $("setBundleDir").value.trim(),
      consensus_min_votes: Math.round(Number($("setConsensusMinVotes")?.value ?? base.consensus_min_votes ?? 2)),
      label_lease_secs: Math.round(Number($("setLabelLeaseSecs")?.value ?? base.label_lease_secs ?? 300)),
    };
  }

  async function loadSettings() {
    try {
      const data = await api("/api/settings");
      populateSettingsForm(data.settings, data.runtime);
      showInlineBanner("settingsBanner", "");
    } catch (err) {
      showInlineBanner("settingsBanner", `Could not load settings: ${err.message}`, "error");
    }
  }

  $("settingsForm").addEventListener("input", () => {
    if (state.settingsManualEdit) setSettingsDirty(true);
  });
  $("settingsForm").addEventListener("change", () => {
    if (state.settingsManualEdit) setSettingsDirty(true);
  });
  $("settingsForm").addEventListener("submit", (e) => {
    e.preventDefault();
    if (state.settingsManualEdit) $("btnSaveSettings").click();
  });

  $("btnSaveSettings").addEventListener("click", async () => {
    if (!state.settingsManualEdit || !state.settings || state.settingsSaving) return;
    showInlineBanner("settingsBanner", "");
    state.settingsSaving = true;
    applySettingsLock();
    try {
      const payload = collectSettingsPayload();
      const res = await api("/api/settings", {
        method: "PUT",
        body: JSON.stringify(payload),
      });
      populateSettingsForm(res.settings, null);
      showInlineBanner("settingsBanner", "Settings saved to local project_index.json.", "ok");
      showToast("Settings saved.", "ok");
      refreshHealth();
      fetchAgentLog();
    } catch (err) {
      showInlineBanner("settingsBanner", `Could not save settings: ${err.message}`, "error");
    } finally {
      state.settingsSaving = false;
      applySettingsLock();
    }
  });

  $("btnResetSettings").addEventListener("click", async () => {
    if (!state.settingsManualEdit) return;
    $("btnResetSettings").disabled = true;
    try {
      const res = await api("/api/settings/reset", { method: "POST" });
      populateSettingsForm(res.settings, null);
      showInlineBanner("settingsBanner", "Settings reset to safe defaults.", "info");
      showToast("Settings reset to defaults.", "ok");
      fetchAgentLog();
    } catch (err) {
      showInlineBanner("settingsBanner", `Reset failed: ${err.message}`, "error");
    } finally {
      applySettingsLock();
    }
  });

  // ==================== TESTING & LABELING ====================
  const BONES_COCO17 = [
    [5, 6], [5, 7], [7, 9], [6, 8], [8, 10],
    [5, 11], [6, 12], [11, 12],
    [11, 13], [13, 15], [12, 14], [14, 16],
  ];

  function drawSkeletonOn(canvas, kps, result) {
    if (!canvas || !Array.isArray(kps)) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const faultSet = new Set((result?.joint_feedback || []).map((f) => f.joint_name));
    ctx.lineWidth = 4;
    ctx.lineCap = "round";
    ctx.strokeStyle = result?.is_not_sure ? "#f8d477" : "#df822c";
    for (const [a, b] of BONES_COCO17) {
      if (kps[a].score > 0.3 && kps[b].score > 0.3) {
        ctx.beginPath();
        ctx.moveTo(kps[a].x, kps[a].y);
        ctx.lineTo(kps[b].x, kps[b].y);
        ctx.stroke();
      }
    }
    const jointNames = [
      "nose", "left_eye", "right_eye", "left_ear", "right_ear",
      "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
      "left_wrist", "right_wrist", "left_hip", "right_hip",
      "left_knee", "right_knee", "left_ankle", "right_ankle",
    ];
    kps.forEach((kp, i) => {
      if (kp.score <= 0.3) return;
      ctx.beginPath();
      ctx.arc(kp.x, kp.y, faultSet.has(jointNames[i]) ? 8 : 5, 0, Math.PI * 2);
      ctx.fillStyle = faultSet.has(jointNames[i]) ? "#f87171" : "#f2ede6";
      ctx.fill();
    });
  }

  function drawSkeleton(kps, result) {
    drawSkeletonOn($("overlayCanvas"), kps, result);
  }

  function updatePhaseRail(phaseKey) {
    document.querySelectorAll(".phase-step").forEach((el) => {
      el.classList.toggle("active", el.dataset.phase === phaseKey);
    });
  }

  function updateAngles(angles) {
    const fmt = (v) => (typeof v === "number" && Number.isFinite(v) ? `${Math.round(v)}°` : "--");
    $("angLKnee").textContent = fmt(angles?.left_knee_deg);
    $("angRKnee").textContent = fmt(angles?.right_knee_deg);
    $("angLHip").textContent = fmt(angles?.left_hip_deg);
    $("angRHip").textContent = fmt(angles?.right_hip_deg);
    $("angTorso").textContent = fmt(angles?.torso_tilt_deg);
  }

  function updateResultUI(r) {
    state.lastResult = r;
    const banner = $("notSureBanner");
    if (r.is_not_sure) {
      banner.classList.add("visible");
      $("notSureReasons").textContent = (r.not_sure_reasons || []).join(", ").replaceAll("_", " ");
      $("statScore").textContent = "--";
      $("qualityMeter").style.transform = "scaleX(0)";
      $("statPhase").textContent = "Not sure";
      updatePhaseRail("");
    } else {
      banner.classList.remove("visible");
      $("statPhase").textContent = r.phase_label || r.phase || "Rest";
      updatePhaseRail(r.phase || "rest");
      if (r.quality_score != null) {
        const clamped = Math.max(0, Math.min(1, r.quality_score));
        $("statScore").textContent = `${Math.round(clamped * 100)}%`;
        $("qualityMeter").style.transform = `scaleX(${clamped})`;
      } else {
        $("statScore").textContent = "--";
        $("qualityMeter").style.transform = "scaleX(0)";
      }
    }

    $("statReps").textContent = String(r.rep_count ?? 0);
    $("statSim").textContent = r.reference_similarity != null ? Number(r.reference_similarity).toFixed(2) : "--";
    updateAngles(r.angles);

    const fb = $("feedbackList");
    fb.innerHTML = "";
    const items = r.joint_feedback || [];
    if (items.length === 0) {
      fb.innerHTML = `<p class="empty-inline">${r.is_not_sure ? "Feedback suppressed while frame is uncertain." : "No joint deviations detected."}</p>`;
    } else {
      for (const item of items) {
        const div = document.createElement("div");
        div.className = "feedback-item";
        div.textContent = `${item.joint_name.replaceAll("_", " ")}: ${item.message}`;
        fb.appendChild(div);
      }
    }
  }

  $("testEngine").addEventListener("change", () => {
    $("activeEngineTag").textContent = engineTagLabel($("testEngine").value);
    syncBundleUI();
  });

  const PLAY_ICON_SVG = '<path d="M4.5 3.5v9l7-4.5-7-4.5Z" fill="currentColor" />';
  const STOP_ICON_SVG = '<rect x="4" y="4" width="8" height="8" rx="1.2" fill="currentColor" />';

  function setPlayButtonState(playing) {
    $("playLabel").textContent = playing ? "Stop Session" : "Start Session";
    const icon = $("playIcon");
    if (icon) icon.innerHTML = playing ? STOP_ICON_SVG : PLAY_ICON_SVG;
    $("btnTogglePlay").setAttribute("aria-pressed", String(playing));
  }

  function stopPlayback() {
    state.playing = false;
    setPlayButtonState(false);
    $("sessionPill").textContent = "Idle";
    $("sessionPill").classList.remove("live");
    $("stageIdle").classList.remove("hidden");
    $("stageLoading").classList.add("hidden");
    $("notSureBanner").classList.remove("visible");

    if (state.playbackTimer) clearInterval(state.playbackTimer);
    state.playbackTimer = null;
    state.activeDotTable = null;
    state.lastSentFrameIdx = -1;
    if (state.wsLive) {
      state.wsLive.close();
      state.wsLive = null;
    }
    const vid = $("localVideo");
    vid.pause();
    vid.onended = null;
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((t) => t.stop());
      state.webcamStream = null;
      vid.srcObject = null;
    } else if (vid.getAttribute("src")) {
      vid.removeAttribute("src");
      vid.load();
    }
    const ctx = $("overlayCanvas").getContext("2d");
    ctx.clearRect(0, 0, $("overlayCanvas").width, $("overlayCanvas").height);
  }

  function findFrameIndexForTime(frames, currentMs) {
    let idx = 0;
    for (let i = 0; i < frames.length; i += 1) {
      if (frames[i].timestamp_ms <= currentMs) idx = i;
      else break;
    }
    return idx;
  }

  $("btnTogglePlay").addEventListener("click", async () => {
    if (state.playing) {
      stopPlayback();
      return;
    }
    showInlineBanner("stageError", "");
    if ($("testEngine").value === "onnx" && !state.bundleLoaded) {
      showInlineBanner(
        "stageError",
        "No trained ONNX judging bundle is loaded. Complete Training (Steps 1–5) to export a trained model, or switch Model to Angle Rules (Baseline).",
        "error"
      );
      return;
    }
    const source = $("sourceSelect").value;

    if (!source) {
      showInlineBanner(
        "stageError",
        "No local video imported yet. Import a video on the Training page and extract its dot table first.",
        "error"
      );
      return;
    }

    $("stageIdle").classList.add("hidden");
    $("stageLoading").classList.remove("hidden");
    $("stageLoadingText").textContent = "Starting local stream...";

    if (source === "webcam") {
      if (!navigator.mediaDevices?.getUserMedia) {
        $("stageLoading").classList.add("hidden");
        $("stageIdle").classList.remove("hidden");
        showInlineBanner(
          "stageError",
          "Browser webcam capture requires HTTPS or localhost. Import a local video on the Training page when viewing over HTTP on LAN.",
          "error"
        );
        return;
      }
      try {
        state.webcamStream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
        $("localVideo").srcObject = state.webcamStream;
        await $("localVideo").play();
      } catch (err) {
        $("stageLoading").classList.add("hidden");
        $("stageIdle").classList.remove("hidden");
        showInlineBanner("stageError", `Webcam unavailable: ${err.message}.`, "error");
        return;
      }
      $("stageLoading").classList.add("hidden");
      state.playing = true;
      setPlayButtonState(true);
      $("sessionPill").textContent = "Live";
      $("sessionPill").classList.add("live");
      showInlineBanner(
        "stageError",
        "Live webcam preview active. Skeleton overlay and scoring run on imported videos with extracted dot tables.",
        "info"
      );
      return;
    }

    const vidId = source.slice(6);
    let dotTable;
    try {
      dotTable = await api(`/api/videos/${encodeURIComponent(vidId)}/dots`);
    } catch {
      $("stageLoading").classList.add("hidden");
      $("stageIdle").classList.remove("hidden");
      showInlineBanner(
        "stageError",
        "Dot table not extracted yet for this video. Register a local ONNX seeing model in Settings, then run Extract Dot Tables on the Training page.",
        "error"
      );
      return;
    }

    if (!dotTable || !Array.isArray(dotTable.frames) || dotTable.frames.length === 0) {
      $("stageLoading").classList.add("hidden");
      $("stageIdle").classList.remove("hidden");
      showInlineBanner(
        "stageError",
        "Extracted dot table contains no frames. Re-run extraction on the Training page.",
        "error"
      );
      return;
    }

    const width = dotTable.header?.width || 640;
    const height = dotTable.header?.height || 480;
    const skeletonId = dotTable.header?.skeleton_id || "coco17";
    const canvas = $("overlayCanvas");
    canvas.width = width;
    canvas.height = height;

    state.activeDotTable = dotTable;
    state.lastSentFrameIdx = -1;

    const vid = $("localVideo");
    vid.src = `/api/videos/${encodeURIComponent(vidId)}/stream`;
    vid.onended = () => {
      if (state.playing) stopPlayback();
    };
    await vid.play().catch(() => {});

    state.playing = true;
    setPlayButtonState(true);
    $("sessionPill").textContent = "Live";
    $("sessionPill").classList.add("live");
    $("activeEngineTag").textContent = engineTagLabel($("testEngine").value);

    const proto = location.protocol === "https:" ? "wss" : "ws";
    state.wsLive = new WebSocket(`${proto}://${location.host}/ws/live`);
    state.wsLive.onopen = () => {
      $("stageLoading").classList.add("hidden");
    };
    state.wsLive.onmessage = (evt) => {
      let r;
      try {
        r = JSON.parse(evt.data);
      } catch {
        return;
      }
      if (r.error) {
        showInlineBanner("stageError", r.error, "error");
        stopPlayback();
        return;
      }
      updateResultUI(r);
    };
    state.wsLive.onerror = () => {
      showInlineBanner("stageError", "Live evaluation WebSocket failed to connect.", "error");
      stopPlayback();
    };

    state.playbackTimer = setInterval(() => {
      if (!state.playing || !state.activeDotTable) return;
      const currentMs = Math.round(vid.currentTime * 1000);
      const frames = state.activeDotTable.frames;
      const frameIdx = findFrameIndexForTime(frames, currentMs);
      const frame = frames[frameIdx];
      drawSkeleton(frame.keypoints, state.lastResult);

      if (frameIdx !== state.lastSentFrameIdx && state.wsLive && state.wsLive.readyState === WebSocket.OPEN) {
        state.lastSentFrameIdx = frameIdx;
        state.wsLive.send(JSON.stringify({
          exercise_id: $("testExercise").value,
          engine: $("testEngine").value,
          frame_width: width,
          frame_height: height,
          skeleton_id: skeletonId,
          camera_roll_rad: 0.0,
          frame,
        }));
      }
    }, 80);
  });

  // ==================== TRAINING › LABELING ====================
  function updateClipRange() {
    $("clipRange").textContent = `${(state.markStartMs / 1000).toFixed(1)}s – ${(state.markEndMs / 1000).toFixed(1)}s`;
  }

  function labelSelectedVideo() {
    const vidId = $("labelSourceSelect").value;
    if (!vidId) return null;
    return (state.index?.videos || []).find((v) => v.video_id === vidId) || null;
  }

  function formatClipSeconds(ms) {
    return `${(Math.max(0, ms) / 1000).toFixed(1)}s`;
  }

  function setLabelPlayButtonState(playing) {
    $("labelPlayLabel").textContent = playing ? "Pause Clip" : "Play Clip";
    const icon = $("labelPlayIcon");
    if (icon) icon.innerHTML = playing ? STOP_ICON_SVG : PLAY_ICON_SVG;
    $("btnLabelTogglePlay").setAttribute("aria-pressed", String(playing));
    syncLabelingPill(playing);
  }

  function updateLabelOverlay() {
    const canvas = $("labelOverlayCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const table = state.labelDotTable;
    if (!table || !Array.isArray(table.frames) || table.frames.length === 0) return;
    const vid = $("labelVideo");
    const ms = Math.round((vid.currentTime || 0) * 1000);
    const frameIdx = findFrameIndexForTime(table.frames, ms);
    const frame = table.frames[frameIdx];
    if (frame) drawSkeletonOn(canvas, frame.keypoints, null);
  }

  function updateLabelReadout() {
    const vid = $("labelVideo");
    const selected = labelSelectedVideo();
    const durationSec = Number.isFinite(vid.duration) && vid.duration > 0
      ? vid.duration
      : (selected?.duration_ms ? selected.duration_ms / 1000 : 0);
    const currentSec = Number.isFinite(vid.currentTime) ? Math.max(0, vid.currentTime) : 0;
    $("labelTimeReadout").textContent = `${formatClipSeconds(currentSec * 1000)} / ${formatClipSeconds(durationSec * 1000)}`;
    if (durationSec > 0) {
      const pct = Math.max(0, Math.min(1, currentSec / durationSec));
      $("labelScrubber").value = String(Math.round(pct * 1000));
    }
    updateLabelOverlay();
  }

  function stopLabelPlayback() {
    state.labelPlaying = false;
    if (state.labelTimelineTimer) {
      clearInterval(state.labelTimelineTimer);
      state.labelTimelineTimer = null;
    }
    const vid = $("labelVideo");
    if (vid) vid.pause();
    setLabelPlayButtonState(false);
    updateLabelOverlay();
  }

  function syncLabelTimeline() {
    const vid = $("labelVideo");
    if (state.labelPlaying) {
      const currentMs = Math.round((vid.currentTime || 0) * 1000);
      if ($("chkLoopClip").checked && state.markEndMs > state.markStartMs && currentMs >= state.markEndMs) {
        vid.currentTime = state.markStartMs / 1000;
      }
    }
    updateLabelReadout();
  }

  async function loadLabelDots(videoId) {
    const video = (state.index?.videos || []).find((v) => v.video_id === videoId);
    if (!video?.dot_table_path) return;
    try {
      const table = await api(`/api/videos/${encodeURIComponent(videoId)}/dots`);
      if (state.labelCurrentVideoId !== videoId) return;
      if (!table || !Array.isArray(table.frames) || table.frames.length === 0) return;
      state.labelDotTable = table;
      const canvas = $("labelOverlayCanvas");
      canvas.width = table.header?.width || video.width || 640;
      canvas.height = table.header?.height || video.height || 480;
      updateLabelOverlay();
    } catch {
      if (state.labelCurrentVideoId === videoId) {
        state.labelDotTable = null;
        updateLabelOverlay();
      }
    }
  }

  function loadLabelClip(videoId) {
    const vid = $("labelVideo");
    const canvas = $("labelOverlayCanvas");
    stopLabelPlayback();
    showInlineBanner("labelStageError", "");
    state.labelDotTable = null;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const video = videoId ? (state.index?.videos || []).find((v) => v.video_id === videoId) : null;
    if (!video) {
      state.labelCurrentVideoId = null;
      if (vid.getAttribute("src")) {
        vid.removeAttribute("src");
        vid.load();
      }
      $("labelStageIdle").classList.remove("hidden");
      $("labelStageLoading").classList.add("hidden");
      $("labelTimeReadout").textContent = "0.0s / 0.0s";
      $("labelScrubber").value = "0";
      state.markStartMs = 0;
      state.markEndMs = 0;
      updateClipRange();
      syncLabelControls();
      return;
    }

    state.labelCurrentVideoId = videoId;
    state.markStartMs = 0;
    state.markEndMs = 0;
    updateClipRange();
    const exercises = ["squat", "glute_bridge", "bird_dog"];
    $("labelExercise").value = exercises.includes(video.exercise_id) ? video.exercise_id : "squat";
    canvas.width = video.width || 640;
    canvas.height = video.height || 480;
    $("labelTimeReadout").textContent = `0.0s / ${formatClipSeconds(video.duration_ms || 0)}`;
    $("labelScrubber").value = "0";

    // Only stream video into the manual drawer while Manual Override is unlocked.
    if (!state.labelManualOverride) {
      if (vid.getAttribute("src")) {
        vid.removeAttribute("src");
        vid.load();
      }
      $("labelStageIdle").classList.remove("hidden");
      $("labelStageLoading").classList.add("hidden");
      syncLabelControls();
      return;
    }

    $("labelStageIdle").classList.add("hidden");
    $("labelStageLoading").classList.remove("hidden");
    $("labelStageLoadingText").textContent = "Loading clip preview...";
    vid.src = `/api/videos/${encodeURIComponent(videoId)}/stream`;
    vid.load();
    syncLabelControls();
    if (video.dot_table_path) loadLabelDots(videoId);
  }

  async function toggleLabelPlayback() {
    if (!state.labelManualOverride) return;
    if (state.labelPlaying) {
      stopLabelPlayback();
      return;
    }
    const sel = $("labelSourceSelect");
    if (!sel.value) {
      showInlineBanner("labelStageError", "Select an imported clip before playing.", "error");
      return;
    }
    const vid = $("labelVideo");
    if (!vid.getAttribute("src")) loadLabelClip(sel.value);
    showInlineBanner("labelStageError", "");
    if (vid.ended) vid.currentTime = 0;
    try {
      await vid.play();
      state.labelPlaying = true;
      setLabelPlayButtonState(true);
      if (state.labelTimelineTimer) clearInterval(state.labelTimelineTimer);
      state.labelTimelineTimer = setInterval(syncLabelTimeline, 80);
      updateLabelReadout();
    } catch (err) {
      state.labelPlaying = false;
      setLabelPlayButtonState(false);
      showInlineBanner("labelStageError", `Could not play clip: ${err.message}`, "error");
    }
  }

  const labelVideoEl = $("labelVideo");
  labelVideoEl.addEventListener("loadedmetadata", () => {
    $("labelStageLoading").classList.add("hidden");
    updateLabelReadout();
  });
  labelVideoEl.addEventListener("loadeddata", () => {
    $("labelStageLoading").classList.add("hidden");
    updateLabelReadout();
  });
  labelVideoEl.addEventListener("seeked", () => updateLabelReadout());
  labelVideoEl.addEventListener("timeupdate", () => {
    if (!state.labelPlaying) updateLabelReadout();
  });
  labelVideoEl.addEventListener("error", () => {
    $("labelStageLoading").classList.add("hidden");
    if (state.labelCurrentVideoId) {
      showInlineBanner("labelStageError", "Could not load this clip's local video stream.", "error");
    }
  });
  labelVideoEl.addEventListener("ended", () => {
    if (!state.labelPlaying) return;
    if ($("chkLoopClip").checked) {
      labelVideoEl.currentTime = state.markStartMs / 1000;
      labelVideoEl.play().catch(() => stopLabelPlayback());
    } else {
      stopLabelPlayback();
      updateLabelReadout();
    }
  });

  $("btnLabelTogglePlay").addEventListener("click", toggleLabelPlayback);

  $("labelScrubber").addEventListener("input", () => {
    const vid = $("labelVideo");
    const selected = labelSelectedVideo();
    const durationSec = Number.isFinite(vid.duration) && vid.duration > 0
      ? vid.duration
      : ((selected?.duration_ms || 0) / 1000);
    if (durationSec > 0 && vid.getAttribute("src")) {
      vid.currentTime = (Number($("labelScrubber").value) / 1000) * durationSec;
      updateLabelReadout();
    }
  });

  $("btnMarkStart").addEventListener("click", () => {
    if (!state.labelManualOverride) return;
    const vid = $("labelVideo");
    state.markStartMs = Math.max(0, Math.round((vid.currentTime || 0) * 1000));
    updateClipRange();
  });

  $("btnMarkEnd").addEventListener("click", () => {
    if (!state.labelManualOverride) return;
    const vid = $("labelVideo");
    const currentMs = Math.max(0, Math.round((vid.currentTime || 0) * 1000));
    state.markEndMs = currentMs > state.markStartMs ? currentMs : state.markStartMs + 1500;
    updateClipRange();
  });

  document.querySelectorAll(".quality-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!state.labelManualOverride) return;
      document.querySelectorAll(".quality-btn").forEach((b) => {
        b.classList.remove("active");
        b.setAttribute("aria-pressed", "false");
      });
      btn.classList.add("active");
      btn.setAttribute("aria-pressed", "true");
      state.selectedQuality = btn.dataset.q;
    });
  });

  $("btnSaveLabel").addEventListener("click", async () => {
    if (!state.labelManualOverride) {
      showToast("Unlock Manual Override to save labels manually.", "info");
      return;
    }
    showInlineBanner("labelError", "");
    const vidId = $("labelSourceSelect").value;
    if (!vidId) {
      showInlineBanner("labelError", "Select an imported local video before saving a rep label.", "error");
      return;
    }
    const video = (state.index?.videos || []).find((v) => v.video_id === vidId);
    if (!video) {
      showInlineBanner("labelError", "Selected video was not found in the local project index.", "error");
      return;
    }

    const btn = $("btnSaveLabel");
    btn.disabled = true;
    const faults = [...document.querySelectorAll("#faultChips input:checked")].map((i) => i.value);
    const startMs = state.markStartMs;
    const endMs = state.markEndMs > startMs ? state.markEndMs : startMs + 2000;
    try {
      await api("/api/labels", {
        method: "POST",
        body: JSON.stringify({
          video_id: video.video_id,
          person_id: video.person_id,
          exercise_id: $("labelExercise").value,
          start_ms: startMs,
          end_ms: endMs,
          quality: state.selectedQuality,
          fault_joints: faults,
          notes: $("labelNotes").value.trim(),
        }),
      });
      $("labelNotes").value = "";
      document.querySelectorAll("#faultChips input").forEach((i) => { i.checked = false; });
      showToast("Rep label saved locally.", "ok");
      await refreshIndex();
    } catch (err) {
      showInlineBanner("labelError", err.message, "error");
    } finally {
      syncLabelControls();
    }
  });

  // ==================== STEP 8: AGENT MONITORS & MANUAL OVERRIDES ====================
  function setElementLockTip(el, locked, message = MANAGED_LOCK_TOOLTIP) {
    if (!el) return;
    const host = el.parentElement;
    if (locked) {
      el.classList.add("lock-disabled");
      el.title = message;
      if (host && host !== document.body) {
        if (host.dataset.prevLockTitle === undefined) {
          host.dataset.prevLockTitle = host.getAttribute("title") || "";
        }
        host.title = message;
        host.classList.add("has-lock-tip");
      }
    } else {
      el.classList.remove("lock-disabled");
      el.removeAttribute("title");
      if (host && host.dataset.prevLockTitle !== undefined) {
        const prev = host.dataset.prevLockTitle;
        if (prev) host.title = prev;
        else host.removeAttribute("title");
        delete host.dataset.prevLockTitle;
        host.classList.remove("has-lock-tip");
      }
    }
  }

  function formatClockTime(ms) {
    const d = new Date(ms);
    if (!Number.isFinite(d.getTime())) return "--";
    return d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23" });
  }

  // ---------- Training: Agent-Operated Mode & Pipeline Status ----------
  function applyTrainingManualLock() {
    const unlocked = Boolean(state.trainingManualOverride);
    const btn = $("btnTrainingManualOverride");
    if (btn) {
      btn.setAttribute("aria-pressed", String(unlocked));
      btn.title = unlocked ? "Return to Agent-Operated Mode (lock manual controls)" : "Allow manual control of Training pipeline steps";
    }
    const badge = $("trainingModeBadge");
    if (badge) {
      badge.className = unlocked ? "badge warn" : "badge accent";
      badge.textContent = unlocked ? "Manual Override On" : "Agent-Operated";
    }
    const desc = $("trainingModeDesc");
    if (desc) {
      desc.textContent = unlocked
        ? "Manual Override is on: you can import videos, extract dots, assign splits, and train directly. Turn Manual Override off to return control to agents."
        : "AI agents run import, extraction, splits, labeling, and training. Pipeline controls are read-only until you click Manual Override.";
    }
    const hint = $("manualWorkflowLockHint");
    if (hint) hint.textContent = unlocked ? "Unlocked · Manual edits enabled" : "Locked · Managed by agents";

    const lockInputIds = ["importPath", "importPerson", "importExercise"];
    for (const id of lockInputIds) {
      const el = $(id);
      if (el) el.disabled = !unlocked;
    }
    const s1Select = $("step1ModelSelect");
    if (s1Select) s1Select.disabled = !unlocked || !(state.index?.models || []).length;
    const importBtn = $("btnImportVideo");
    if (importBtn) importBtn.disabled = !unlocked || state.importSubmitting;

    document.querySelectorAll("#panel-training [data-agent-lock]").forEach((el) => {
      setElementLockTip(el, !unlocked);
    });
  }

  async function fetchPipelineStatus() {
    const btn = $("btnRefreshPipelineStatus");
    try {
      const data = await api("/api/pipeline/status");
      state.pipelineStatus = data;
      renderPipelineStatus();
      updateWorkflowState();
    } catch (err) {
      state.pipelineStatus = null;
      const list = $("pipelineStepsList");
      if (list) {
        list.innerHTML = `<p class="empty-inline padded-empty">Could not load pipeline status: ${escapeHtml(err.message)}</p>`;
      }
      const cmd = $("pipelineNextCommand");
      if (cmd) cmd.textContent = "Server offline";
      const exp = $("pipelineNextExplanation");
      if (exp) exp.textContent = "Start the local motions-workbench server to see live pipeline readiness.";
      updateWorkflowState();
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderPipelineStatus() {
    const st = state.pipelineStatus;
    const steps = Array.isArray(st?.steps) ? st.steps : [];
    const doneCount = steps.filter((s) => s.done).length;

    const badge = $("pipelineStepsDoneBadge");
    if (badge) {
      badge.textContent = `${doneCount} / ${steps.length || 8} done`;
      badge.className = steps.length > 0 && doneCount === steps.length ? "badge ok" : "badge neutral";
    }

    const cmd = $("pipelineNextCommand");
    const exp = $("pipelineNextExplanation");
    if (cmd && exp) {
      if (st?.next_action?.command) {
        cmd.textContent = st.next_action.command;
        exp.textContent = st.next_action.explanation || "";
      } else if (steps.length > 0 && doneCount === steps.length) {
        cmd.textContent = "Pipeline complete — all 8 steps done";
        exp.textContent = "The trained ONNX bundle is loaded. Humans can evaluate movement on the Testing view.";
      } else {
        cmd.textContent = "No pending command";
        exp.textContent = st?.next_action?.explanation || "Pipeline status loaded.";
      }
    }

    const list = $("pipelineStepsList");
    if (!list) return;
    if (steps.length === 0) {
      list.innerHTML = `<p class="empty-inline padded-empty">Pipeline status not available yet.</p>`;
      return;
    }

    list.innerHTML = "";
    for (const step of steps) {
      const done = Boolean(step.done);
      const blocked = !done && Boolean(step.blocked_reason);
      const pillText = done ? "Done" : blocked ? "Blocked" : "Pending";
      const pillCls = done ? "badge ok" : blocked ? "badge warn" : "badge neutral";

      const row = document.createElement("div");
      row.className = "pipeline-step-row";
      row.setAttribute("role", "listitem");
      row.dataset.stepId = step.id || "";

      const statusWrap = document.createElement("div");
      statusWrap.className = "pipeline-step-status";
      const pill = document.createElement("span");
      pill.className = pillCls;
      pill.textContent = pillText;
      statusWrap.appendChild(pill);

      const copy = document.createElement("div");
      copy.className = "pipeline-step-copy";
      const titleLine = document.createElement("div");
      titleLine.className = "pipeline-step-title-line";
      const strong = document.createElement("strong");
      strong.textContent = step.title || step.id || "Step";
      const idSpan = document.createElement("span");
      idSpan.className = "pipeline-step-id";
      idSpan.textContent = step.id || "";
      titleLine.appendChild(strong);
      titleLine.appendChild(idSpan);
      copy.appendChild(titleLine);

      if (step.detail) {
        const detail = document.createElement("p");
        detail.className = "pipeline-step-detail";
        detail.textContent = step.detail;
        copy.appendChild(detail);
      }
      if (blocked) {
        const br = document.createElement("p");
        br.className = "pipeline-step-blocked";
        br.textContent = step.blocked_reason;
        copy.appendChild(br);
      }

      row.appendChild(statusWrap);
      row.appendChild(copy);
      list.appendChild(row);
    }
  }

  async function fetchAgentLog() {
    try {
      const data = await api("/api/agent-log?limit=50");
      state.agentLogEntries = Array.isArray(data) ? data : [];
      renderAgentLog();
      const updated = $("agentLogUpdated");
      if (updated) updated.textContent = `Updated ${formatClockTime(Date.now())}`;
    } catch (err) {
      const list = $("agentFeedList");
      if (list) {
        list.innerHTML = `<p class="empty-inline agent-feed-empty">Could not load agent log: ${escapeHtml(err.message)}</p>`;
      }
      const updated = $("agentLogUpdated");
      if (updated) updated.textContent = "Offline";
    }
  }

  function renderAgentLog() {
    const list = $("agentFeedList");
    if (!list) return;
    const entries = state.agentLogEntries.slice().reverse();
    const countEl = $("agentLogCount");
    if (countEl) countEl.textContent = String(entries.length);

    if (entries.length === 0) {
      list.innerHTML = `<p class="empty-inline agent-feed-empty">No agent actions recorded yet. CLI, MCP, and agent API calls appear here automatically.</p>`;
      return;
    }

    list.innerHTML = "";
    for (const entry of entries) {
      const item = document.createElement("div");
      item.className = "agent-feed-item";

      const top = document.createElement("div");
      top.className = "feed-item-top";

      const left = document.createElement("div");
      left.className = "feed-item-left";
      const timeSpan = document.createElement("span");
      timeSpan.className = "feed-time";
      timeSpan.textContent = formatClockTime(entry.ts_ms);
      const actorBadge = document.createElement("span");
      const actor = String(entry.actor || "unknown");
      actorBadge.className = actor === "ui" ? "badge neutral" : "badge accent";
      actorBadge.textContent = actor;
      actorBadge.title = actor;
      left.appendChild(timeSpan);
      left.appendChild(actorBadge);

      const code = Number(entry.status) || 0;
      const stBadge = document.createElement("span");
      stBadge.className = code >= 200 && code < 300 ? "badge ok" : code >= 500 ? "badge error" : "badge warn";
      stBadge.textContent = code ? String(code) : "--";

      top.appendChild(left);
      top.appendChild(stBadge);

      const reqDiv = document.createElement("div");
      reqDiv.className = "feed-item-req";
      const methodSpan = document.createElement("span");
      methodSpan.className = "feed-method";
      methodSpan.textContent = String(entry.method || "POST");
      const pathSpan = document.createElement("span");
      const q = entry.query ? `?${entry.query}` : "";
      const fullPath = `${entry.path || ""}${q}`;
      pathSpan.textContent = fullPath;
      reqDiv.title = fullPath;
      reqDiv.appendChild(methodSpan);
      reqDiv.appendChild(pathSpan);

      item.appendChild(top);
      item.appendChild(reqDiv);
      list.appendChild(item);
    }
  }

  // ---------- Labeling: Queue Summary, Browser, Detail, Calibration ----------
  function syncLabelingPill(playing = state.labelPlaying) {
    const pill = $("labelingSessionPill");
    if (!pill) return;
    if (playing) {
      pill.textContent = "Playing";
      pill.className = "session-pill live";
    } else if (state.labelManualOverride) {
      pill.textContent = "Manual Override";
      pill.className = "session-pill warn";
    } else {
      pill.textContent = "Monitor";
      pill.className = "session-pill";
    }
  }

  function applyLabelManualLock() {
    const unlocked = Boolean(state.labelManualOverride);
    const btn = $("btnLabelManualOverride");
    if (btn) {
      btn.setAttribute("aria-pressed", String(unlocked));
      btn.title = unlocked ? "Return Labeling to read-only monitor" : "Unlock emergency manual label controls";
    }
    const badge = $("labelingModeBadge");
    if (badge) {
      badge.className = unlocked ? "badge warn" : "badge accent";
      badge.textContent = unlocked ? "Manual Override" : "Read-only";
    }
    const desc = $("labelingModeDesc");
    if (desc) {
      desc.textContent = unlocked
        ? "Manual Override unlocked: you can resolve disputes, scrub clips, and save clinician labels below. Lock again to return to read-only monitoring."
        : "AI agents label reps and calibrate them against expert gold labels. Unlock Manual Override only for emergency overrides or manual clip scoring.";
    }
    const panel = $("labelManualOverridePanel");
    if (panel) panel.classList.toggle("hidden", !unlocked);

    if (!unlocked && state.labelPlaying) stopLabelPlayback();
    if (unlocked) {
      const vid = $("labelVideo");
      if (vid && !vid.getAttribute("src")) loadLabelClip($("labelSourceSelect").value);
    }
    syncLabelingPill();
    syncLabelControls();
    renderLabels(state.index?.labels || []);
    renderRepDetail();
  }

  async function refreshLabelQueueSummary() {
    try {
      const s = await api("/api/label-tasks/summary");
      state.labelQueueSummary = s;
      const map = {
        qsTotal: s.total,
        qsPending: s.pending,
        qsLeased: s.leased,
        qsProposed: s.proposed,
        qsAccepted: s.accepted,
        qsDisputed: s.disputed,
        qsGold: s.gold,
      };
      for (const [id, val] of Object.entries(map)) {
        const el = $(id);
        if (el) el.textContent = String(Number(val) || 0);
      }
    } catch {
      if (!state.labelQueueSummary) {
        for (const id of ["qsTotal", "qsPending", "qsLeased", "qsProposed", "qsAccepted", "qsDisputed", "qsGold"]) {
          const el = $(id);
          if (el) el.textContent = "--";
        }
      }
    }
  }

  async function refreshRepBrowserData() {
    try {
      const [cards, labels] = await Promise.all([api("/api/reps"), api("/api/labels")]);
      state.repCards = Array.isArray(cards) ? cards : [];
      state.labelMonitorLabels = Array.isArray(labels) ? labels : [];
    } catch (err) {
      const list = $("repBrowserList");
      if (list) list.innerHTML = `<p class="empty-inline browser-empty">Could not load reps or labels: ${escapeHtml(err.message)}</p>`;
      return;
    }
    renderLabelBrowser();
  }

  async function refreshCalibration() {
    try {
      const res = await fetch("/api/label-tasks/calibration", { headers: { Accept: "application/json" } });
      if (res.status === 404) {
        state.calibrationReport = null;
        state.calibrationError = null;
      } else {
        const data = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
        state.calibrationReport = data;
        state.calibrationError = null;
      }
    } catch (err) {
      state.calibrationReport = null;
      state.calibrationError = err.message || "Could not load calibration report";
    }
    renderCalibration();
  }

  async function refreshLabelMonitor() {
    await Promise.all([
      refreshIndex(),
      refreshLabelQueueSummary(),
      refreshRepBrowserData(),
      refreshCalibration(),
    ]);
  }

  function statusBadgeInfo(status) {
    switch (status) {
      case "accepted":
        return { text: "Accepted", cls: "badge ok" };
      case "gold":
        return { text: "Gold", cls: "badge accent" };
      case "proposed":
        return { text: "Proposed", cls: "badge warn" };
      case "disputed":
        return { text: "Disputed", cls: "badge error" };
      default:
        return { text: "Pending", cls: "badge neutral" };
    }
  }

  function verdictBadgeInfo(verdict) {
    switch (String(verdict || "").toLowerCase()) {
      case "yes":
        return { text: "Yes", cls: "badge warn" };
      case "no":
        return { text: "No", cls: "badge ok" };
      default:
        return { text: "Can't tell", cls: "badge neutral" };
    }
  }

  function qualityBadgeHtml(quality) {
    if (quality === "good") return `<span class="badge ok">Good</span>`;
    if (quality === "needs_work") return `<span class="badge warn">Needs Work</span>`;
    return "";
  }

  function buildLabelBrowserItems() {
    const items = [];
    const labels = state.labelMonitorLabels || [];
    const byRepId = new Map();
    for (const l of labels) {
      if (l.rep_id && !byRepId.has(l.rep_id)) byRepId.set(l.rep_id, l);
    }
    const matchedLabelIds = new Set();

    for (const card of state.repCards || []) {
      if (!card || !card.rep_id) continue;
      let label = byRepId.get(card.rep_id) || null;
      if (!label) {
        const cStart = Number(card.rep?.start_ms ?? 0);
        const cEnd = Number(card.rep?.end_ms ?? 0);
        label = labels.find((l) => {
          if (l.rep_id || l.video_id !== card.video_id) return false;
          const lStart = Number(l.start_ms ?? 0);
          const lEnd = Number(l.end_ms ?? 0);
          return Math.max(lStart, cStart) < Math.min(lEnd, cEnd);
        }) || null;
      }
      if (label) matchedLabelIds.add(label.label_id);
      items.push({
        key: `rep:${card.rep_id}`,
        repId: card.rep_id,
        card,
        label,
        status: label ? (label.status || "accepted") : "pending",
      });
    }

    for (const l of labels) {
      if (matchedLabelIds.has(l.label_id)) continue;
      items.push({
        key: `label:${l.label_id}`,
        repId: l.rep_id || null,
        card: null,
        label: l,
        status: l.status || "accepted",
      });
    }
    return items;
  }

  function getFilteredBrowserItems() {
    const all = buildLabelBrowserItems();
    if (state.labelStatusFilter === "all") return all;
    return all.filter((it) => it.label && (it.label.status || "accepted") === state.labelStatusFilter);
  }

  function renderLabelBrowser() {
    const listEl = $("repBrowserList");
    if (!listEl) return;

    document.querySelectorAll("#labelStatusFilters [data-label-filter]").forEach((btn) => {
      const active = btn.dataset.labelFilter === state.labelStatusFilter;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });

    const filtered = getFilteredBrowserItems();
    const countEl = $("browserCount");
    if (countEl) {
      countEl.textContent = String(filtered.length);
      countEl.title = `${filtered.length} shown`;
    }

    if (!filtered.some((it) => it.key === state.selectedRepKey)) {
      state.selectedRepKey = filtered[0]?.key || null;
    }

    if (filtered.length === 0) {
      const anyData = (state.repCards || []).length > 0 || (state.labelMonitorLabels || []).length > 0;
      listEl.innerHTML = anyData
        ? `<p class="empty-inline browser-empty">No reps match this status filter. Choose All to see pending and leased task cards too.</p>`
        : `<p class="empty-inline browser-empty">No rep task cards or labels yet. Once agents propose reps and label them, every rep appears here.</p>`;
      renderRepDetail();
      return;
    }

    listEl.innerHTML = "";
    for (const item of filtered) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `rep-browser-item${item.key === state.selectedRepKey ? " active" : ""}`;
      btn.dataset.itemKey = item.key;
      btn.setAttribute("aria-pressed", String(item.key === state.selectedRepKey));

      const card = item.card;
      const label = item.label;
      const ex = card?.exercise_id || label?.exercise_id || "";
      const startMs = card?.rep?.start_ms ?? label?.start_ms ?? 0;
      const endMs = card?.rep?.end_ms ?? label?.end_ms ?? 0;
      const title = card
        ? `Rep ${Number(card.rep?.index ?? 0) + 1} · ${formatExercise(ex)}`
        : `Label · ${formatExercise(ex)}`;
      const stInfo = statusBadgeInfo(item.status);
      const split = card?.split || "";
      const person = card?.person_id || label?.person_id || "";
      const subLine = label
        ? `${label.source || "human"}${label.rubric_version ? ` · rubric ${label.rubric_version}` : ""}`
        : "Awaiting agent label";

      btn.innerHTML = `
        <div class="rep-item-top">
          <span class="rep-item-title">${escapeHtml(title)}</span>
          <span class="${stInfo.cls}">${stInfo.text}</span>
        </div>
        <div class="rep-item-meta">${(Number(startMs) / 1000).toFixed(2)}s–${(Number(endMs) / 1000).toFixed(2)}s${split ? ` · ${escapeHtml(split)}` : ""}</div>
        <div class="rep-item-sub">${escapeHtml(person)}${subLine ? ` · ${escapeHtml(subLine)}` : ""}</div>
      `;
      btn.addEventListener("click", () => {
        state.selectedRepKey = item.key;
        renderLabelBrowser();
      });
      listEl.appendChild(btn);
    }

    renderRepDetail();
  }

  function renderRepDetail() {
    const container = $("repDetailContent");
    if (!container) return;

    const item = getFilteredBrowserItems().find((it) => it.key === state.selectedRepKey) || null;
    if (!item) {
      const hasAny = (state.repCards || []).length > 0 || (state.labelMonitorLabels || []).length > 0;
      if (hasAny) {
        container.innerHTML = `
          <div class="monitor-title-group">
            <h2>No Matching Reps</h2>
          </div>
          <p class="panel-note detail-empty-note">No task cards or labels match this status filter. Select All above to browse the full queue.</p>
        `;
      } else {
        container.innerHTML = `
          <div class="monitor-title-group">
            <h2>Task Card &amp; Consensus Detail</h2>
            <span class="badge neutral">Read-only monitor</span>
          </div>
          <div class="calibration-empty detail-empty-card">
            <p>No repetition task cards or labels are in the project yet.</p>
            <p class="field-help calibration-subnote">Once agents extract dots and run rep proposal, each rep's keyframe grid, angle chart, reference grid, code-checked faults, and LLM votes will appear here automatically.</p>
            <div class="action-row detail-action-row">
              <button type="button" id="btnDetailGoPipeline" class="btn btn-secondary btn-sm">Open Pipeline Monitor</button>
            </div>
          </div>
        `;
        $("btnDetailGoPipeline")?.addEventListener("click", () => setActiveTab("training"));
      }
      return;
    }

    const card = item.card;
    const label = item.label;
    const repId = item.repId;
    const ex = card?.exercise_id || label?.exercise_id || "unknown";
    const startMs = card?.rep?.start_ms ?? label?.start_ms ?? 0;
    const endMs = card?.rep?.end_ms ?? label?.end_ms ?? 0;
    const stInfo = statusBadgeInfo(item.status);
    const subs = Array.isArray(label?.submissions) ? label.submissions : [];
    const minVotes = Number(state.settings?.consensus_min_votes || 2);
    const title = card ? `Rep ${Number(card.rep?.index ?? 0) + 1} · ${formatExercise(ex)}` : `Saved Label · ${formatExercise(ex)}`;

    const consensusText = {
      accepted: "Consensus reached",
      gold: "Expert gold ground truth",
      proposed: "Proposed — awaiting more votes",
      disputed: "Disputed — votes disagree",
      pending: "Pending — not yet labeled",
    }[item.status] || "Pending";

    // Build rubric lookup for fault titles and auto_label_enabled badges.
    const rubricFaults = Array.isArray(card?.rubric?.faults) ? card.rubric.faults : [];
    const rubricById = new Map(rubricFaults.map((f) => [f.id, f]));
    const faultTitle = (fid) => rubricById.get(fid)?.title || String(fid || "").replaceAll("_", " ");

    let html = `
      <div class="detail-head">
        <h2>${escapeHtml(title)}</h2>
        <div class="detail-badges">
          <span class="${stInfo.cls}">${stInfo.text}</span>
          ${label ? qualityBadgeHtml(label.quality) : ""}
          ${label?.source ? `<span class="badge neutral">source: ${escapeHtml(label.source)}</span>` : ""}
          ${label?.rubric_version ? `<span class="badge neutral mono">rubric ${escapeHtml(label.rubric_version)}</span>` : ""}
        </div>
      </div>
      <div class="meta-strip">
        <span>Consensus: <strong>${escapeHtml(consensusText)}</strong></span>
        <span>Votes: <span class="mono">${subs.length} / ${minVotes}</span></span>
        <span>Person: <span class="mono">${escapeHtml(card?.person_id || label?.person_id || "--")}</span></span>
        <span>Range: <span class="mono">${(Number(startMs) / 1000).toFixed(2)}s–${(Number(endMs) / 1000).toFixed(2)}s</span></span>
        ${card?.camera_view ? `<span>View: ${escapeHtml(card.camera_view)}</span>` : ""}
        ${card?.split ? `<span>Split: <span class="mono">${escapeHtml(card.split)}</span></span>` : ""}
        <span>ID: <span class="mono">${escapeHtml(repId || label?.label_id || "--")}</span></span>
      </div>
    `;

    if (label?.notes) {
      html += `<p class="panel-note">Label note: ${escapeHtml(label.notes)}</p>`;
    }
    if (label?.gold_reference) {
      html += `<p class="panel-note">Expert gold overall: <strong>${label.gold_reference.overall === "good" ? "Good" : "Needs Work"}</strong>${label.gold_reference.notes ? ` — ${escapeHtml(label.gold_reference.notes)}` : ""}</p>`;
    }

    const notSureReasons = card?.not_sure?.reasons || [];
    if (notSureReasons.length > 0) {
      html += `
        <div class="contradiction-box">
          <strong>Bridge "NOT SURE" flags on this rep:</strong> ${escapeHtml(notSureReasons.join(", "))}
        </div>
      `;
    }

    // Task card images (always reference the standard file URLs; gracefully fall back on 404).
    if (repId) {
      const base = `/api/label-tasks/${encodeURIComponent(repId)}/files`;
      const fig = (key, file, caption, extraClass = "") => `
        <figure class="task-figure ${extraClass}" data-fig-key="${key}">
          <figcaption><span>${escapeHtml(caption)}</span><span class="mono">Open full size</span></figcaption>
          <a class="task-image-link" href="${base}/${file}" target="_blank" rel="noopener">
            <img class="task-image" src="${base}/${file}" alt="${escapeHtml(caption)} for ${escapeHtml(repId)}" data-card-img="${key}" />
          </a>
          <div class="figure-fallback hidden" data-card-fallback="${key}">${escapeHtml(caption)} file is not available on disk for this rep.</div>
        </figure>
      `;
      html += `
        <h3 class="sub-block-head">Task Card Evidence</h3>
        ${fig("grid", "grid.png", "Keyframe Grid (grid.png)")}
        <div class="task-figure-pair">
          ${fig("chart", "chart.png", "Angle Chart (chart.png)")}
          ${fig("reference", "reference.png", "Reference Good Rep (reference.png)")}
        </div>
      `;
    }

    // Code-checked faults (from task card's precomputed code_faults, falling back to label verdicts).
    let codeFaults = Array.isArray(card?.rubric?.code_faults) ? card.rubric.code_faults : [];
    if (codeFaults.length === 0 && Array.isArray(label?.fault_verdicts)) {
      codeFaults = label.fault_verdicts.filter((f) => f.decided_by === "code");
    }
    html += `<h3 class="sub-block-head">Code-Checked Faults <span class="count-tag">${codeFaults.length}</span></h3>`;
    if (codeFaults.length === 0) {
      html += `<p class="empty-inline">No code-checked fault results recorded for this rep's rubric.</p>`;
    } else {
      html += `<div class="fault-list">`;
      for (const cf of codeFaults) {
        const vb = verdictBadgeInfo(cf.verdict);
        const disabledBadge = rubricById.get(cf.fault_id)?.auto_label_enabled === false
          ? `<span class="badge neutral">Auto-label off</span>` : "";
        const metricLine = cf.measured_value != null
          ? `<div class="fault-metric">${escapeHtml(cf.metric || "value")} = ${Number(cf.measured_value).toFixed(2)}${cf.threshold != null ? ` (threshold ${Number(cf.threshold).toFixed(2)})` : ""}</div>`
          : "";
        html += `
          <div class="fault-row">
            <div class="fault-copy">
              <strong>${escapeHtml(faultTitle(cf.fault_id))}</strong> <span class="mono fault-conf">${escapeHtml(cf.fault_id)}</span>
              ${metricLine}
              <p class="fault-reason">${escapeHtml(cf.reason || "")}</p>
            </div>
            <div class="fault-meta">
              <span class="${vb.cls}">${vb.text}</span>
              ${disabledBadge}
            </div>
          </div>
        `;
      }
      html += `</div>`;
    }

    // Consensus per-fault verdicts (LLM-decided resolved verdicts on the label).
    const llmConsensus = Array.isArray(label?.fault_verdicts)
      ? label.fault_verdicts.filter((f) => f.decided_by !== "code")
      : [];
    if (llmConsensus.length > 0) {
      html += `<h3 class="sub-block-head">Resolved Fault Verdicts (Consensus / Label)</h3><div class="fault-list">`;
      for (const fv of llmConsensus) {
        const vb = verdictBadgeInfo(fv.verdict);
        const disabledBadge = rubricById.get(fv.fault_id)?.auto_label_enabled === false
          ? `<span class="badge neutral">Auto-label off</span>` : "";
        html += `
          <div class="fault-row">
            <div class="fault-copy">
              <strong>${escapeHtml(faultTitle(fv.fault_id))}</strong>
              <p class="fault-reason">${escapeHtml(fv.reason || "")}</p>
            </div>
            <div class="fault-meta">
              <span class="${vb.cls}">${vb.text}</span>
              <span class="fault-conf">${Math.round(Number(fv.confidence || 0) * 100)}% conf</span>
              ${disabledBadge}
            </div>
          </div>
        `;
      }
      html += `</div>`;
    }

    // Every LLM submission with model, verdict, reason, confidence, contradictions.
    html += `<h3 class="sub-block-head">LLM Submissions <span class="count-tag">${subs.length}</span></h3>`;
    if (subs.length === 0) {
      const msg = label?.source === "human"
        ? "This label was entered directly by a human; there are no LLM votes on it."
        : "No LLM submissions have been recorded on this label yet.";
      html += `<p class="empty-inline">${escapeHtml(msg)}</p>`;
    } else {
      html += `<div class="submission-list">`;
      subs.forEach((sub, idx) => {
        const subFaults = Array.isArray(sub.faults) ? sub.faults : [];
        const contradictions = Array.isArray(sub.contradictions) ? sub.contradictions : [];
        const ovBadge = sub.overall === "good"
          ? `<span class="badge ok">Verdict: Good</span>`
          : `<span class="badge warn">Verdict: ${escapeHtml(sub.overall === "needs_work" ? "Needs Work" : sub.overall || "--")}</span>`;
        const boundsBadge = sub.boundaries_ok === false
          ? `<span class="badge error">Boundaries flagged</span>` : "";

        html += `
          <div class="submission-card">
            <div class="submission-head">
              <div class="detail-badges">
                <span class="submission-model">${escapeHtml(sub.model || sub.actor || `submission ${idx + 1}`)}</span>
                <span class="badge neutral">${escapeHtml(sub.actor || "agent")}</span>
                ${boundsBadge}
              </div>
              <div class="detail-badges">
                ${ovBadge}
                <span class="mono feed-time">${formatClockTime(sub.submitted_at_ms)}</span>
              </div>
            </div>
            <div class="submission-faults">
        `;
        if (subFaults.length === 0) {
          html += `<p class="contradiction-empty">Overall verdict: ${escapeHtml(sub.overall || "--")} (no per-fault verdict entries in this submission).</p>`;
        }
        for (const f of subFaults) {
          const vb = verdictBadgeInfo(f.verdict);
          html += `
            <div class="submission-fault-line">
              <div class="submission-fault-top">
                <div class="detail-badges">
                  <strong>${escapeHtml(faultTitle(f.fault_id))}</strong>
                  <span class="mono fault-conf">${escapeHtml(f.fault_id)}</span>
                </div>
                <div class="detail-badges">
                  <span class="${vb.cls}">Verdict: ${vb.text}</span>
                  <span class="fault-conf">${Math.round(Number(f.confidence || 0) * 100)}% confidence</span>
                </div>
              </div>
              <p class="fault-reason">Reason: ${escapeHtml(f.reason || "(none given)")}</p>
            </div>
          `;
        }
        html += `</div>`;
        if (contradictions.length > 0) {
          html += `
            <div class="contradiction-box">
              <strong>Contradictions with code metrics:</strong>
              <ul>${contradictions.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>
            </div>
          `;
        } else {
          html += `<p class="contradiction-empty">Contradictions with code metrics: none.</p>`;
        }
        if (sub.notes) {
          html += `<p class="fault-reason submission-note">Reviewer note: ${escapeHtml(sub.notes)}</p>`;
        }
        html += `</div>`;
      });
      html += `</div>`;
    }

    // Disputed (or any label when unlocked) Resolve (Human Override) action.
    if (label && (item.status === "disputed" || state.labelManualOverride)) {
      const unlocked = state.labelManualOverride;
      html += `
        <div class="resolve-panel" aria-label="Resolve label with human override">
          <div class="resolve-head">
            <h3>Resolve Dispute</h3>
            <span class="badge ${unlocked ? "ok" : "warn"}">${unlocked ? "Manual Override unlocked" : "Manual Override required"}</span>
          </div>
          <p class="resolve-hint field-help">${unlocked
            ? "Set the final human verdict. This updates status and quality immediately while preserving all agent votes for calibration."
            : "This label is disputed by agents. Unlock Manual Override above to settle it with a human decision."}</p>
          <div class="resolve-grid">
            <div class="field">
              <label for="resolveOverall">Final form verdict</label>
              <select id="resolveOverall" ${unlocked ? "" : "disabled"}>
                <option value="good" ${label.quality === "good" ? "selected" : ""}>Good</option>
                <option value="needs_work" ${label.quality !== "good" ? "selected" : ""}>Needs Work</option>
              </select>
            </div>
            <div class="field">
              <label for="resolveStatus">New label status</label>
              <select id="resolveStatus" ${unlocked ? "" : "disabled"}>
                <option value="accepted" selected>Accepted (used for training)</option>
                <option value="gold">Gold (expert-verified)</option>
              </select>
            </div>
            <div class="field field-full">
              <label for="resolveNotes">Human decision note (optional)</label>
              <input type="text" id="resolveNotes" placeholder="Why this dispute is settled this way" ${unlocked ? "" : "disabled"} />
            </div>
          </div>
          <div class="action-row">
            <button type="button" id="btnResolveLabel" class="btn btn-primary btn-sm" ${unlocked && !state.resolvingLabel ? "" : "disabled"}>Resolve (Human Override)</button>
            ${!unlocked ? `<span class="field-help">Unlock Manual Override to enable</span>` : ""}
          </div>
          <div id="resolveError" class="inline-banner error hidden" role="alert"></div>
        </div>
      `;
    }

    container.innerHTML = html;

    // Wire image fallbacks (also handle already-failed cached loads).
    container.querySelectorAll("[data-card-img]").forEach((img) => {
      const key = img.dataset.cardImg;
      const fallback = container.querySelector(`[data-card-fallback="${key}"]`);
      const link = img.closest("a");
      const showFallback = () => {
        img.classList.add("hidden");
        if (link) link.classList.add("hidden");
        if (fallback) fallback.classList.remove("hidden");
      };
      img.addEventListener("error", showFallback);
      if (img.complete && img.naturalWidth === 0) showFallback();
    });

    const resolveBtn = $("btnResolveLabel");
    if (resolveBtn) {
      if (!state.labelManualOverride) {
        setElementLockTip(resolveBtn, true, "Unlock Manual Override to resolve labels");
      }
      resolveBtn.addEventListener("click", () => resolveSelectedLabel(label));
    }
  }

  async function resolveSelectedLabel(label) {
    if (!state.labelManualOverride || state.resolvingLabel || !label) return;
    const overall = $("resolveOverall")?.value || "good";
    const status = $("resolveStatus")?.value || "accepted";
    const notes = $("resolveNotes")?.value.trim() || "";
    const btn = $("btnResolveLabel");
    showInlineBanner("resolveError", "");
    state.resolvingLabel = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Resolving...";
    }
    try {
      await api(`/api/labels/${encodeURIComponent(label.label_id)}/resolve`, {
        method: "POST",
        body: JSON.stringify({ overall, status, notes }),
      });
      showToast(`Label resolved as ${status}.`, "ok");
      await refreshLabelMonitor();
      fetchAgentLog();
    } catch (err) {
      showInlineBanner("resolveError", `Resolve failed: ${err.message}`, "error");
      if (btn) {
        btn.textContent = "Resolve (Human Override)";
        btn.disabled = !state.labelManualOverride;
      }
    } finally {
      state.resolvingLabel = false;
    }
  }

  function renderCalibration() {
    const content = $("calibrationContent");
    const badge = $("calibrationBadge");
    if (!content || !badge) return;

    if (state.calibrationError) {
      badge.className = "badge error";
      badge.textContent = "Load error";
      content.innerHTML = `
        <div class="calibration-empty">
          <p>Could not read the calibration report.</p>
          <p class="field-help calibration-subnote">${escapeHtml(state.calibrationError)}</p>
        </div>
      `;
      return;
    }

    const report = state.calibrationReport;
    if (!report) {
      const goldCount = Number(state.labelQueueSummary?.gold || 0);
      badge.className = "badge neutral";
      badge.textContent = "Not run";
      content.innerHTML = `
        <div class="calibration-empty">
          <p>Calibration has not been run yet.</p>
          <p class="field-help calibration-subnote">Calibration compares agent submissions against expert gold labels per fault (accuracy and Cohen's kappa) and turns off auto-labeling for faults below the kappa threshold.</p>
          <div class="calibration-cmd-row"><code class="next-action-command mono">motions label calibrate</code></div>
          <p class="field-help calibration-subnote">Gold labels currently in project: ${goldCount}. This panel updates automatically once a report exists.</p>
        </div>
      `;
      return;
    }

    const metrics = Array.isArray(report.metrics) ? report.metrics : [];
    badge.className = report.applied ? "badge ok" : "badge neutral";
    badge.textContent = report.applied ? "Applied to rubrics" : "Evaluated";

    let html = `
      <div class="calibration-meta">
        <span>Generated: <span class="mono">${report.generated_at_ms ? formatClockTime(report.generated_at_ms) : "--"}</span></span>
        <span>Kappa threshold: <span class="mono">${Number(report.kappa_threshold ?? 0).toFixed(2)}</span></span>
        <span>Min samples: <span class="mono">${Number(report.min_samples ?? 0)}</span></span>
        <span>Gold labels: <span class="mono">${Number(report.total_gold_labels ?? 0)}</span></span>
        <span>Check reps: <span class="mono">${Number(report.check_reps ?? 0)}</span></span>
        <span>Tune reps: <span class="mono">${Number(report.tune_reps ?? 0)}</span></span>
      </div>
    `;
    if (Array.isArray(report.warnings) && report.warnings.length > 0) {
      html += `<div class="contradiction-box calibration-warn-box">${report.warnings.map((w) => `<div>${escapeHtml(w)}</div>`).join("")}</div>`;
    }

    if (metrics.length === 0) {
      html += `<p class="empty-inline">Calibration report contains no fault metrics yet.</p>`;
    } else {
      html += `
        <div class="table-wrap">
          <table class="calibration-table">
            <thead>
              <tr>
                <th>Exercise</th>
                <th>Fault</th>
                <th class="num">Evaluated</th>
                <th class="num">Accuracy</th>
                <th class="num">Cohen's Kappa</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
      `;
      for (const m of metrics) {
        const enabled = Boolean(m.recommended_enabled);
        const fLabel = m.fault_id === "overall" ? "Overall quality" : String(m.fault_id || "").replaceAll("_", " ");
        const kindTag = m.decided_by === "code" ? `<span class="badge neutral">code</span>` : "";
        html += `
          <tr>
            <td>${escapeHtml(formatExercise(m.exercise_id))}</td>
            <td>
              <div>${escapeHtml(fLabel)}</div>
              <div class="cal-fault-id mono">${escapeHtml(m.fault_id)}${m.kind === "fault" && m.fault_id !== "overall" ? "" : " · overall metric"}</div>
            </td>
            <td class="num">${Number(m.n_evaluated) || 0}</td>
            <td class="num">${(Number(m.accuracy || 0) * 100).toFixed(1)}%</td>
            <td class="num">${Number(m.cohen_kappa || 0).toFixed(3)}</td>
            <td>
              <span class="${enabled ? "badge ok" : "badge warn"}" title="${enabled ? "Fault passes the kappa threshold for LLM labeling" : "Below kappa threshold or insufficient samples; ignored for agent labels in training"}">${enabled ? "Enabled" : "Disabled"}</span>
              ${kindTag}
            </td>
          </tr>
        `;
      }
      html += `</tbody></table></div>`;
    }
    content.innerHTML = html;
  }

  // ---------- Settings: Read-only by default + Manual Edit ----------
  function applySettingsLock() {
    const unlockBtn = $("btnSettingsManualEdit");
    if (!unlockBtn) return;
    const unlocked = Boolean(state.settingsManualEdit);
    unlockBtn.setAttribute("aria-pressed", String(unlocked));
    unlockBtn.title = unlocked ? "Lock Settings (back to agent-managed)" : "Unlock settings for emergency manual edits";

    const banner = $("settingsLockBanner");
    const text = $("settingsLockText");
    if (banner) banner.classList.toggle("unlocked", unlocked);
    if (text) {
      text.textContent = unlocked
        ? "Manual Edit unlocked. Saved changes apply immediately to agent jobs and training. Click Manual Edit again to relock."
        : "Settings are managed by AI agents. Unlock Manual Edit for emergency changes.";
    }

    const panel = $("panel-settings");
    if (!panel) return;
    const modelsCount = (state.index?.models || []).length;

    panel.querySelectorAll("input, select").forEach((el) => {
      if (el.id === "activeModelSelect") {
        el.disabled = !unlocked || modelsCount === 0;
      } else {
        el.disabled = !unlocked;
      }
    });

    panel.querySelectorAll("button").forEach((btn) => {
      if (btn.id === "btnSettingsManualEdit" || btn.classList.contains("settings-nav-item")) return;
      if (!unlocked) {
        btn.disabled = true;
      } else if (btn.closest("#downloadableModelsList")) {
        btn.disabled = Boolean(state.downloadingModelId);
      } else if (btn.id === "btnSaveSettings") {
        btn.disabled = state.settingsSaving || !state.settings;
      } else if (btn.id === "btnRegisterModel") {
        btn.disabled = state.registerSubmitting;
      } else {
        btn.disabled = false;
      }
    });
  }

  // Wire monitor controls and toggles.
  $("btnTrainingManualOverride").addEventListener("click", () => {
    state.trainingManualOverride = !state.trainingManualOverride;
    updateWorkflowState();
    applyTrainingManualLock();
  });

  $("btnRefreshPipelineStatus").addEventListener("click", async () => {
    const btn = $("btnRefreshPipelineStatus");
    btn.disabled = true;
    await fetchPipelineStatus();
  });

  $("btnRefreshAgentLog").addEventListener("click", () => {
    fetchAgentLog();
  });

  $("btnLabelManualOverride").addEventListener("click", () => {
    state.labelManualOverride = !state.labelManualOverride;
    applyLabelManualLock();
  });

  $("btnRefreshLabelMonitor").addEventListener("click", async () => {
    await refreshLabelMonitor();
  });

  $("btnRefreshCalibration").addEventListener("click", () => {
    refreshCalibration();
  });

  document.querySelectorAll("#labelStatusFilters [data-label-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.labelStatusFilter = btn.dataset.labelFilter || "all";
      renderLabelBrowser();
    });
  });

  $("btnSettingsManualEdit").addEventListener("click", () => {
    state.settingsManualEdit = !state.settingsManualEdit;
    applySettingsLock();
  });

  // ==================== HELPERS ====================
  function engineTagLabel(engine) {
    return engine === "onnx" ? "Trained ONNX" : "Angle Rules";
  }

  function escapeHtml(s) {
    return String(s ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function formatExercise(id) {
    const map = { squat: "Squat", glute_bridge: "Glute Bridge", bird_dog: "Bird-Dog" };
    return map[id] || id;
  }

  function formatModelName(id) {
    const map = {
      baseline_1_rust_angle_rules: "Rust Angle Rules",
      baseline_2_supervised_tcn: "Supervised TCN",
      candidate_3a_jepa_sigreg: "JEPA (SIGReg)",
      candidate_3b_mae: "Masked Autoencoder (MAE)",
    };
    return map[id] || id;
  }

  function checkSvg() {
    return `<svg class="icon" style="color:var(--color-pass-ink)" viewBox="0 0 16 16" fill="none" aria-label="Extracted"><path d="m3.5 8.5 3 3 6-6.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  }

  function emptyDashSvg() {
    return `<svg class="icon" style="color:var(--color-ink-secondary)" viewBox="0 0 16 16" fill="none" aria-label="Pending"><path d="M4.5 8h7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/></svg>`;
  }

  function trashSvg() {
    return `<svg class="icon" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="M3 4.5h10M6.2 4.5V3h3.6v1.5M5 4.5l.6 8.5h4.8l.6-8.5" stroke="currentColor" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  }

  // ==================== DESKTOP KEYBOARD SHORTCUTS ====================
  document.addEventListener("keydown", (e) => {
    const active = document.activeElement;
    const isEditable = Boolean(active) && (
      active.tagName === "INPUT" ||
      active.tagName === "TEXTAREA" ||
      active.tagName === "SELECT" ||
      active.isContentEditable
    );
    const key = (e.key || "").toLowerCase();
    const isSidebarShortcut = (e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && key === "b";
    if (isSidebarShortcut) {
      e.preventDefault();
      toggleSidebar();
      return;
    }
    const isSaveShortcut = (e.ctrlKey || e.metaKey) && !e.altKey && key === "s";

    if (isSaveShortcut && state.activeTab === "settings") {
      e.preventDefault();
      $("btnSaveSettings").click();
      return;
    }

    if (isEditable) return;

    if (e.altKey && !e.ctrlKey && !e.metaKey) {
      const keyMap = { "1": "testing", "2": "training", "3": "labeling", "4": "settings" };
      const codeMap = { Digit1: "testing", Digit2: "training", Digit3: "labeling", Digit4: "settings" };
      const targetTab = codeMap[e.code] || keyMap[e.key];
      if (targetTab) {
        e.preventDefault();
        setActiveTab(targetTab);
      }
      return;
    }

    if (e.ctrlKey || e.metaKey || e.altKey) return;

    if (state.activeTab === "testing") {
      if (e.key === " " || e.code === "Space") {
        e.preventDefault();
        $("btnTogglePlay").click();
      }
    } else if (state.activeTab === "labeling" && state.labelManualOverride) {
      if (e.key === " " || e.code === "Space") {
        e.preventDefault();
        $("btnLabelTogglePlay").click();
      } else if (e.key === "[") {
        e.preventDefault();
        $("btnMarkStart").click();
      } else if (e.key === "]") {
        e.preventDefault();
        $("btnMarkEnd").click();
      }
    }
  });

  // ==================== BOOT ====================
  applyTrainingManualLock();
  applyLabelManualLock();
  applySettingsLock();

  const initialTab = normalizeTabFromHash(location.hash) || "testing";
  setActiveTab(initialTab, false);
  refreshHealth();
  refreshIndex();
  refreshBenchmark();
  loadSettings();

  // Live auto-refresh only while the matching monitor view is on screen.
  setInterval(() => {
    if (state.activeTab === "training") {
      fetchPipelineStatus();
      fetchAgentLog();
    } else if (state.activeTab === "labeling") {
      const active = document.activeElement;
      const typingInDetail = Boolean(active && active.closest && active.closest("#repDetailContent"));
      if (!typingInDetail && !state.resolvingLabel) {
        refreshLabelQueueSummary();
        refreshRepBrowserData();
        refreshCalibration();
      }
    }
  }, 4000);
})();
