// Offline, zero-dependency UI controller for motions-lab (internal training & evaluation).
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
    trainingRuns: [],
    activeRunId: null,
    promotingRunId: null,
    downloadableModels: [],
    downloadingModelId: null,
    settings: null,
    settingsDirty: false,
    stepWasDone: {},
    stepManualState: {},
    trainingManualOverride: false,
    stepTakeover: {},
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
    wsActivity: null,
    activityConnected: false,
    activityReconnectTimer: null,
    activityReconnectDelayMs: 500,
    activeJobs: {},
    watchedJobId: null,
    recentStepActivity: {},
    prevPipelineDone: {},
    justDoneSteps: {},
    activeLeasesByRep: {},
    recentlyUpdatedReps: {},
    refreshDebounceTimers: {},
    liveExpiryTimer: null,
    showTechDetails: false,
    followLiveStage: true,
    selectedStationId: null,
    theaterMediaTab: "grid",
    theaterRepId: null,
    labelFollowLive: true,
    rubrics: [],
    activityDrawerOpen: false,
    calibrationDrawerOpen: false,
    selectedCanvasNode: null,
    selectedStageVideoId: null,
    activePrefTab: "pref-env",
    dirtyPrefTabs: new Set(),
    activityFilter: "all",
    activityShowPaths: false,
    activityShowLogs: false,
    step2ImportMode: "upload",
    step6ManualClipOpen: false,
    step2ImportOpen: null,
    step6AutolabelOpen: false,
    agentHandoffOpen: false,
    environment: {},
    configuredApiKeyEnvs: [],
    stepFeedback: {},
    bundleVerifyResult: null,
    bundleVerifyError: null,
    bundleVerifyBusy: false,
    bundleLoadBusy: false,
    trainingSubTab: "overview",
    trPromptPreset: null,
    trChecksExpanded: false,
    trDatasetPanel: null,
    trDatasetExerciseFilter: "all",
    trDatasetSplitFilter: "all",
    trDatasetEditMode: false,
    trModelsOptionsOpen: false,
    trModelsEditMode: false,
    trReviewHandoffOpen: false,
    dotsPreview: { videoId: null, table: null, summary: null },
    confirmActionKey: null,
    confirmActionTimer: null,
    repGalleryFilter: "all",
    testingPaused: false,
    testingSpeed: 1,
    testingLoop: false,
    testingShowSkeleton: true,
    testingActiveVideoId: null,
    testingAutoPlayAfterJob: null,
    testingUploading: false,
  };

  const MANAGED_LOCK_TOOLTIP = "Turn on 'Do this step myself' on this step to edit records directly";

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
    if (!region) return;
    while (region.children.length >= 3) {
      region.firstElementChild?.remove();
    }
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
    if (h === "training/labeling" || h === "training/review" || h === "training/labels") return "labeling";
    if (h === "training" || h.startsWith("training/")) return "training";
    if (["testing", "training", "labeling", "settings"].includes(h)) return h;
    return null;
  }

  function normalizeTrainingStepFromHash(rawHash) {
    const h = String(rawHash || "").replace(/^#/, "").trim().toLowerCase();
    if (h === "labeling" || h === "training/labeling" || h === "training/review" || h === "training/labels") return "labels";
    if (h.startsWith("training/")) {
      const sub = h.slice("training/".length);
      if (sub === "overview" || sub === "dataset" || sub === "models") return sub;
      if (STEP_ORDER.includes(sub)) return sub;
    }
    return null;
  }

  function setActiveTab(name, updateHash = true) {
    const goStep6 = name === "labeling";
    const allowed = new Set(["testing", "training", "settings"]);
    const target = goStep6 ? "training" : (allowed.has(name) ? name : "testing");
    if (state.activeTab === "testing" && target !== "testing" && state.playing) stopPlayback();
    if (state.activeTab === "training" && target !== "training" && state.labelPlaying) stopLabelPlayback();
    state.activeTab = target;
    const hashStep = normalizeTrainingStepFromHash(location.hash);
    if (goStep6) {
      state.followLiveStage = false;
      state.selectedStationId = "labels";
      state.trainingSubTab = "review";
    } else if (target === "training" && hashStep && updateHash === false) {
      state.followLiveStage = false;
      if (hashStep === "overview" || hashStep === "dataset" || hashStep === "models") {
        state.trainingSubTab = hashStep;
      } else {
        state.selectedStationId = hashStep;
        if (hashStep === "labels") state.trainingSubTab = "review";
        else if (hashStep === "trained" || hashStep === "bundle") state.trainingSubTab = "models";
        else {
          state.trainingSubTab = "dataset";
          if (hashStep === "seeing_model") state.trDatasetPanel = "model";
          else if (hashStep === "videos") state.trDatasetPanel = "import";
          else state.trDatasetPanel = "prep";
        }
      }
    }
    const shell = $("appShell");
    if (shell) shell.dataset.view = target;
    for (const btn of tabButtons) {
      const isActive = btn.dataset.tab === target;
      btn.classList.toggle("active", isActive);
      btn.classList.remove("has-active-child");
      btn.setAttribute("aria-selected", String(isActive));
      btn.tabIndex = isActive ? 0 : -1;
    }
    document.querySelectorAll(".page").forEach((panel) => {
      const isMatch = panel.id === `panel-${target}`;
      panel.classList.toggle("active", isMatch);
      panel.hidden = !isMatch;
    });
    if (updateHash) {
      const hashTarget = target === "training" && state.trainingSubTab && state.trainingSubTab !== "overview"
        ? `#training/${state.trainingSubTab}`
        : `#${target}`;
      if (location.hash !== hashTarget) history.replaceState(null, "", hashTarget);
    }
    if (target === "training") {
      fetchPipelineStatus();
      fetchAgentLog();
      refreshLabelQueueSummary();
      refreshRepBrowserData();
      refreshCalibration();
      requestAnimationFrame(() => {
        renderFlowBoard();
        renderTheater();
      });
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

  // ==================== SETTINGS CATEGORY NAVIGATION (SINGLE-TAB) ====================
  function prefersReducedMotion() {
    return Boolean(window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches);
  }

  function updateSettingsTabDirtyDots() {
    document.querySelectorAll(".pref-dirty-dot[data-dirty-for]").forEach((dot) => {
      const target = dot.dataset.dirtyFor;
      dot.classList.toggle("hidden", !state.dirtyPrefTabs.has(target));
    });
  }

  function selectSettingsTab(targetId) {
    const validIds = ["pref-env", "pref-models", "pref-bundle", "pref-bridge", "pref-tracker"];
    const nextId = validIds.includes(targetId) ? targetId : "pref-env";
    state.activePrefTab = nextId;

    document.querySelectorAll(".settings-nav-item[data-pref-target]").forEach((item) => {
      const isActive = item.dataset.prefTarget === nextId;
      item.classList.toggle("active", isActive);
      item.setAttribute("aria-selected", String(isActive));
      item.tabIndex = isActive ? 0 : -1;
      if (isActive) item.setAttribute("aria-current", "true");
      else item.removeAttribute("aria-current");
    });

    validIds.forEach((id) => {
      const sec = $(id);
      if (!sec) return;
      const isMatch = id === nextId;
      sec.hidden = !isMatch;
      sec.classList.toggle("is-active-pref", isMatch);
    });

    const lockBanner = $("settingsLockBanner");
    if (lockBanner) {
      lockBanner.classList.toggle("hidden", nextId === "pref-env");
    }

    const isEnvTab = nextId === "pref-env";
    const isFormTab = nextId === "pref-bundle" || nextId === "pref-bridge" || nextId === "pref-tracker";
    const manualBtn = $("btnSettingsManualEdit");
    const resetBtn = $("btnResetSettings");
    const saveBtn = $("btnSaveSettings");
    const dirtyBadge = $("settingsDirtyBadge");
    if (manualBtn) manualBtn.classList.toggle("hidden", isEnvTab);
    if (resetBtn) resetBtn.classList.toggle("hidden", !isFormTab);
    if (saveBtn) saveBtn.classList.toggle("hidden", !isFormTab && !state.settingsDirty);
    if (dirtyBadge) dirtyBadge.classList.toggle("hidden", !isFormTab && !state.settingsDirty);

    const pane = document.querySelector(".settings-detail");
    if (pane) pane.scrollTop = 0;
  }

  function setActivePrefNav(targetId) {
    selectSettingsTab(targetId);
  }

  function scrollPaneToElement(pane, target, offset = 0, smooth = true) {
    if (!pane || !target) return;
    const top = target.getBoundingClientRect().top - pane.getBoundingClientRect().top + pane.scrollTop - offset;
    pane.scrollTo({ top: Math.max(0, top), behavior: smooth && !prefersReducedMotion() ? "smooth" : "auto" });
  }

  function scrollSettingsTo(targetId) {
    selectSettingsTab(targetId);
  }

  const settingsNavItems = [...document.querySelectorAll(".settings-nav-item[data-pref-target]")];
  settingsNavItems.forEach((item, idx) => {
    item.addEventListener("click", () => {
      selectSettingsTab(item.dataset.prefTarget);
    });
    item.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const forward = e.key === "ArrowDown";
        const nextIdx = (idx + (forward ? 1 : settingsNavItems.length - 1)) % settingsNavItems.length;
        settingsNavItems[nextIdx].focus();
        selectSettingsTab(settingsNavItems[nextIdx].dataset.prefTarget);
      } else if (e.key === "Home" || e.key === "End") {
        e.preventDefault();
        const next = e.key === "Home" ? settingsNavItems[0] : settingsNavItems[settingsNavItems.length - 1];
        next.focus();
        selectSettingsTab(next.dataset.prefTarget);
      }
    });
  });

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
    const engine = $("testEngine")?.value || "onnx";

    const sidebarState = $("sidebarBundleState");
    if (sidebarState) sidebarState.textContent = loaded ? "Ready" : "Not trained";

    const pill = $("trainedModelPill");
    if (pill) {
      if (engine === "baseline") {
        pill.textContent = "Angle Rules";
        pill.className = "badge accent";
      } else {
        pill.textContent = loaded ? "Trained model ready" : "No trained model";
        pill.className = `badge ${loaded ? "ok" : "neutral"}`;
      }
    }

    const summaryBadge = $("testModelSummaryBadge");
    if (summaryBadge) {
      if (engine === "baseline") {
        summaryBadge.textContent = "Angle Rules";
        summaryBadge.className = "badge accent";
      } else {
        summaryBadge.textContent = loaded ? "ONNX Ready" : "No bundle";
        summaryBadge.className = `badge ${loaded ? "ok" : "neutral"}`;
      }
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

    syncTestingIdleState();

    const testBtn = $("btnGoTestingTrained");
    if (testBtn) testBtn.disabled = !loaded;
  }

  function syncTestingIdleState() {
    const loaded = Boolean(state.bundleLoaded);
    const engine = $("testEngine")?.value || "onnx";
    const needsBundle = engine === "onnx" && !loaded;
    const videos = [...(state.index?.testing_videos || []), ...(state.index?.videos || [])];
    const readyVideos = videos.filter((v) => Boolean(v.dot_table_path));

    const titleEl = $("stageIdleTitle");
    const copyEl = $("stageIdleCopy");
    const pickBtn = $("btnStagePickFile");
    const tryBaselineBtn = $("btnTestingTryBaseline");
    const goTrainBtn = $("btnTestingGoTraining");
    const reloadBtn = $("btnTestingReloadBundle");

    if (needsBundle) {
      if (titleEl) titleEl.textContent = "No trained model loaded yet";
      if (copyEl) {
        copyEl.textContent =
          "Run the 8-step Training pipeline to export your ONNX model — or try built-in Angle Rules right now on any local clip.";
      }
      if (tryBaselineBtn) {
        tryBaselineBtn.classList.remove("hidden");
        tryBaselineBtn.className = "btn btn-primary btn-sm";
      }
      if (goTrainBtn) {
        goTrainBtn.classList.remove("hidden");
        goTrainBtn.className = "btn btn-secondary btn-sm";
      }
      if (reloadBtn) reloadBtn.classList.add("hidden");
      if (pickBtn) {
        pickBtn.classList.remove("hidden");
        pickBtn.className = "btn btn-secondary btn-sm";
      }
    } else if (readyVideos.length > 0) {
      if (titleEl) titleEl.textContent = "Ready to test your clip";
      if (copyEl) {
        copyEl.textContent =
          "Click Start above (or press Space) to watch skeleton tracking, rep counts, and form feedback — or drop another video here.";
      }
      if (pickBtn) {
        pickBtn.classList.remove("hidden");
        pickBtn.className = "btn btn-secondary btn-sm";
      }
      if (tryBaselineBtn) tryBaselineBtn.classList.add("hidden");
      if (goTrainBtn) goTrainBtn.classList.add("hidden");
      if (reloadBtn) reloadBtn.classList.add("hidden");
    } else {
      if (titleEl) titleEl.textContent = "Drop a local video to test";
      if (copyEl) {
        copyEl.textContent =
          "Choose or drop a video clip from this computer. Videos stay strictly on-device and never leave your machine.";
      }
      if (pickBtn) {
        pickBtn.classList.remove("hidden");
        pickBtn.className = "btn btn-primary btn-sm";
      }
      if (tryBaselineBtn) tryBaselineBtn.classList.add("hidden");
      if (goTrainBtn) goTrainBtn.classList.remove("hidden");
      if (reloadBtn) reloadBtn.classList.add("hidden");
    }
  }

  async function refreshHealth() {
    try {
      const h = await api("/api/health");
      state.bundleLoaded = Boolean(h.bundle_loaded);
      state.bundleInfo = h.bundle_info || null;
      state.activeRunId = h.active_run_id || null;
      $("healthDot").className = `status-dot ${h.bundle_loaded ? "ok" : "warn"}`;
      $("healthText").textContent = `Bridge v${h.bridge_version} · ${h.bundle_loaded ? "ONNX ready" : "Bundle unloaded"}`;
      const appVerEl = $("envAppVer");
      if (appVerEl) appVerEl.textContent = h.version ? `v${h.version}` : "--";
      const envState = $("envBundleState");
      if (envState) envState.textContent = state.bundleLoaded ? "Loaded & verified" : "Not loaded";
      const env = h.environment || {};
      state.environment = env;
      state.configuredApiKeyEnvs = Array.isArray(h.configured_api_key_envs) ? h.configured_api_key_envs : [];
      const ffmpegEl = $("envFfmpegState");
      if (ffmpegEl) {
        const ffOk = Boolean(env.ffmpeg_available);
        const fpOk = env.ffprobe_available !== false && ffOk;
        if (ffOk && fpOk) {
          ffmpegEl.textContent = `Ready (${env.ffmpeg_path || "bundled / on PATH"})`;
        } else if (ffOk) {
          ffmpegEl.textContent = `ffmpeg ready, ffprobe missing (${env.ffmpeg_path || "on PATH"})`;
        } else {
          ffmpegEl.textContent = "Missing — install ffmpeg + ffprobe for video extraction";
        }
      }
      const pyEl = $("envPythonState");
      const pyBtn = $("btnSetupPythonEnv");
      if (pyEl) {
        if (env.python_training_ready) {
          const ver = env.python_version ? `Python ${env.python_version}` : "Ready";
          pyEl.textContent = `Ready · ${ver} (${env.python_path || "training/.venv"})`;
          pyEl.title = "";
        } else if (env.python_issue) {
          pyEl.title = env.python_issue;
          pyEl.textContent = env.python_issue.startsWith("Python training venv not created yet")
            ? "Not created yet"
            : env.python_issue.replaceAll("`", "");
        } else {
          pyEl.textContent = "Not configured (needed for Step 7 training)";
          pyEl.title = "";
        }
      }
      if (pyBtn) {
        pyBtn.textContent = env.python_training_ready ? "Repair / Update" : "Set Up Python Env";
      }
      const gpuRow = $("envGpuRow");
      const gpuEl = $("envGpuState");
      if (gpuRow && gpuEl) {
        const hasGpu = Boolean(env.gpu_name);
        gpuRow.hidden = !hasGpu;
        if (hasGpu) {
          gpuEl.textContent = env.gpu_available
            ? `${env.gpu_name} (active)`
            : `${env.gpu_name} (detected — run Set Up Python Env for CUDA)`;
        }
      }
      const cliPathEl = $("envCliPathState");
      if (cliPathEl) {
        const verTag = h.version ? ` · v${h.version}` : "";
        if (env.motions_cli_on_path) {
          cliPathEl.textContent = `Ready${verTag} (${env.motions_cli_path || "on PATH"})`;
        } else if (env.motions_cli_available) {
          cliPathEl.textContent = "Installed (not on PATH yet)";
        } else {
          cliPathEl.textContent = "Not installed (optional — separate CLI download)";
        }
      }
      const mcpHttpEl = $("envMcpHttpUrl");
      if (mcpHttpEl) {
        mcpHttpEl.textContent = env.mcp_http_url || `${location.origin}/mcp`;
      }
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
      populateSourceSelect(data.videos || [], data.testing_videos || []);
      populateLabelSourceSelect(data.videos || []);
      updateWorkflowState();
      renderFlowBoard();
      renderTheater();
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
    if (!tbody) return;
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
    const countEl = $("videosCount");
    if (countEl) countEl.textContent = String(videos.length);
    const tbody = $("videosTbody");
    if (!tbody) return;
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

  async function downloadSeeingModel(modelId, opts = {}) {
    if (!state.settingsManualEdit && !opts.skipLockCheck) {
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

    state.activeJobs[jobId] = {
      ...(state.activeJobs[jobId] || {}),
      job_id: jobId,
      kind: "download_model",
      step_id: "seeing_model",
      status: "queued",
      progress: 0,
      logs: [],
      startedByUi: true,
    };
    state.watchedJobId = jobId;
    setJobButtonsDisabled(true);
    renderJobDock();
    syncLiveIndicators();
    if (!state.activityConnected) {
      $("jobLogs").textContent = "";
      $("jobProgress").style.transform = "scaleX(0.05)";
      $("jobStatusBadge").className = "badge warn";
      $("jobStatusBadge").textContent = "Running";
    }
    $("modelDownloadProgress").style.transform = "scaleX(0.05)";
    $("modelDownloadPct").textContent = "0%";
    $("modelDownloadStatus").textContent = `Downloading ${modelLabel}...`;

    const finish = (ok, message) => {
      if (settled) return;
      settled = true;
      state.downloadingModelId = null;
      if ($("modelDownloadWrap")) $("modelDownloadWrap").classList.add("hidden");
      setJobButtonsDisabled(hasRunningJob());
      if (!state.activityConnected) {
        $("jobStatusBadge").className = `badge ${ok ? "ok" : "error"}`;
        $("jobStatusBadge").textContent = ok ? "Succeeded" : "Failed";
      }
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
      const prevJob = state.activeJobs[jobId] || {};
      const nextLogs = Array.isArray(prevJob.logs) ? prevJob.logs.slice(-199) : [];
      if (data.line) nextLogs.push(data.line);
      state.activeJobs[jobId] = {
        ...prevJob,
        job_id: jobId,
        kind: "download_model",
        step_id: "seeing_model",
        status: data.status || prevJob.status || "running",
        progress: pct,
        logs: nextLogs,
      };
      const mp = $("modelDownloadProgress");
      if (mp) mp.style.transform = `scaleX(${pct})`;
      const mpPct = $("modelDownloadPct");
      if (mpPct) mpPct.textContent = `${Math.round(pct * 100)}%`;
      if (!state.activityConnected) {
        $("jobProgress").style.transform = `scaleX(${pct})`;
        if (data.line) {
          $("jobLogs").textContent += `${data.line}\n`;
          $("jobLogs").scrollTop = $("jobLogs").scrollHeight;
        }
      }
      if (data.line && $("modelDownloadStatus")) {
        $("modelDownloadStatus").textContent = data.line;
      }
      if (state.activeTab === "training") {
        renderFlowBoard();
        renderTheater();
      }
      if (data.status === "succeeded") {
        if ($("modelDownloadProgress")) $("modelDownloadProgress").style.transform = "scaleX(1)";
        if ($("modelDownloadPct")) $("modelDownloadPct").textContent = "100%";
        finish(true, `${modelLabel} downloaded, verified, and ready to use.`);
      } else if (data.status === "failed" || data.status === "cancelled") {
        finish(
          false,
          data.status === "cancelled"
            ? "Seeing model download cancelled."
            : "Seeing model download failed — check Activity Log."
        );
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

  function parseTestingSource(val) {
    const raw = String(val || "");
    if (raw.startsWith("testvideo:")) {
      return { kind: "testing", id: raw.slice(10) };
    }
    if (raw.startsWith("video:")) {
      return { kind: "training", id: raw.slice(6) };
    }
    if (raw === "webcam") {
      return { kind: "webcam", id: null };
    }
    return { kind: "none", id: null };
  }

  function syncTestingDeleteButton() {
    const btn = $("btnDeleteTestVideo");
    if (!btn) return;
    const parsed = parseTestingSource($("sourceSelect")?.value);
    btn.classList.toggle("hidden", parsed.kind !== "testing");
  }

  function syncTestingExerciseForSelectedVideo() {
    const parsed = parseTestingSource($("sourceSelect")?.value);
    syncTestingDeleteButton();
    if (parsed.kind !== "testing" && parsed.kind !== "training") return;
    const list = parsed.kind === "testing"
      ? (state.index?.testing_videos || [])
      : (state.index?.videos || []);
    const v = list.find((x) => x.video_id === parsed.id);
    const exSel = $("testExercise");
    if (v && exSel && [...exSel.options].some((o) => o.value === v.exercise_id)) {
      exSel.value = v.exercise_id;
    }
  }

  function populateSourceSelect(videos, testingVideos = []) {
    const sel = $("sourceSelect");
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    const hasTesting = testingVideos.length > 0;
    const hasTraining = videos.length > 0;
    if (!hasTesting && !hasTraining) {
      const emptyOpt = document.createElement("option");
      emptyOpt.value = "";
      emptyOpt.textContent = "No videos yet — drop or add one";
      sel.appendChild(emptyOpt);
    } else {
      if (hasTesting) {
        const gTest = document.createElement("optgroup");
        gTest.label = "Testing clips (not in Training)";
        for (const v of testingVideos) {
          const opt = document.createElement("option");
          opt.value = `testvideo:${v.video_id}`;
          const suffix = v.dot_table_path ? "" : " — needs dots";
          opt.textContent = `${v.filename} · ${formatExercise(v.exercise_id)}${suffix}`;
          gTest.appendChild(opt);
        }
        sel.appendChild(gTest);
      }
      if (hasTraining) {
        const ready = videos.filter((v) => Boolean(v.dot_table_path));
        const pending = videos.filter((v) => !v.dot_table_path);
        const appendTraining = (list, parent, suffix) => {
          for (const v of list) {
            const opt = document.createElement("option");
            opt.value = `video:${v.video_id}`;
            opt.textContent = `${v.filename} · ${formatExercise(v.exercise_id)} (${v.person_id})${suffix}`;
            parent.appendChild(opt);
          }
        };
        const gTrain = document.createElement("optgroup");
        gTrain.label = "Training dataset";
        appendTraining(ready, gTrain, "");
        appendTraining(pending, gTrain, " — needs dots");
        sel.appendChild(gTrain);
      }
    }
    const camOpt = document.createElement("option");
    camOpt.value = "webcam";
    camOpt.textContent = "Webcam Preview (camera check only)";
    sel.appendChild(camOpt);

    if (prev && [...sel.options].some((o) => o.value === prev)) {
      sel.value = prev;
    } else {
      const firstReadyTest = testingVideos.find((v) => Boolean(v.dot_table_path));
      const firstReadyTrain = videos.find((v) => Boolean(v.dot_table_path));
      if (firstReadyTest) sel.value = `testvideo:${firstReadyTest.video_id}`;
      else if (firstReadyTrain) sel.value = `video:${firstReadyTrain.video_id}`;
      else if (hasTesting) sel.value = `testvideo:${testingVideos[0].video_id}`;
      else if (hasTraining) sel.value = `video:${videos[0].video_id}`;
      else sel.value = "";
    }
    syncTestingExerciseForSelectedVideo();
    syncTestingIdleState();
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
    if (tbody) tbody.innerHTML = `<tr class="skeleton-row"><td colspan="6"><span class="skeleton-line"></span></td></tr>`;
    try {
      const report = await api("/api/benchmark");
      const rows = report.results || [];
      state.benchmarkRows = rows;
      if (tbody) {
        tbody.innerHTML = "";
        if (rows.length === 0) {
          tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No benchmark results recorded yet.</td></tr>`;
        } else {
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
        }
      }
    } catch {
      state.benchmarkRows = [];
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No comparison results yet. Run Step 7 to train and compare models.</td></tr>`;
      }
    }
    updateWorkflowState();
    if (getTheaterStationId() === "trained") renderTheater();
  }

  async function refreshRuns() {
    try {
      const data = await api("/api/runs?limit=50");
      state.trainingRuns = Array.isArray(data.runs) ? data.runs : [];
      state.activeRunId = data.active_run_id || null;
    } catch {
      state.trainingRuns = [];
    }
    const curStation = getTheaterStationId();
    if (curStation === "trained" || curStation === "bundle") {
      renderTheater();
    }
    renderPipelineStatus();
  }

  async function promoteTrainingRun(runId) {
    if (!runId || state.promotingRunId) return;
    state.promotingRunId = runId;
    renderTheater();
    try {
      const res = await api(`/api/runs/${encodeURIComponent(runId)}/promote`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      showToast(
        `Promoted ${runId} to live bundle (${res.bundle_version || "loaded"}).`,
        "ok"
      );
      await Promise.all([
        refreshRuns(),
        refreshBenchmark(),
        refreshHealth(),
        fetchPipelineStatus(),
      ]);
    } catch (err) {
      showToast(`Promote failed: ${err.message}`, "error");
    } finally {
      state.promotingRunId = null;
      renderTheater();
    }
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
    const btnEx = $("btnExtractAll");
    const btnTr = $("btnRunTrain");
    if (disabled) {
      if (btnEx) btnEx.disabled = true;
      if (btnTr) btnTr.disabled = true;
    } else {
      updateWorkflowState();
    }
    if (state.activeTab === "training") renderTheater();
  }

  function watchJob(jobId, kind = null, stepId = null) {
    state.activeJobs[jobId] = {
      ...(state.activeJobs[jobId] || {}),
      job_id: jobId,
      kind: kind || state.activeJobs[jobId]?.kind || "",
      step_id: stepId || state.activeJobs[jobId]?.step_id || jobKindToStepId(kind),
      status: "queued",
      progress: 0,
      logs: [],
      startedByUi: true,
    };
    state.watchedJobId = jobId;
    setJobButtonsDisabled(true);
    renderJobDock();
    syncLiveIndicators();
    if (state.activityConnected) {
      // Live /ws/activity already streams every job line cleanly without duplicates.
      return;
    }

    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/jobs/${encodeURIComponent(jobId)}`);
    $("jobLogs").textContent = "";
    $("jobProgress").style.transform = "scaleX(0.05)";
    $("jobStatusBadge").className = "badge warn";
    $("jobStatusBadge").textContent = "Running";

    ws.onmessage = (evt) => {
      const data = JSON.parse(evt.data);
      applyJobEvent({
        event: {
          job_id: jobId,
          status: data.status,
          progress: data.progress,
          line: data.line,
          timestamp_ms: data.timestamp_ms || Date.now(),
        },
        kind,
        step_id: stepId || jobKindToStepId(kind),
      });
      if (data.status === "succeeded" || data.status === "failed" || data.status === "cancelled") {
        ws.close();
      }
    };
    ws.onerror = () => {
      setJobButtonsDisabled(hasRunningJob());
      $("jobStatusBadge").className = "badge error";
      $("jobStatusBadge").textContent = "Disconnected";
      showToast("Lost connection to job log stream.", "error");
    };
  }

  // ==================== TRAINING ACTIONS (REUSABLE INLINE MANUAL HELPERS) ====================
  async function uploadTestingVideoFile(file, exerciseId) {
    const fd = new FormData();
    fd.append("file", file, file.name);
    fd.append("exercise_id", exerciseId);
    const res = await fetch("/api/testing/videos/upload", {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Upload failed (HTTP ${res.status})`);
    return data;
  }

  async function triggerExtractTestingDots(videoId) {
    const res = await api(`/api/testing/videos/${encodeURIComponent(videoId)}/extract`, {
      method: "POST",
      body: JSON.stringify({}),
    });
    watchJob(res.job_id, "extract_testing_dots", null);
    return res;
  }

  async function uploadLocalVideoFile(file, personId, exerciseId, extraMeta = null) {
    const fd = new FormData();
    fd.append("file", file, file.name);
    fd.append("person_id", personId);
    fd.append("exercise_id", exerciseId);
    const res = await fetch("/api/videos/upload", {
      method: "POST",
      body: fd,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) throw new Error(data.error || `Upload failed (HTTP ${res.status})`);
    if (extraMeta && data.video_id) {
      const patch = {};
      if (extraMeta.camera_view) patch.camera_view = extraMeta.camera_view;
      if (extraMeta.licence) patch.licence = extraMeta.licence;
      if (extraMeta.dataset) patch.dataset = extraMeta.dataset;
      if (extraMeta.commercial_ok !== undefined) patch.commercial_ok = Boolean(extraMeta.commercial_ok);
      if (Object.keys(patch).length > 0) {
        try {
          await api(`/api/videos/${encodeURIComponent(data.video_id)}`, { method: "PATCH", body: JSON.stringify(patch) });
        } catch (metaErr) {
          showToast(`Video uploaded, but licence/view tags failed to save: ${metaErr.message}`, "error");
        }
      }
    }
    return data;
  }

  function setStepFeedback(stepId, message, tone = "info") {
    if (!stepId) return;
    if (!message) {
      delete state.stepFeedback[stepId];
    } else {
      state.stepFeedback[stepId] = { message, tone, ts: Date.now() };
    }
    renderStepFeedbackBanner();
  }

  async function triggerAutoSplit(opts = {}) {
    try {
      state.splitUiRatios = {
        train: opts.trainRatio != null && opts.trainRatio !== "" ? Number(opts.trainRatio) : undefined,
        val: opts.valRatio != null && opts.valRatio !== "" ? Number(opts.valRatio) : undefined,
        seed: opts.seed != null && opts.seed !== "" ? Number(opts.seed) : undefined,
      };
      const body = {};
      if (opts.trainRatio != null && opts.trainRatio !== "") body.train_ratio = Number(opts.trainRatio);
      if (opts.valRatio != null && opts.valRatio !== "") body.val_ratio = Number(opts.valRatio);
      if (opts.seed != null && opts.seed !== "") body.seed = Number(opts.seed);
      const res = await api("/api/splits/auto", { method: "POST", body: JSON.stringify(body) });
      const sh = res.split_health || {};
      setStepFeedback(
        "splits",
        sh.ok === false ? `Split leakage detected: ${sh.error || "a person appears in multiple splits."}` : "Person-level splits assigned. Review people counts below.",
        sh.ok === false ? "error" : "ok"
      );
      await refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
      return res;
    } catch (err) {
      setStepFeedback("splits", `Could not assign splits: ${err.message}`, "error");
      return null;
    }
  }

  async function triggerLockSplits() {
    try {
      await api("/api/splits/lock", { method: "POST", body: JSON.stringify({}) });
      setStepFeedback("splits", "Test split locked. Test membership is now frozen for fair comparisons.", "ok");
      await refreshIndex();
      fetchPipelineStatus();
      fetchAgentLog();
    } catch (err) {
      setStepFeedback("splits", `Could not lock test split: ${err.message}`, "error");
    }
  }

  async function triggerExtractDots(videoIds = null, opts = {}) {
    const payload = { skip_existing: opts.skipExisting !== false };
    if (Array.isArray(videoIds) && videoIds.length > 0) payload.video_ids = videoIds;
    if (opts.poseModelPath) payload.pose_model_path = opts.poseModelPath;
    const res = await api("/api/jobs/extract", { method: "POST", body: JSON.stringify(payload) });
    watchJob(res.job_id, "extract_dots", "dots");
    if (state.activeTab === "training") {
      setStepFeedback("dots", `Started body-dot extraction (${payload.skip_existing ? "skipping existing dot tables" : "rebuilding dot tables"}).`, "info");
    }
    return res;
  }

  async function triggerGenerateReps(opts = {}) {
    try {
      const body = {};
      if (opts.videoId) body.video_id = opts.videoId;
      if (opts.keyframes != null && opts.keyframes !== "") body.keyframes = Number(opts.keyframes);
      if (opts.overwrite) body.overwrite = true;
      const res = await api("/api/jobs/reps", { method: "POST", body: JSON.stringify(body) });
      watchJob(res.job_id, "reps", "reps");
      setStepFeedback("reps", "Rep card generation started. New evidence cards appear below as they are built.", "info");
      return res;
    } catch (err) {
      setStepFeedback("reps", `Could not start rep generation: ${err.message}`, "error");
      return null;
    }
  }

  async function triggerTrainModel(opts = {}) {
    try {
      const body = {};
      if (opts.epochs != null && opts.epochs !== "") body.epochs = Math.max(1, Math.round(Number(opts.epochs)));
      if (opts.forcePromote) body.force_promote = true;
      const res = await api("/api/jobs/train", { method: "POST", body: JSON.stringify(body) });
      watchJob(res.job_id, "train_benchmark", "trained");
      setStepFeedback("trained", "Training and 3-way benchmark started. Live progress and logs appear above.", "info");
      return res;
    } catch (err) {
      setStepFeedback("trained", `Could not start training: ${err.message}`, "error");
      return null;
    }
  }

  async function triggerVerifyBundleInline() {
    const statusEl = $("bundleStatus");
    if (statusEl) statusEl.textContent = "Verifying bundle checksums and ONNX smoke inference...";
    try {
      const r = await api("/api/bundle/verify");
      if (statusEl) statusEl.textContent = JSON.stringify(r, null, 2);
      showToast("Bundle checksums and smoke inference verified.", "ok");
      fetchAgentLog();
    } catch (err) {
      if (statusEl) statusEl.textContent = `Verification failed: ${err.message}`;
      showToast(`Bundle verification failed: ${err.message}`, "error");
    }
  }

  $("btnGoSettingsModel")?.addEventListener("click", () => {
    setActiveTab("settings");
    selectSettingsTab("pref-models");
    requestAnimationFrame(() => {
      const target = $("regModelId");
      if (target) target.focus({ preventScroll: true });
    });
  });

  $("btnGoLabeling")?.addEventListener("click", () => {
    setActiveTab("labeling");
  });

  $("btnSwitchToLabeling")?.addEventListener("click", () => {
    setActiveTab("labeling");
  });

  $("btnSwitchToPipeline")?.addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnGoTestingTrained")?.addEventListener("click", () => {
    if (!state.bundleLoaded) return;
    $("testEngine").value = "onnx";
    $("activeEngineTag").textContent = engineTagLabel("onnx");
    syncBundleUI();
    setActiveTab("testing");
  });

  $("btnTestingGoTraining")?.addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnInspectorGoTraining")?.addEventListener("click", () => {
    setActiveTab("training");
  });

  $("btnTestingTryBaseline")?.addEventListener("click", () => {
    const eng = $("testEngine");
    if (eng) eng.value = "baseline";
    $("activeEngineTag").textContent = engineTagLabel("baseline");
    showInlineBanner("stageError", "");
    syncBundleUI();
    showToast("Switched Testing to built-in Angle Rules.", "ok");
  });

  $("btnLabelGoPipeline")?.addEventListener("click", () => {
    state.step6ManualClipOpen = false;
    state.followLiveStage = false;
    state.selectedStationId = "videos";
    renderFlowBoard();
    renderTheater();
  });

  $("btnCloseManualLabeler")?.addEventListener("click", () => {
    state.step6ManualClipOpen = false;
    stopLabelPlayback();
    syncStep6ManualView();
    renderTheater();
  });

  $("registerModelForm")?.addEventListener("submit", async (e) => {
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

  $("activeModelSelect")?.addEventListener("change", (e) => {
    if (!state.settingsManualEdit) {
      applySettingsLock();
      return;
    }
    activateSeeingModel(e.target.value);
  });

  $("btnVerifyBundle")?.addEventListener("click", async () => {
    if (!state.settingsManualEdit) return;
    await triggerVerifyBundleInline();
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

  $("btnReloadBundle")?.addEventListener("click", () => {
    if (state.settingsManualEdit) reloadBundle();
  });
  $("btnTestingReloadBundle")?.addEventListener("click", reloadBundle);
  $("btnInspectorReloadBundle")?.addEventListener("click", reloadBundle);

  $("btnRetryBenchmark")?.addEventListener("click", refreshBenchmark);

  // ==================== SETTINGS ====================
  function setSettingsDirty(dirty, sectionId = null) {
    state.settingsDirty = dirty;
    if (!dirty) {
      state.dirtyPrefTabs.clear();
    } else if (sectionId) {
      state.dirtyPrefTabs.add(sectionId);
    }
    updateSettingsTabDirtyDots();
    const isFormTab = state.activePrefTab === "pref-bundle" || state.activePrefTab === "pref-bridge" || state.activePrefTab === "pref-tracker";
    const badge = $("settingsDirtyBadge");
    if (badge) {
      badge.className = `badge ${dirty ? "warn" : "neutral"}${!isFormTab && !dirty ? " hidden" : ""}`;
      badge.textContent = dirty ? "Unsaved changes" : "Saved";
    }
    const saveBtn = $("btnSaveSettings");
    if (saveBtn) saveBtn.classList.toggle("hidden", !isFormTab && !dirty);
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

  function syncMcpTransportUi(cliAvailable, defaultTransport) {
    const sel = $("mcpTransportSelect");
    if (!sel) return;
    const stdioOpt = sel.querySelector('option[value="stdio"]');
    if (stdioOpt) {
      stdioOpt.disabled = !cliAvailable;
      stdioOpt.textContent = cliAvailable
        ? "Stdio (auto-starts server)"
        : "Stdio (download standalone motions CLI)";
    }
    const desired = defaultTransport || (cliAvailable ? "stdio" : "http");
    if (!state.mcpTransportUserChosen || (!cliAvailable && sel.value === "stdio")) {
      sel.value = desired;
    }
    renderMcpConfigPreview();
  }

  function renderMcpConfigPreview() {
    const pre = $("mcpConfigPre");
    if (!pre || !state.mcpConfigData) return;
    const mode = $("mcpTransportSelect")?.value || "http";
    const obj = mode === "http" ? state.mcpConfigData.http_config_json : state.mcpConfigData.config_json;
    const text = JSON.stringify(obj, null, 2);
    state.mcpConfigText = text;
    pre.textContent = text;
  }

  async function loadMcpConfig() {
    const pre = $("mcpConfigPre");
    if (!pre) return;
    try {
      const data = await api("/api/mcp/config");
      state.mcpConfigData = data;
      syncMcpTransportUi(Boolean(data.cli_available), data.default_transport);
    } catch (err) {
      state.mcpConfigData = null;
      state.mcpConfigText = "";
      pre.textContent = `Could not load MCP config: ${err.message}`;
    }
  }

  function updateMcpSetupStrip(data) {
    const strip = $("mcpSetupStrip");
    if (!strip || !data) return;
    const dismissed = localStorage.getItem("motions.mcpStripDismissed") === "1";
    const cliAvailable = Boolean(data.cli_available);
    const connectable = (data.clients || []).filter(
      (c) => c.detected && (c.supports_http || cliAvailable)
    );
    const broken = (data.clients || []).filter(
      (c) => c.installed && c.healthy === false
    );
    const detected = connectable.length;
    const installed = Number(data.installed_count || 0);
    const shouldShow = broken.length > 0 || (!dismissed && detected > 0 && installed === 0);
    strip.classList.toggle("hidden", !shouldShow);
    if (shouldShow) {
      const txt = $("mcpSetupStripText");
      const btn = $("btnStripConnectMcp");
      if (broken.length > 0) {
        const names = broken.map((c) => c.name).join(", ");
        if (txt) txt.textContent = `Broken MCP config detected for ${names} — click Repair to reconnect to ${data.mcp_http_url || "this server"}.`;
        if (btn) btn.textContent = "Repair MCP Connection";
      } else {
        const names = connectable.map((c) => c.name).join(", ");
        if (txt) {
          txt.textContent = `Detected ${detected} AI agent${detected === 1 ? "" : "s"} (${names}) — connect motions MCP in one click so they can guide you and run training.`;
        }
        if (btn) btn.textContent = "Connect Detected Agents";
      }
    }
  }

  function renderMcpClients(data) {
    const list = $("mcpClientsList");
    if (!list) return;
    const clients = data?.clients || [];
    const cliAvailable = Boolean(data?.cli_available);
    if (!clients.length) {
      list.innerHTML = `<p class="panel-note">No supported AI agent definitions returned.</p>`;
      return;
    }
    const hasBroken = clients.some((c) => Boolean(c.installed && c.healthy === false));
    const connectBtn = $("btnMcpConnectSelected");
    if (connectBtn) {
      connectBtn.textContent = hasBroken ? "Repair & Connect Selected" : "Connect Selected";
    }
    list.innerHTML = clients
      .map((c) => {
        const isBroken = Boolean(c.installed && c.healthy === false);
        const needsCli = !cliAvailable && !c.supports_http;
        const checked = (isBroken || c.installed || (c.detected && !needsCli)) ? "checked" : "";
        const disabled = needsCli && !c.installed ? "disabled" : "";
        let badge = `<span class="badge neutral">Not found</span>`;
        if (isBroken) {
          badge = `<span class="badge warn" title="${escapeHtml(c.issue || "Needs repair")}">Needs repair</span>`;
        } else if (c.installed) {
          badge = `<span class="badge ok">Connected (${escapeHtml(c.configured_transport || "stdio")})</span>`;
        } else if (needsCli) {
          badge = `<span class="badge neutral" title="Requires downloading the standalone motions CLI">Needs CLI</span>`;
        } else if (c.detected) {
          badge = `<span class="badge warn">Detected</span>`;
        }
        const issueLine = isBroken && c.issue
          ? `<div class="mcp-client-issue">${escapeHtml(c.issue)}</div>`
          : "";
        return `
          <label class="mcp-client-row">
            <input type="checkbox" class="mcp-client-cb" value="${escapeHtml(c.id)}" ${checked} ${disabled} />
            <span class="mcp-client-name">${escapeHtml(c.name)}</span>
            <span>${badge}</span>
            <span class="mcp-client-path mono" title="${escapeHtml(c.config_path)}">${escapeHtml(c.config_path)}</span>
            ${issueLine}
          </label>
        `;
      })
      .join("");
  }

  async function loadMcpClients() {
    try {
      const data = await api("/api/mcp/clients");
      state.mcpClientsData = data;
      syncMcpTransportUi(Boolean(data.cli_available), data.default_transport);
      renderMcpClients(data);
      updateMcpSetupStrip(data);
    } catch (err) {
      const list = $("mcpClientsList");
      if (list) list.innerHTML = `<p class="panel-note">Could not check AI agents: ${escapeHtml(err.message)}</p>`;
    }
  }

  function renderServiceStatus(data) {
    const badge = $("serviceStatusBadge");
    const btn = $("btnToggleServiceAutoStart");
    const note = $("serviceStatusNote");
    const pathEl = $("serviceFilePath");
    state.serviceInstalled = Boolean(data?.installed);
    if (badge) {
      badge.className = `badge ${state.serviceInstalled ? "ok" : "neutral"}`;
      badge.textContent = state.serviceInstalled ? `Enabled (${data.mechanism})` : `Off (${data?.mechanism || "local"})`;
    }
    if (btn) {
      btn.textContent = state.serviceInstalled ? "Disable Auto-Start" : "Enable on Login";
    }
    if (note && data?.note) {
      note.textContent = data.note;
    }
    if (pathEl) {
      pathEl.textContent = data?.service_file ? `Service file: ${data.service_file}` : "";
    }
  }

  async function loadServiceStatus() {
    try {
      const data = await api("/api/service/status");
      renderServiceStatus(data);
    } catch (err) {
      const badge = $("serviceStatusBadge");
      if (badge) {
        badge.className = "badge neutral";
        badge.textContent = "Unavailable";
      }
      const note = $("serviceStatusNote");
      if (note) note.textContent = `Could not query background service status: ${err.message}`;
    }
  }

  function renderPathStatus(data) {
    const badge = $("pathStatusBadge");
    const btn = $("btnToggleCliPath");
    const note = $("pathStatusNote");
    const locEl = $("cliPathLocation");
    const onPath = Boolean(data?.on_path);
    const managedInstalled = Boolean(data?.managed_installed);
    const profileConfigured = Boolean(data?.profile_configured);
    const cliAvailable = Boolean(data?.cli_available || onPath || managedInstalled);
    state.cliPathManaged = managedInstalled || profileConfigured;
    if (badge) {
      if (!cliAvailable) {
        badge.className = "badge neutral";
        badge.textContent = "Not installed";
      } else {
        badge.className = `badge ${onPath ? "ok" : profileConfigured ? "warn" : "neutral"}`;
        badge.textContent = onPath
          ? "On PATH"
          : profileConfigured
            ? "Restart terminal"
            : "Not on PATH";
      }
    }
    if (btn) {
      btn.classList.toggle("hidden", !cliAvailable);
      btn.textContent = state.cliPathManaged ? "Remove from PATH" : "Add to PATH";
    }
    if (note) {
      if (!cliAvailable) {
        note.textContent = "Optional separate download. The motions-lab desktop app serves the UI and HTTP MCP (/mcp) directly without modifying your PATH. Download the standalone motions CLI from GitHub Releases if you also want terminal commands or Claude Desktop (stdio MCP).";
      } else if (data?.auto_path_disabled) {
        note.textContent = "Automatic PATH setup is disabled via MOTIONS_NO_AUTO_PATH.";
      } else if (onPath) {
        note.textContent = "The `motions` command is ready in this environment.";
      } else if (profileConfigured) {
        note.textContent = "PATH entry is saved in your shell profile. Open a new terminal window to use `motions` everywhere.";
      } else {
        note.textContent = "Adds `motions` automatically to your per-user PATH so you can call it from any terminal without admin rights.";
      }
    }
    if (locEl) {
      const target = data?.resolved_on_path || data?.managed_target || "";
      locEl.textContent = target ? `Location: ${target}` : "";
    }
  }

  async function loadPathStatus() {
    try {
      const data = await api("/api/path/status");
      renderPathStatus(data);
    } catch (err) {
      const badge = $("pathStatusBadge");
      if (badge) {
        badge.className = "badge neutral";
        badge.textContent = "Unavailable";
      }
      const note = $("pathStatusNote");
      if (note) note.textContent = `Could not check CLI PATH status: ${err.message}`;
    }
  }

  function selectedMcpClientIds() {
    return Array.from(document.querySelectorAll("#mcpClientsList .mcp-client-cb:checked")).map(
      (el) => el.value
    );
  }

  async function connectMcpClients(clientIds, transportOverride) {
    const transport = transportOverride || $("mcpTransportSelect")?.value || state.mcpClientsData?.default_transport || "http";
    try {
      const res = await api("/api/mcp/install", {
        method: "POST",
        body: JSON.stringify({ clients: clientIds, transport }),
      });
      const okCount = (res.results || []).filter((r) => !r.error).length;
      const errCount = (res.results || []).filter((r) => r.error).length;
      const summary = errCount
        ? `Connected ${okCount} agent(s), ${errCount} error(s). Restart your AI agent to pick up motions MCP.`
        : `Connected motions MCP (${transport}) to ${okCount} AI agent${okCount === 1 ? "" : "s"}. Restart your agent to use all 58 tools.`;
      showInlineBanner("mcpInstallResult", summary, errCount ? "error" : "ok");
      showToast(summary, errCount ? "warning" : "ok");
      await loadMcpClients();
    } catch (err) {
      showInlineBanner("mcpInstallResult", `Could not connect agents: ${err.message}`, "error");
      showToast(`Could not connect agents: ${err.message}`, "error");
    }
  }

  async function disconnectMcpClients(clientIds) {
    try {
      const res = await api("/api/mcp/uninstall", {
        method: "POST",
        body: JSON.stringify({ clients: clientIds }),
      });
      const changed = (res.results || []).filter((r) => r.changed).length;
      const msg = changed
        ? `Disconnected motions MCP from ${changed} AI agent${changed === 1 ? "" : "s"}.`
        : "motions MCP was not connected on the selected agents.";
      showInlineBanner("mcpInstallResult", msg, "info");
      showToast(msg, "ok");
      await loadMcpClients();
    } catch (err) {
      showInlineBanner("mcpInstallResult", `Could not disconnect agents: ${err.message}`, "error");
      showToast(`Could not disconnect agents: ${err.message}`, "error");
    }
  }

  async function loadUpdateStatus(force = false) {
    try {
      const data = force
        ? await api("/api/updates/check", { method: "POST", body: JSON.stringify({ force: true }) })
        : await api("/api/updates/status");
      state.updateStatus = data;
      renderUpdateStatus(data);
    } catch (err) {
      const badge = $("updateStatusBadge");
      if (badge) {
        badge.className = "badge neutral";
        badge.textContent = "Unavailable";
      }
      const note = $("updateStatusNote");
      if (note) note.textContent = `Could not check for updates: ${err.message}`;
    }
  }

  function renderUpdateStatus(data) {
    if (!data) return;
    const badge = $("updateStatusBadge");
    const note = $("updateStatusNote");
    const desktopBtn = $("btnUpdateApplyDesktop");
    const cliBtn = $("btnUpdateApplyCli");
    const dismissBtn = $("btnUpdateDismiss");
    const statusbarBtn = $("statusbarUpdateBtn");
    const releaseLink = $("updateReleaseLink");
    const autoChk = $("chkUpdateAutoCheck");
    const notesDetails = $("updateNotesDetails");
    const notesPre = $("updateNotesPre");

    const currentVer = data.desktop_version || data.current_version || "unknown";
    const available = Boolean(data.update_available);
    const dismissed = available && data.dismissed_version && data.dismissed_version === data.latest_tag;

    if (autoChk && typeof data.auto_check === "boolean") {
      autoChk.checked = data.auto_check;
    }

    if (badge) {
      if (available) {
        badge.className = "badge accent";
        badge.textContent = `Update ${data.latest_tag || data.latest_version}`;
      } else if (data.error) {
        badge.className = "badge warn";
        badge.textContent = "Check failed";
      } else if (data.latest_tag) {
        badge.className = "badge ok";
        badge.textContent = "Up to date";
      } else {
        badge.className = "badge neutral";
        badge.textContent = `v${currentVer}`;
      }
    }

    if (note) {
      if (available) {
        const checkedNote = data.checked_at_ms
          ? ` (checked ${new Date(data.checked_at_ms).toLocaleTimeString()})`
          : "";
        note.textContent = `Installed: v${currentVer} · Latest: ${data.latest_tag}${checkedNote}. Downloads are SHA-256 verified against SHA256SUMS.txt before install.`;
      } else if (data.error) {
        note.textContent = `Installed: v${currentVer}. Last check could not reach releases: ${data.error}`;
      } else if (data.latest_tag) {
        note.textContent = `You are on the latest release (v${currentVer}).`;
      } else {
        note.textContent = `Installed: v${currentVer}. Click Check Now to look for newer verified releases on GitHub.`;
      }
    }

    if (desktopBtn) {
      desktopBtn.classList.toggle("hidden", !(available && data.desktop_asset));
      if (data.desktop_asset?.install_mode === "appimage_replace") {
        desktopBtn.textContent = `Update AppImage (${data.latest_tag})`;
      } else {
        desktopBtn.textContent = `Download Desktop Update`;
      }
    }
    if (cliBtn) {
      const showCli = available && Boolean(data.cli_asset) && Boolean(data.cli_available) && !data.cli_in_dev_checkout;
      cliBtn.classList.toggle("hidden", !showCli);
      cliBtn.textContent = `Update CLI (${data.latest_tag})`;
    }
    if (dismissBtn) {
      dismissBtn.classList.toggle("hidden", !(available && !dismissed));
    }
    if (statusbarBtn) {
      const showPill = available && !dismissed;
      statusbarBtn.classList.toggle("hidden", !showPill);
      if (showPill) {
        statusbarBtn.textContent = `↑ Update ${data.latest_tag}`;
      }
    }
    if (releaseLink) {
      if (data.release_url) {
        releaseLink.href = data.release_url;
        releaseLink.classList.remove("hidden");
      } else {
        releaseLink.classList.add("hidden");
      }
    }
    if (notesDetails && notesPre) {
      if (data.release_notes) {
        notesPre.textContent = data.release_notes;
        notesDetails.classList.remove("hidden");
      } else {
        notesDetails.classList.add("hidden");
      }
    }
  }

  function renderUpdateProgress(pct, label, visible) {
    const wrap = $("updateProgressWrap");
    const lbl = $("updateProgressLabel");
    const pctEl = $("updateProgressPct");
    const fill = $("updateProgressFill");
    if (!wrap) return;
    wrap.classList.toggle("hidden", !visible);
    if (lbl && label) lbl.textContent = label;
    const clamped = Math.max(0, Math.min(1, Number(pct) || 0));
    if (pctEl) pctEl.textContent = `${Math.round(clamped * 100)}%`;
    if (fill) fill.style.transform = `scaleX(${clamped})`;
  }

  async function applySoftwareUpdate(target) {
    const btn = target === "desktop" ? $("btnUpdateApplyDesktop") : $("btnUpdateApplyCli");
    if (btn) btn.disabled = true;
    renderUpdateProgress(0.05, `Starting ${target} update…`, true);
    showInlineBanner("updateActionBanner", `Downloading and verifying ${target} update…`, "info");
    try {
      const res = await api("/api/updates/apply", {
        method: "POST",
        body: JSON.stringify({ target, launch_installer: true }),
      });
      if (res.job_id) {
        state.activeUpdateJobId = res.job_id;
        showToast("Downloading verified update…", "ok");
      } else if (res.next_step) {
        renderUpdateProgress(1, "Complete", false);
        showInlineBanner("updateActionBanner", res.next_step, "ok");
      }
    } catch (err) {
      renderUpdateProgress(0, "", false);
      showInlineBanner("updateActionBanner", `Update failed: ${err.message}`, "error");
      showToast(`Update failed: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function loadSettings() {
    try {
      const data = await api("/api/settings");
      populateSettingsForm(data.settings, data.runtime);
      showInlineBanner("settingsBanner", "");
    } catch (err) {
      showInlineBanner("settingsBanner", `Could not load settings: ${err.message}`, "error");
    }
    loadMcpConfig();
    loadMcpClients();
    loadServiceStatus();
    loadPathStatus();
    loadUpdateStatus(false);
  }

  $("mcpTransportSelect")?.addEventListener("change", () => {
    state.mcpTransportUserChosen = true;
    renderMcpConfigPreview();
  });

  $("btnMcpRefresh")?.addEventListener("click", () => {
    loadMcpClients();
    loadServiceStatus();
    loadPathStatus();
    loadUpdateStatus(false);
  });

  $("btnUpdateCheck")?.addEventListener("click", async () => {
    const btn = $("btnUpdateCheck");
    if (btn) btn.disabled = true;
    try {
      await loadUpdateStatus(true);
      const tag = state.updateStatus?.latest_tag;
      if (state.updateStatus?.update_available) {
        showToast(`New version available: ${tag}`, "ok");
      } else if (state.updateStatus?.error) {
        showToast(`Update check failed: ${state.updateStatus.error}`, "warning");
      } else {
        showToast("You are up to date.", "ok");
      }
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  $("btnUpdateApplyDesktop")?.addEventListener("click", () => applySoftwareUpdate("desktop"));
  $("btnUpdateApplyCli")?.addEventListener("click", () => applySoftwareUpdate("cli"));

  $("btnUpdateDismiss")?.addEventListener("click", async () => {
    const tag = state.updateStatus?.latest_tag;
    if (!tag) return;
    try {
      const updated = await api("/api/updates/prefs", {
        method: "PUT",
        body: JSON.stringify({ dismissed_version: tag }),
      });
      state.updateStatus = updated;
      renderUpdateStatus(updated);
      showToast(`Dismissed notice for ${tag}.`, "ok");
    } catch (err) {
      showToast(`Could not dismiss update: ${err.message}`, "error");
    }
  });

  $("chkUpdateAutoCheck")?.addEventListener("change", async (e) => {
    const enabled = Boolean(e.target.checked);
    try {
      const updated = await api("/api/updates/prefs", {
        method: "PUT",
        body: JSON.stringify({ auto_check: enabled }),
      });
      state.updateStatus = updated;
    } catch (err) {
      showToast(`Could not save update preference: ${err.message}`, "error");
    }
  });

  $("statusbarUpdateBtn")?.addEventListener("click", () => {
    setActiveTab("settings");
    selectSettingsTab("pref-env");
    $("softwareUpdatesSection")?.scrollIntoView({ behavior: "smooth", block: "start" });
  });

  $("btnSetupPythonEnv")?.addEventListener("click", async () => {
    const btn = $("btnSetupPythonEnv");
    const wrap = $("pythonSetupProgressWrap");
    const label = $("pythonSetupProgressLabel");
    const pct = $("pythonSetupProgressPct");
    const fill = $("pythonSetupProgressFill");
    if (btn) btn.disabled = true;
    wrap?.classList.remove("hidden");
    if (label) label.textContent = "Starting Python training environment setup…";
    if (pct) pct.textContent = "0%";
    if (fill) fill.style.width = "0%";
    try {
      const start = await api("/api/environment/setup-python", {
        method: "POST",
        body: JSON.stringify({ cuda: "auto", recreate: false }),
      });
      const jobId = start?.job_id;
      if (!jobId) throw new Error("Server did not return a job_id");
      for (let i = 0; i < 600; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
        const p = Math.round(Math.max(0, Math.min(1, Number(job.progress || 0))) * 100);
        if (pct) pct.textContent = `${p}%`;
        if (fill) fill.style.width = `${p}%`;
        if (label && job.message) label.textContent = job.message;
        if (job.status === "succeeded") {
          showToast(job.message || "Python training environment ready.", "ok");
          await checkHealth();
          break;
        }
        if (job.status === "failed" || job.status === "cancelled") {
          throw new Error(job.message || `Python setup ${job.status}`);
        }
      }
    } catch (err) {
      showToast(`Python setup failed: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  $("btnMcpConnectSelected")?.addEventListener("click", async () => {
    const ids = selectedMcpClientIds();
    if (!ids.length) {
      showToast("Check at least one AI agent to connect.", "warning");
      return;
    }
    await connectMcpClients(ids);
  });

  $("btnMcpDisconnectSelected")?.addEventListener("click", async () => {
    const ids = selectedMcpClientIds();
    if (!ids.length) {
      showToast("Check at least one AI agent to disconnect.", "warning");
      return;
    }
    await disconnectMcpClients(ids);
  });

  $("btnMcpStripConnect")?.addEventListener("click", async () => {
    const cliAvailable = Boolean(state.mcpClientsData?.cli_available);
    const detected = (state.mcpClientsData?.clients || [])
      .filter((c) => c.detected && (c.supports_http || cliAvailable))
      .map((c) => c.id);
    if (!detected.length) return;
    await connectMcpClients(detected, state.mcpClientsData?.default_transport || (cliAvailable ? "stdio" : "http"));
  });

  $("btnMcpStripChoose")?.addEventListener("click", () => {
    setActiveTab("settings");
    selectSettingsTab("pref-env");
  });

  $("btnMcpStripDismiss")?.addEventListener("click", () => {
    localStorage.setItem("motions.mcpStripDismissed", "1");
    $("mcpSetupStrip")?.classList.add("hidden");
  });

  $("btnToggleServiceAutoStart")?.addEventListener("click", async () => {
    const btn = $("btnToggleServiceAutoStart");
    if (btn) btn.disabled = true;
    try {
      const endpoint = state.serviceInstalled ? "/api/service/uninstall" : "/api/service/install";
      const res = await api(endpoint, { method: "POST", body: JSON.stringify({}) });
      const msg = res.activation_note || (res.installed ? "Background auto-start enabled." : "Background auto-start disabled.");
      showToast(msg, "ok");
      await loadServiceStatus();
    } catch (err) {
      showToast(`Auto-start update failed: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  $("btnToggleCliPath")?.addEventListener("click", async () => {
    const btn = $("btnToggleCliPath");
    if (btn) btn.disabled = true;
    try {
      const removing = Boolean(state.cliPathManaged);
      const endpoint = removing ? "/api/path/uninstall" : "/api/path/install";
      const body = removing ? {} : { force: true };
      const res = await api(endpoint, { method: "POST", body: JSON.stringify(body) });
      const msg = res.note || (removing ? "Removed motions CLI from PATH." : "Added motions CLI to PATH.");
      showToast(msg, "ok");
      await loadPathStatus();
      await refreshHealth();
    } catch (err) {
      showToast(`CLI PATH update failed: ${err.message}`, "error");
    } finally {
      if (btn) btn.disabled = false;
    }
  });

  const copyMcpBtn = $("btnCopyMcpConfig");
  if (copyMcpBtn) {
    copyMcpBtn.addEventListener("click", async () => {
      const text = state.mcpConfigText || $("mcpConfigPre")?.textContent || "";
      if (!text || text.startsWith("Loading") || text.startsWith("Could not")) {
        showToast("MCP config is not ready yet.", "warning");
        return;
      }
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(text);
        } else {
          const ta = document.createElement("textarea");
          ta.value = text;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        showToast("Copied MCP config to clipboard.", "ok");
      } catch (err) {
        showToast(`Could not copy MCP config: ${err.message}`, "error");
      }
    });
  }

  $("settingsForm").addEventListener("input", (e) => {
    if (state.settingsManualEdit && !e.target?.closest?.("[data-always-enabled='true']")) {
      const secId = e.target?.closest?.(".pref-section")?.id || null;
      setSettingsDirty(true, secId);
    }
  });
  $("settingsForm").addEventListener("change", (e) => {
    if (state.settingsManualEdit && !e.target?.closest?.("[data-always-enabled='true']")) {
      const secId = e.target?.closest?.(".pref-section")?.id || null;
      setSettingsDirty(true, secId);
    }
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

  $("testEngine")?.addEventListener("change", () => {
    $("activeEngineTag").textContent = engineTagLabel($("testEngine").value);
    syncBundleUI();
  });

  $("sourceSelect")?.addEventListener("change", () => {
    syncTestingExerciseForSelectedVideo();
    showInlineBanner("stageError", "");
    if (state.playing) {
      stopPlayback();
    }
    syncTestingIdleState();
  });

  const PLAY_ICON_SVG = '<path d="M4.5 3.5v9l7-4.5-7-4.5Z" fill="currentColor" />';
  const PAUSE_ICON_SVG = '<rect x="4" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor" /><rect x="9.2" y="3.5" width="2.8" height="9" rx="0.8" fill="currentColor" />';
  const STOP_ICON_SVG = '<rect x="4" y="4" width="8" height="8" rx="1.2" fill="currentColor" />';

  function setPlayButtonState(playing) {
    const lbl = $("playLabel");
    if (lbl) lbl.textContent = playing ? "Stop" : "Start";
    const icon = $("playIcon");
    if (icon) icon.innerHTML = playing ? STOP_ICON_SVG : PLAY_ICON_SVG;
    $("btnTogglePlay")?.setAttribute("aria-pressed", String(playing));
  }

  function syncTestingTransportControls() {
    const hasVideoSession = Boolean(state.playing && state.activeDotTable);
    const pauseBtn = $("btnTestPausePlay");
    const pauseLbl = $("testPausePlayLabel");
    const pauseIcon = $("testPausePlayIcon");
    const scrubber = $("testScrubber");
    const speedBtn = $("btnTestSpeed");
    const loopBtn = $("btnTestLoop");
    const skelBtn = $("btnTestSkeleton");

    if (pauseBtn) pauseBtn.disabled = !hasVideoSession;
    if (scrubber) scrubber.disabled = !hasVideoSession;
    if (speedBtn) {
      speedBtn.disabled = !hasVideoSession;
      speedBtn.textContent = state.testingSpeed === 0.5 ? "0.5×" : "1×";
      speedBtn.classList.toggle("is-following", state.testingSpeed === 0.5);
    }
    if (loopBtn) {
      loopBtn.disabled = !hasVideoSession;
      loopBtn.setAttribute("aria-pressed", String(state.testingLoop));
      loopBtn.classList.toggle("is-following", state.testingLoop);
    }
    if (skelBtn) {
      skelBtn.setAttribute("aria-pressed", String(state.testingShowSkeleton));
      skelBtn.classList.toggle("is-following", state.testingShowSkeleton);
    }
    const isRunningVideo = hasVideoSession && !state.testingPaused;
    if (pauseLbl) pauseLbl.textContent = isRunningVideo ? "Pause" : "Play";
    if (pauseIcon) pauseIcon.innerHTML = isRunningVideo ? PAUSE_ICON_SVG : PLAY_ICON_SVG;
  }

  function updateTestingTimelineReadout() {
    const vid = $("localVideo");
    const scrubber = $("testScrubber");
    const readout = $("testTimeReadout");
    if (!vid || !readout) return;
    const durationSec = Number.isFinite(vid.duration) && vid.duration > 0
      ? vid.duration
      : ((state.activeDotTable?.frames?.[state.activeDotTable.frames.length - 1]?.timestamp_ms || 0) / 1000);
    const currentSec = Number.isFinite(vid.currentTime) ? Math.max(0, vid.currentTime) : 0;
    readout.textContent = `${formatClipSeconds(currentSec * 1000)} / ${formatClipSeconds(durationSec * 1000)}`;
    if (scrubber && durationSec > 0) {
      const pct = Math.max(0, Math.min(1, currentSec / durationSec));
      scrubber.value = String(Math.round(pct * 1000));
    }
  }

  function renderTestingCurrentSkeleton() {
    const canvas = $("overlayCanvas");
    if (!canvas) return;
    if (!state.testingShowSkeleton || !state.activeDotTable) {
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      return;
    }
    const vid = $("localVideo");
    const frames = state.activeDotTable.frames || [];
    if (!frames.length) return;
    const currentMs = Math.round((vid.currentTime || 0) * 1000);
    const frameIdx = findFrameIndexForTime(frames, currentMs);
    const frame = frames[frameIdx];
    if (frame) drawSkeleton(frame.keypoints, state.lastResult);
  }

  function openTestingLiveSocket() {
    if (state.wsLive) {
      try { state.wsLive.close(); } catch {}
      state.wsLive = null;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/live`);
    state.wsLive = ws;
    ws.onopen = () => {
      $("stageLoading")?.classList.add("hidden");
    };
    ws.onmessage = (evt) => {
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
    ws.onerror = () => {
      showInlineBanner("stageError", "Live evaluation WebSocket failed to connect.", "error");
      stopPlayback();
    };
  }

  function stopPlayback() {
    state.playing = false;
    state.testingPaused = false;
    state.testingActiveVideoId = null;
    setPlayButtonState(false);
    $("sessionPill").textContent = "Idle";
    $("sessionPill").className = "session-pill";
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
    vid.playbackRate = 1;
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
    if ($("testScrubber")) $("testScrubber").value = "0";
    if ($("testTimeReadout")) $("testTimeReadout").textContent = "0.0s / 0.0s";
    syncTestingTransportControls();
    syncTestingIdleState();
  }

  function findFrameIndexForTime(frames, currentMs) {
    let idx = 0;
    for (let i = 0; i < frames.length; i += 1) {
      if (frames[i].timestamp_ms <= currentMs) idx = i;
      else break;
    }
    return idx;
  }

  async function toggleTestingPause() {
    if (!state.playing || !state.activeDotTable) return;
    const vid = $("localVideo");
    if (state.testingPaused || vid.paused) {
      if (vid.ended || (Number.isFinite(vid.duration) && vid.currentTime >= vid.duration - 0.05)) {
        vid.currentTime = 0;
        state.lastSentFrameIdx = -1;
        openTestingLiveSocket();
      }
      vid.playbackRate = state.testingSpeed;
      await vid.play().catch(() => {});
      state.testingPaused = false;
      $("sessionPill").textContent = "Playing";
      $("sessionPill").className = "session-pill live";
    } else {
      vid.pause();
      state.testingPaused = true;
      $("sessionPill").textContent = "Paused";
      $("sessionPill").className = "session-pill warn";
    }
    syncTestingTransportControls();
  }

  async function startTestingSession() {
    showInlineBanner("stageError", "");
    if ($("testEngine").value === "onnx" && !state.bundleLoaded) {
      showInlineBanner(
        "stageError",
        "No trained ONNX judging bundle is loaded. Click Try Angle Rules Now, or run the Training pipeline to export a model.",
        "error"
      );
      return;
    }
    const source = $("sourceSelect").value;

    if (!source) {
      showInlineBanner(
        "stageError",
        "No video selected yet. Click Add Video or drop a local clip onto the stage to test.",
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
          "Browser webcam preview requires HTTPS or localhost. Drop or add a local video clip when viewing over HTTP on LAN.",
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
      state.testingPaused = false;
      setPlayButtonState(true);
      $("sessionPill").textContent = "Webcam";
      $("sessionPill").className = "session-pill live";
      syncTestingTransportControls();
      showInlineBanner(
        "stageError",
        "Camera preview only — skeleton tracking and rep scoring run on local video clips with extracted body dots.",
        "info"
      );
      return;
    }

    const parsed = parseTestingSource(source);
    const vidId = parsed.id;
    const isTestingClip = parsed.kind === "testing";
    const dotsUrl = isTestingClip
      ? `/api/testing/videos/${encodeURIComponent(vidId)}/dots`
      : `/api/videos/${encodeURIComponent(vidId)}/dots`;
    const streamUrl = isTestingClip
      ? `/api/testing/videos/${encodeURIComponent(vidId)}/stream`
      : `/api/videos/${encodeURIComponent(vidId)}/stream`;
    let dotTable;
    try {
      dotTable = await api(dotsUrl);
    } catch {
      $("stageLoading").classList.add("hidden");
      $("stageIdle").classList.remove("hidden");
      const hasPoseModel = Boolean(state.index?.active_pose_model_id);
      if (hasPoseModel) {
        try {
          $("stageIdle").classList.add("hidden");
          $("stageLoading").classList.remove("hidden");
          $("stageLoadingText").textContent = "Extracting body dots for this clip...";
          const res = isTestingClip
            ? await triggerExtractTestingDots(vidId)
            : await triggerExtractDots([vidId]);
          state.testingAutoPlayAfterJob = { jobId: res.job_id, sourceValue: source };
          showInlineBanner("stageError", "Extracting body dots automatically — Testing will start as soon as extraction finishes.", "info");
          return;
        } catch (err) {
          $("stageLoading").classList.add("hidden");
          $("stageIdle").classList.remove("hidden");
          showInlineBanner("stageError", `Could not extract body dots: ${err.message}`, "error");
          return;
        }
      }
      showInlineBanner(
        "stageError",
        "Body dots have not been extracted yet for this video. Install a seeing model in Settings › Seeing Models first.",
        "error"
      );
      return;
    }

    if (!dotTable || !Array.isArray(dotTable.frames) || dotTable.frames.length === 0) {
      $("stageLoading").classList.add("hidden");
      $("stageIdle").classList.remove("hidden");
      showInlineBanner(
        "stageError",
        isTestingClip
          ? "Extracted dot table contains no frames. Try another clip or check your seeing model."
          : "Extracted dot table contains no frames. Re-run extraction on Training › Step 3.",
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
    state.testingActiveVideoId = vidId;
    state.lastSentFrameIdx = -1;
    state.testingPaused = false;

    const vid = $("localVideo");
    vid.src = streamUrl;
    vid.playbackRate = state.testingSpeed;
    vid.onended = () => {
      if (!state.playing) return;
      if (state.testingLoop) {
        vid.currentTime = 0;
        state.lastSentFrameIdx = -1;
        openTestingLiveSocket();
        vid.playbackRate = state.testingSpeed;
        vid.play().catch(() => {});
      } else {
        state.testingPaused = true;
        $("sessionPill").textContent = "Finished";
        $("sessionPill").className = "session-pill warn";
        updateTestingTimelineReadout();
        syncTestingTransportControls();
      }
    };
    await vid.play().catch(() => {});

    state.playing = true;
    setPlayButtonState(true);
    $("sessionPill").textContent = "Playing";
    $("sessionPill").className = "session-pill live";
    $("activeEngineTag").textContent = engineTagLabel($("testEngine").value);
    syncTestingTransportControls();
    openTestingLiveSocket();

    state.playbackTimer = setInterval(() => {
      if (!state.playing || !state.activeDotTable) return;
      updateTestingTimelineReadout();
      const currentMs = Math.round((vid.currentTime || 0) * 1000);
      const frames = state.activeDotTable.frames;
      const frameIdx = findFrameIndexForTime(frames, currentMs);
      const frame = frames[frameIdx];
      if (state.testingShowSkeleton && frame) {
        drawSkeleton(frame.keypoints, state.lastResult);
      } else {
        const ctx = $("overlayCanvas").getContext("2d");
        ctx.clearRect(0, 0, $("overlayCanvas").width, $("overlayCanvas").height);
      }

      if (!state.testingPaused && frameIdx !== state.lastSentFrameIdx && state.wsLive && state.wsLive.readyState === WebSocket.OPEN) {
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
  }

  $("btnTogglePlay").addEventListener("click", async () => {
    if (state.playing) {
      stopPlayback();
      return;
    }
    await startTestingSession();
  });

  $("btnTestPausePlay")?.addEventListener("click", () => {
    if (state.playing && state.activeDotTable) toggleTestingPause();
    else startTestingSession();
  });

  $("testScrubber")?.addEventListener("input", () => {
    if (!state.playing || !state.activeDotTable) return;
    const vid = $("localVideo");
    const durationSec = Number.isFinite(vid.duration) && vid.duration > 0
      ? vid.duration
      : ((state.activeDotTable.frames[state.activeDotTable.frames.length - 1]?.timestamp_ms || 0) / 1000);
    if (durationSec > 0) {
      vid.currentTime = (Number($("testScrubber").value) / 1000) * durationSec;
      updateTestingTimelineReadout();
      renderTestingCurrentSkeleton();
    }
  });

  $("btnTestSpeed")?.addEventListener("click", () => {
    state.testingSpeed = state.testingSpeed === 1 ? 0.5 : 1;
    const vid = $("localVideo");
    if (vid && state.playing) vid.playbackRate = state.testingSpeed;
    syncTestingTransportControls();
  });

  $("btnTestLoop")?.addEventListener("click", () => {
    state.testingLoop = !state.testingLoop;
    syncTestingTransportControls();
  });

  $("btnTestSkeleton")?.addEventListener("click", () => {
    state.testingShowSkeleton = !state.testingShowSkeleton;
    renderTestingCurrentSkeleton();
    syncTestingTransportControls();
  });

  async function handleTestingFileUpload(file) {
    if (!file || state.testingUploading) return;
    if (state.playing) stopPlayback();
    state.testingUploading = true;
    showInlineBanner("stageError", "");
    $("stageIdle")?.classList.add("hidden");
    $("stageLoading")?.classList.remove("hidden");
    $("stageLoadingText").textContent = `Adding ${file.name} to Testing...`;
    try {
      const exerciseId = $("testExercise")?.value || "squat";
      const created = await uploadTestingVideoFile(file, exerciseId);
      const sourceValue = `testvideo:${created.video_id}`;
      await refreshIndex();
      const sel = $("sourceSelect");
      if (sel) sel.value = sourceValue;
      syncTestingExerciseForSelectedVideo();

      const hasPoseModel = Boolean(state.index?.active_pose_model_id);
      if (hasPoseModel) {
        $("stageLoadingText").textContent = `Extracting body dots for ${file.name}...`;
        const jobRes = await triggerExtractTestingDots(created.video_id);
        state.testingAutoPlayAfterJob = { jobId: jobRes.job_id, sourceValue };
        showToast(`Added ${file.name} to Testing only — extracting body dots...`, "info");
      } else {
        $("stageLoading")?.classList.add("hidden");
        $("stageIdle")?.classList.remove("hidden");
        showInlineBanner(
          "stageError",
          `Added ${file.name} to Testing only. Download or register a seeing model in Settings › Seeing Models to extract body dots and score it.`,
          "info"
        );
        showToast("Video added to Testing only.", "ok");
      }
    } catch (err) {
      $("stageLoading")?.classList.add("hidden");
      $("stageIdle")?.classList.remove("hidden");
      showInlineBanner("stageError", `Could not add video: ${err.message}`, "error");
    } finally {
      state.testingUploading = false;
      const inp = $("quickUploadInput");
      if (inp) inp.value = "";
    }
  }

  $("btnDeleteTestVideo")?.addEventListener("click", async () => {
    const parsed = parseTestingSource($("sourceSelect")?.value);
    if (parsed.kind !== "testing") return;
    if (state.playing) stopPlayback();
    try {
      await api(`/api/testing/videos/${encodeURIComponent(parsed.id)}`, { method: "DELETE" });
      showToast("Removed testing clip.", "ok");
      await refreshIndex();
    } catch (err) {
      showToast(err.message, "error");
    }
  });

  $("btnQuickUploadVideo")?.addEventListener("click", () => $("quickUploadInput")?.click());
  $("btnStagePickFile")?.addEventListener("click", () => $("quickUploadInput")?.click());
  $("quickUploadInput")?.addEventListener("change", (e) => {
    const file = e.target?.files?.[0];
    if (file) handleTestingFileUpload(file);
  });

  const stageViewportEl = $("stageViewport");
  if (stageViewportEl) {
    let dragDepth = 0;
    stageViewportEl.addEventListener("dragenter", (e) => {
      e.preventDefault();
      dragDepth += 1;
      stageViewportEl.classList.add("is-dragover");
      $("stageDropHint")?.classList.remove("hidden");
    });
    stageViewportEl.addEventListener("dragover", (e) => {
      e.preventDefault();
      if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
    });
    stageViewportEl.addEventListener("dragleave", () => {
      dragDepth = Math.max(0, dragDepth - 1);
      if (dragDepth === 0) {
        stageViewportEl.classList.remove("is-dragover");
        $("stageDropHint")?.classList.add("hidden");
      }
    });
    stageViewportEl.addEventListener("drop", (e) => {
      e.preventDefault();
      dragDepth = 0;
      stageViewportEl.classList.remove("is-dragover");
      $("stageDropHint")?.classList.add("hidden");
      const file = e.dataTransfer?.files?.[0];
      if (file) handleTestingFileUpload(file);
    });
  }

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

  // ---------- Training: Agent-Operated Mode, Drawers & Inline Manual Mode ----------
  function syncStudioBackdrop() {
    const anyOpen = Boolean(state.activityDrawerOpen || state.showTechDetails || state.calibrationDrawerOpen);
    const backdrop = $("studioDrawerBackdrop");
    if (backdrop) {
      backdrop.classList.toggle("is-visible", anyOpen);
      backdrop.setAttribute("aria-hidden", String(!anyOpen));
    }
  }

  function closeAllStudioDrawers() {
    if (state.activityDrawerOpen) setActivityDrawerOpen(false);
    if (state.showTechDetails) {
      state.showTechDetails = false;
      applyTechDetailsToggle();
    }
    if (state.calibrationDrawerOpen) setCalibrationDrawerOpen(false);
  }

  $("studioDrawerBackdrop")?.addEventListener("click", closeAllStudioDrawers);

  function syncStep6ManualView() {
    const showManualClip = Boolean(isStepTakenOver("labels") && state.step6ManualClipOpen);
    const queueView = $("step6QueueView");
    const manualPanel = $("labelManualOverridePanel");
    if (queueView) queueView.classList.toggle("hidden", showManualClip);
    if (manualPanel) manualPanel.classList.toggle("hidden", !showManualClip);
    if (showManualClip) {
      const vid = $("labelVideo");
      if (vid && !vid.getAttribute("src")) loadLabelClip($("labelSourceSelect")?.value || "");
    } else if (state.labelPlaying) {
      stopLabelPlayback();
    }
  }

  function isStepTakenOver(stepId) {
    return Boolean(stepId && state.stepTakeover[stepId]);
  }

  function syncTakeoverDerivedState() {
    state.trainingManualOverride = Object.values(state.stepTakeover).some(Boolean);
    state.labelManualOverride = isStepTakenOver("labels");
  }

  function setStepTakeover(stepId, on) {
    if (!stepId) return;
    state.stepTakeover[stepId] = Boolean(on);
    if (!on && stepId === "labels" && state.labelPlaying) stopLabelPlayback();
    applyTrainingManualLock();
  }

  function applyTrainingManualLock() {
    syncTakeoverDerivedState();
    const activeTakeovers = Object.keys(state.stepTakeover).filter((id) => state.stepTakeover[id]);
    const btn = $("btnTrainingManualOverride");
    if (btn) {
      btn.setAttribute("aria-pressed", String(activeTakeovers.length > 0));
      btn.textContent = activeTakeovers.length > 0 ? `Takeover (${activeTakeovers.length})` : "Manual Mode";
    }
    const badge = $("trainingModeBadge");
    if (badge) badge.classList.add("hidden");

    const pill = $("wsTakeoverPill");
    if (pill) {
      pill.classList.toggle("hidden", activeTakeovers.length === 0);
      pill.textContent = activeTakeovers.length === 1 ? "Takeover on 1 step" : `Takeover on ${activeTakeovers.length} steps`;
    }

    applyLabelManualLock();
    renderJobDock();
    renderFlowBoard();
    if (state.activeTab === "training") renderTheater();
  }

  function applyTechDetailsToggle() {
    const panel = $("panel-training");
    const techSection = $("techDetailsPanel");
    const btn = $("btnToggleTechDetails");
    const on = Boolean(state.showTechDetails);
    if (panel) panel.classList.toggle("show-tech-details", on);
    if (techSection) {
      techSection.classList.toggle("is-open", on);
      techSection.setAttribute("aria-hidden", String(!on));
    }
    if (btn) {
      btn.setAttribute("aria-pressed", String(on));
      btn.classList.toggle("is-following", on);
    }
    if (on) {
      if (state.activityDrawerOpen) {
        state.activityDrawerOpen = false;
        $("activityDrawer")?.classList.remove("is-open");
        $("activityDrawer")?.setAttribute("aria-hidden", "true");
        $("activityPillBtn")?.setAttribute("aria-expanded", "false");
        $("activityPillBtn")?.classList.remove("is-open");
      }
      if (state.calibrationDrawerOpen) {
        state.calibrationDrawerOpen = false;
        $("calibrationDrawer")?.classList.remove("is-open");
        $("calibrationDrawer")?.setAttribute("aria-hidden", "true");
      }
    }
    syncStudioBackdrop();
    renderCalibration();
  }

  $("btnCloseTechDrawer")?.addEventListener("click", () => {
    state.showTechDetails = false;
    applyTechDetailsToggle();
  });

  function setActivityDrawerOpen(open) {
    state.activityDrawerOpen = Boolean(open);
    const drawer = $("activityDrawer");
    const pill = $("activityPillBtn");
    if (drawer) {
      drawer.classList.toggle("is-open", state.activityDrawerOpen);
      drawer.setAttribute("aria-hidden", String(!state.activityDrawerOpen));
    }
    if (pill) {
      pill.setAttribute("aria-expanded", String(state.activityDrawerOpen));
      pill.classList.toggle("is-open", state.activityDrawerOpen);
    }
    if (state.activityDrawerOpen) {
      if (state.showTechDetails) {
        state.showTechDetails = false;
        $("panel-training")?.classList.remove("show-tech-details");
        $("techDetailsPanel")?.classList.remove("is-open");
        $("techDetailsPanel")?.setAttribute("aria-hidden", "true");
        $("btnToggleTechDetails")?.setAttribute("aria-pressed", "false");
        $("btnToggleTechDetails")?.classList.remove("is-following");
      }
      if (state.calibrationDrawerOpen) {
        state.calibrationDrawerOpen = false;
        $("calibrationDrawer")?.classList.remove("is-open");
        $("calibrationDrawer")?.setAttribute("aria-hidden", "true");
      }
    }
    syncStudioBackdrop();
  }

  $("activityPillBtn")?.addEventListener("click", () => setActivityDrawerOpen(!state.activityDrawerOpen));
  $("btnCloseActivityDrawer")?.addEventListener("click", () => setActivityDrawerOpen(false));

  $("btnActivityTogglePaths")?.addEventListener("click", () => {
    state.activityShowPaths = !state.activityShowPaths;
    const btn = $("btnActivityTogglePaths");
    if (btn) btn.setAttribute("aria-pressed", String(state.activityShowPaths));
    $("activityDrawer")?.classList.toggle("show-paths", state.activityShowPaths);
    renderAgentLog(false);
  });

  $("btnActivityToggleLogs")?.addEventListener("click", () => {
    state.activityShowLogs = !state.activityShowLogs;
    renderJobDock();
  });

  document.querySelectorAll("[data-activity-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activityFilter = btn.dataset.activityFilter || "all";
      document.querySelectorAll("[data-activity-filter]").forEach((b) => {
        const active = b.dataset.activityFilter === state.activityFilter;
        b.classList.toggle("active", active);
        b.setAttribute("aria-pressed", String(active));
      });
      renderAgentLog(false);
    });
  });

  function setCalibrationDrawerOpen(open) {
    state.calibrationDrawerOpen = Boolean(open);
    const drawer = $("calibrationDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", state.calibrationDrawerOpen);
      drawer.setAttribute("aria-hidden", String(!state.calibrationDrawerOpen));
    }
    $("btnToggleCalibration")?.setAttribute("aria-expanded", String(state.calibrationDrawerOpen));
    $("btnToggleCalibration")?.classList.toggle("is-following", state.calibrationDrawerOpen);
    if (state.calibrationDrawerOpen) {
      if (state.activityDrawerOpen) {
        state.activityDrawerOpen = false;
        $("activityDrawer")?.classList.remove("is-open");
        $("activityDrawer")?.setAttribute("aria-hidden", "true");
        $("activityPillBtn")?.setAttribute("aria-expanded", "false");
        $("activityPillBtn")?.classList.remove("is-open");
      }
      if (state.showTechDetails) {
        state.showTechDetails = false;
        $("panel-training")?.classList.remove("show-tech-details");
        $("techDetailsPanel")?.classList.remove("is-open");
        $("techDetailsPanel")?.setAttribute("aria-hidden", "true");
        $("btnToggleTechDetails")?.setAttribute("aria-pressed", "false");
        $("btnToggleTechDetails")?.classList.remove("is-following");
      }
      refreshCalibration();
    }
    syncStudioBackdrop();
  }

  $("btnToggleCalibration")?.addEventListener("click", () => setCalibrationDrawerOpen(!state.calibrationDrawerOpen));
  $("btnCloseCalibration")?.addEventListener("click", () => setCalibrationDrawerOpen(false));

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeAllStudioDrawers();
    }
  });

  async function fetchRubrics() {
    try {
      const data = await api("/api/rubrics");
      state.rubrics = Array.isArray(data) ? data : [];
      if (state.activeTab === "training") renderFlowBoard();
    } catch {
      // Leave empty if server not reachable yet.
    }
  }

  const btnToggleTechDetails = $("btnToggleTechDetails");
  if (btnToggleTechDetails) {
    btnToggleTechDetails.addEventListener("click", () => {
      state.showTechDetails = !state.showTechDetails;
      applyTechDetailsToggle();
    });
  }

  const btnLabelTechDetails = $("btnLabelTechDetails");
  if (btnLabelTechDetails) {
    btnLabelTechDetails.addEventListener("click", () => {
      state.showTechDetails = !state.showTechDetails;
      applyTechDetailsToggle();
    });
  }

  const btnLabelFollowLive = $("btnLabelFollowLive");
  if (btnLabelFollowLive) {
    btnLabelFollowLive.addEventListener("click", () => {
      state.labelFollowLive = !state.labelFollowLive;
      btnLabelFollowLive.setAttribute("aria-pressed", String(state.labelFollowLive));
      btnLabelFollowLive.classList.toggle("is-following", state.labelFollowLive);
      btnLabelFollowLive.textContent = state.labelFollowLive ? "Following live" : "Follow live";
      if (state.labelFollowLive) {
        const liveLease = Object.values(state.activeLeasesByRep)[0];
        if (liveLease) {
          state.selectedRepKey = `rep:${liveLease.rep_id}`;
          state.labelStatusFilter = "all";
        }
        renderLabelBrowser();
      }
    });
  }

  const btnFollowLive = $("btnFollowLive");
  if (btnFollowLive) {
    btnFollowLive.addEventListener("click", () => {
      const currentShown = getTheaterStationId();
      state.followLiveStage = !state.followLiveStage;
      if (state.followLiveStage) {
        state.selectedStationId = null;
        state.selectedCanvasNode = null;
      } else if (!state.selectedStationId) {
        state.selectedStationId = currentShown;
      }
      renderFlowBoard();
      renderTheater();
    });
  }

  // ---------- Training Step Workspace: AI agent leads, per-step human takeover ----------
  const STEP_ORDER = ["seeing_model", "videos", "dots", "splits", "reps", "labels", "trained", "bundle"];

  const SPINE_SHORT_TITLES = {
    seeing_model: "Seeing Model",
    videos: "Videos",
    dots: "Body Dots",
    splits: "Splits",
    reps: "Rep Cards",
    labels: "Labels",
    trained: "Train",
    bundle: "Bundle",
  };

  const STEP_GROUPS = [
    { label: "Inputs", ids: ["seeing_model", "videos"] },
    { label: "Dataset & Labels", ids: ["dots", "splits", "reps", "labels"] },
    { label: "Model & Export", ids: ["trained", "bundle"] },
  ];

  function groupLabelForStep(stepId) {
    const g = STEP_GROUPS.find((grp) => grp.ids.includes(stepId));
    return g ? g.label : "Pipeline";
  }

  const STEP_WORKSPACE_META = {
    seeing_model: {
      title: "Choose a seeing model",
      purpose: "The seeing model turns raw video into body-joint positions. Every dot table records its exact name, version, skeleton, and SHA-256 fingerprint so training and Testing see movement identically.",
      cli: "motions models list",
      mcpTools: "models_catalog, models_list, models_download, models_use",
      prompt:
        "Help me with Step 1 (Seeing Model) in motions-lab over MCP.\n" +
        "1. Call `server_health` and `pipeline_status`, then `models_catalog` and `models_list`.\n" +
        "2. Recommend a commercially clean Apache-2.0 seeing model for physiotherapy and Pilates (MoveNet Lightning for speed, Thunder for slower stretches and lying-down poses).\n" +
        "3. Ask me before downloading or switching. Use `models_download` (`catalog_id`, `wait: true`) and `models_use` (`model_id`), then confirm the active model's skeleton (`coco17`) and licence.",
    },
    videos: {
      title: "Import exercise videos",
      purpose: "Bring in real exercise clips from this computer or a public dataset manifest. Record person IDs, camera view, and dataset licence so later steps stay clean and compliant.",
      cli: "motions videos import --path ./clip.mp4 --person-id person_01 --exercise-id squat",
      mcpTools: "dataset_import, videos_import, videos_list",
      prompt:
        "Help me with Step 2 (Videos) in motions-lab over MCP.\n" +
        "1. Call `pipeline_status` and `videos_list` to see what is already imported.\n" +
        "2. Ask me where the videos or dataset manifest live, which exercise(s) they cover, and their dataset licence before importing.\n" +
        "3. Prefer `dataset_import` for manifests (keeps licence, dataset, and camera_view metadata), or `videos_import` for single files (`path`, `person_id`, `exercise_id`, optional `camera_view` side/front/other and `licence`).\n" +
        "4. Report total clips and unique `person_id`s — we need clips from at least 2 different people.",
    },
    dots: {
      title: "Extract body dots",
      purpose: "Run the seeing model over each imported clip to save joint positions and confidence scores over time. The judging model learns from these dot tables, never raw pixels.",
      cli: "motions extract --wait",
      mcpTools: "extract_dots, jobs_wait, videos_dots_summary",
      prompt:
        "Help me run Step 3 (Body Dots) in motions-lab over MCP.\n" +
        "1. Call `pipeline_status` to confirm an active seeing model and imported videos.\n" +
        "2. Run `extract_dots` with `skip_existing: true` and `wait: false`, then track it with `jobs_wait` (or `jobs_get`).\n" +
        "3. If any videos fail, inspect the job logs and tell me why in plain English (missing model, unreadable video, or low-confidence detections).\n" +
        "4. Use `videos_dots_summary` on processed clips to summarize frame counts and mean keypoint scores, and confirm `pose_model_sha256` matches our active seeing model.",
    },
    splits: {
      title: "Split by person, never by clip",
      purpose: "Hold out whole people for validation and testing so the model cannot memorize body shapes. Locking the test split freezes it for honest before/after comparisons.",
      cli: "motions splits auto",
      mcpTools: "splits_auto, splits_lock, videos_update",
      prompt:
        "Help me with Step 4 (Person Splits) in motions-lab over MCP.\n" +
        "1. Call `pipeline_status` and `videos_list` and verify `split_health.ok` (no person in more than one split).\n" +
        "2. If there are fewer than 2 unique people, warn me that unseen-person testing is not reliable yet and suggest importing more people.\n" +
        "3. Run `splits_auto` (train_ratio 0.7, val_ratio 0.15 unless I say otherwise) and show me the resulting people counts per split.\n" +
        "4. Do NOT call `splits_lock` until I explicitly confirm — it permanently freezes test membership.",
    },
    reps: {
      title: "Build rep evidence cards",
      purpose: "Find repetitions in body dots and turn each one into a picture grid, joint-angle chart, and checklist card that reviewers can judge consistently.",
      cli: "motions reps propose --wait",
      mcpTools: "reps_propose, jobs_wait, reps_list",
      prompt:
        "Help me with Step 5 (Rep Cards) in motions-lab over MCP.\n" +
        "1. Call `pipeline_status` and `reps_list` to see how many clips have dot tables and existing cards.\n" +
        "2. Run `reps_propose` (`wait: false`, `keyframes: 9`) and track it with `jobs_wait`.\n" +
        "3. When it finishes, call `reps_list` and summarize card counts by exercise, plus any clips where 0 reps were found and why (wrong exercise label, camera angle, or too few cycles).",
    },
    labels: {
      title: "Label and verify reps",
      purpose: "AI reviewers score each rep against its exercise checklist while code checks measurements and flags contradictions. Only Accepted or Gold reps are used to train.",
      cli: "motions label next --help",
      mcpTools: "label_next_task, label_submit, label_disputed, label_resolve, label_calibrate",
      prompt:
        "Start a rep labeling session using the `motions` MCP server (no external API key needed — you are the reviewer).\n" +
        "1. Call `label_summary` and `rubrics_list` to see queue counts and active rubric faults.\n" +
        "2. Pull tasks with `label_next_task(model=\"<your-model-name>\", image_format=\"jpeg\")`. After viewing an exercise's `reference.png` once, pass `include_reference: false` to keep context lean.\n" +
        "3. Inspect `grid.png`, `chart.png`, and `metrics.json`, answer every active LLM fault (`yes`, `no`, or `cant_tell`) with specific frame evidence, and call `label_submit`.\n" +
        "4. Use `label_release` on any lease you cannot finish. At the end, report consensus counts and list disputed reps (`label_disputed`) for human review. If you built-in batch labeling instead is wanted, explain `label_autolabel` requires a server-side API key env.",
    },
    trained: {
      title: "Train and benchmark models",
      purpose: "Compare simple angle rules, a small supervised model, and self-supervised models on the exact same person splits. A new run replaces the live model only if it wins on the locked test set.",
      cli: "motions train --wait",
      mcpTools: "train_start, jobs_wait, runs_list, benchmark_get",
      prompt:
        "Help me run Step 7 (Train & Benchmark) in motions-lab over MCP.\n" +
        "1. Call `server_health` and `pipeline_status` to confirm Python training readiness and accepted/gold labels in BOTH train and test splits.\n" +
        "2. Ask me to confirm before launching `train_start` (defaults are fine unless I specify `epochs`). Run with `wait: false` and track with `jobs_wait`.\n" +
        "3. When it completes, call `benchmark_get` and `runs_list` and explain in plain English: which model won (Angle Rules vs Supervised TCN vs JEPA/MAE), whether it beat the baselines, its locked-test score, and whether champion/challenger promotion updated the live bundle.",
    },
    bundle: {
      title: "Verify and use your model",
      purpose: "Package the winning ONNX judging model, seeing model checksums, and bridge settings into one self-contained bundle folder for private on-device Testing.",
      cli: "motions bundle verify",
      mcpTools: "bundle_verify, bundle_load, runs_promote",
      prompt:
        "Help me with Step 8 (Bundle) in motions-lab over MCP.\n" +
        "1. Call `runs_list` and `pipeline_status` to identify the live champion run and bundle folder.\n" +
        "2. Run `bundle_verify` to check `manifest.json`, bridge version, SHA-256 checksums of pose and judging models, and ONNX smoke inference. Report any failure plainly.\n" +
        "3. If verification passes and this is not the currently loaded bundle, call `bundle_load` (ask me first if switching from another folder). Never call `runs_promote` without my explicit confirmation.\n" +
        "4. Tell me when the bundle is ready for human evaluation on the Testing view.",
    },
  };

  function buildFullPipelinePrompt() {
    return (
      "Guide me through the `motions` 8-step training pipeline over MCP (or run it step by step with me).\n" +
      "1. Call `server_health` and `pipeline_status` right now to find our exact current step and next action.\n" +
      "2. Explain in plain English what is already done and what is next. Ask me for any missing inputs (dataset path or video folder, exercise, person IDs, and dataset licence).\n" +
      "3. Enforce strict person-level splits (`split_health.ok`) and dataset licence hygiene (`commercial_ok`).\n" +
      "4. Run background jobs with `wait: false` and track them with `jobs_wait`. Pause and ask my confirmation before irreversible steps (`splits_lock`, `train_start`, `runs_promote`).\n" +
      "5. For labeling, either ask whether to use `label_autolabel` (needs server API key env) or run a vision labeling session with `label_next_task` + `label_submit`, then `label_calibrate` once expert gold labels exist.\n" +
      "6. After training, compare `benchmark_get` and `runs_list`, verify with `bundle_verify`, and load with `bundle_load` so I can evaluate on Testing."
    );
  }

  function getStepMeta(stepId) {
    return STEP_WORKSPACE_META[stepId] || STEP_WORKSPACE_META.seeing_model;
  }

  function getStepsForRender() {
    const serverSteps = Array.isArray(state.pipelineStatus?.steps) ? state.pipelineStatus.steps : [];
    return STEP_ORDER.map((id) => {
      const s = serverSteps.find((it) => it && it.id === id);
      return s || { id, title: SPINE_SHORT_TITLES[id], done: false, detail: "", blocked_reason: null };
    });
  }

  function getPipelineTargetStepId() {
    const naId = state.pipelineStatus?.next_action?.step_id;
    const steps = getStepsForRender();
    if (naId && STEP_ORDER.includes(naId) && !steps.find((s) => s.id === naId)?.done) return naId;
    const firstUndone = steps.find((s) => !s.done);
    if (firstUndone) return firstUndone.id;
    return steps.length ? "bundle" : "seeing_model";
  }

  function getActiveOrTargetStepId() {
    const running = getRunningJobs().sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0));
    if (running[0]?.step_id && STEP_ORDER.includes(running[0].step_id)) return running[0].step_id;

    const now = Date.now();
    const recentEntries = Object.entries(state.recentStepActivity)
      .filter(([, rec]) => rec && rec.expires_at_ms > now && rec.actor !== "ui")
      .sort((a, b) => (b[1].ts_ms || 0) - (a[1].ts_ms || 0));
    if (recentEntries[0]?.[0] && STEP_ORDER.includes(recentEntries[0][0])) return recentEntries[0][0];

    if (Object.keys(state.activeLeasesByRep).length > 0) return "labels";
    return getPipelineTargetStepId();
  }

  function getTheaterStationId() {
    if (!state.followLiveStage && state.selectedStationId && STEP_ORDER.includes(state.selectedStationId)) {
      return state.selectedStationId;
    }
    return getActiveOrTargetStepId();
  }

  function selectPipelineStep(stepId, opts = {}) {
    if (!STEP_ORDER.includes(stepId)) return;
    state.followLiveStage = Boolean(opts.followLive);
    state.selectedStationId = stepId;
    if (stepId === "labels") {
      state.trainingSubTab = "review";
    } else if (stepId === "trained" || stepId === "bundle") {
      state.trainingSubTab = "models";
      if (stepId === "bundle") state.trModelsOptionsOpen = true;
    } else {
      state.trainingSubTab = "dataset";
      if (stepId === "seeing_model") state.trDatasetPanel = "model";
      else if (stepId === "videos") state.trDatasetPanel = "import";
      else state.trDatasetPanel = "prep";
    }
    if (state.activeTab === "training" && location.hash !== `#training/${state.trainingSubTab}`) {
      history.replaceState(null, "", `#training/${state.trainingSubTab}`);
    }
    renderFlowBoard();
    renderTheater();
  }

  function setTrainingSubTab(subTab, opts = {}) {
    const allowed = new Set(["overview", "dataset", "review", "models"]);
    const target = allowed.has(subTab) ? subTab : "overview";
    if (state.trainingSubTab === "review" && target !== "review" && state.labelPlaying) {
      stopLabelPlayback();
    }
    state.trainingSubTab = target;
    if (opts.panel !== undefined && target === "dataset") state.trDatasetPanel = opts.panel;
    if (target === "review") {
      state.selectedStationId = "labels";
      state.followLiveStage = false;
    } else if (target === "models") {
      state.selectedStationId = state.bundleLoaded ? "bundle" : "trained";
      state.followLiveStage = false;
    }
    if (state.activeTab === "training") {
      const hashTarget = target === "overview" ? "#training" : `#training/${target}`;
      if (location.hash !== hashTarget) history.replaceState(null, "", hashTarget);
    }
    renderTrainingWorkspace();
  }

  function computePipelineStages() {
    const videos = state.index?.videos || [];
    const models = state.index?.models || [];
    const activeModelId = state.index?.active_pose_model_id || "";
    const hasModel = Boolean(activeModelId && models.some((m) => m.model_id === activeModelId)) || models.length > 0;
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const sh = state.pipelineStatus?.split_health;
    const recs = sh?.summary?.recordings_per_split || {};
    const tr = Number(recs.train || 0);
    const te = Number(recs.test || 0);
    const splitHealthy = Boolean(sh?.ok) && tr > 0 && te > 0;
    const cards = state.repCards || [];
    const labelsStep = computeStepStatus("labels");
    const items = buildLabelBrowserItems();
    const readyLabels = items.filter((it) => it.status === "accepted" || it.status === "gold").length;
    const disputed = items.filter((it) => it.status === "disputed").length;
    const runs = state.trainingRuns || [];

    const s1 = (hasModel ? 50 : 0) + (videos.length > 0 ? 50 : 0);
    const s2 = videos.length === 0
      ? 0
      : Math.min(100, Math.round((withDots / videos.length) * 34) + (splitHealthy ? 33 : 0) + (cards.length > 0 ? 33 : 0));
    const s3 = (labelsStep.done && disputed === 0)
      ? 100
      : items.length > 0
        ? Math.min(99, Math.round((readyLabels / items.length) * 100))
        : 0;
    const s4 = state.bundleLoaded ? 100 : (runs.length > 0 ? 50 : 0);

    const runningJobs = getRunningJobs();
    const runningStepIds = new Set(runningJobs.map((j) => j.step_id).filter(Boolean));
    const hasSplitLeak = Boolean(videos.length > 0 && sh && sh.ok === false);

    const stages = [
      {
        id: "inputs",
        num: "1",
        label: "01 · Inputs",
        tab: "dataset",
        panel: hasModel ? "import" : "model",
        pct: s1,
        done: s1 === 100,
        working: runningStepIds.has("seeing_model") || runningStepIds.has("videos"),
        error: false,
        warn: false,
        sub: hasModel && videos.length
          ? `${activeModelId} · ${videos.length} clip${videos.length === 1 ? "" : "s"}`
          : hasModel
            ? `${activeModelId} · No clips yet`
            : videos.length
              ? `No model · ${videos.length} clip${videos.length === 1 ? "" : "s"}`
              : "Pick a seeing model & add clips",
      },
      {
        id: "prep",
        num: "2",
        label: "02 · Prep",
        tab: "dataset",
        panel: "prep",
        pct: s2,
        done: s2 === 100 && !hasSplitLeak,
        working: runningStepIds.has("dots") || runningStepIds.has("splits") || runningStepIds.has("reps"),
        error: hasSplitLeak,
        warn: false,
        sub: hasSplitLeak
          ? "Person overlap detected"
          : videos.length === 0
            ? "Waiting for videos"
            : `${withDots}/${videos.length} dots · ${splitHealthy ? "Splits OK" : "No split"} · ${cards.length} reps`,
      },
      {
        id: "review",
        num: "3",
        label: "03 · Review",
        tab: "review",
        panel: null,
        pct: s3,
        done: s3 === 100,
        working: runningStepIds.has("labels") || Object.keys(state.activeLeasesByRep).length > 0,
        error: false,
        warn: disputed > 0,
        sub: disputed > 0
          ? `${readyLabels} accepted · ${disputed} disputed`
          : items.length > 0
            ? `${readyLabels} of ${items.length} ready`
            : "Queue empty",
        disputed,
      },
      {
        id: "model",
        num: "4",
        label: "04 · Model",
        tab: "models",
        panel: null,
        pct: s4,
        done: s4 === 100,
        working: runningStepIds.has("trained") || runningStepIds.has("bundle"),
        error: false,
        warn: false,
        sub: state.bundleLoaded
          ? "Verified & live in Testing"
          : runs.length > 0
            ? `${runs.length} run${runs.length === 1 ? "" : "s"} saved · Load bundle`
            : "Not trained · Angle Rules live",
      },
    ];

    let activeIdx = stages.findIndex((s) => s.working);
    if (activeIdx < 0) activeIdx = stages.findIndex((s) => !s.done);
    if (activeIdx < 0) activeIdx = 3;

    const overallPct = Math.round((s1 + s2 + s3 + s4) / 4);
    return { stages, activeIdx, overallPct, disputed, readyLabels, totalLabels: items.length, withDots, videos, splitHealthy, cards, runs };
  }

  function getPromptPresetText(presetKey) {
    if (presetKey === "import") {
      return `${STEP_WORKSPACE_META.seeing_model.prompt}\n\nThen continue with:\n${STEP_WORKSPACE_META.videos.prompt}`;
    }
    if (presetKey === "prep") {
      return "Run the automated prep steps in `motions` over MCP:\n1. Call `extract_dots` (`skip_existing: true`, wait with `jobs_wait`).\n2. Call `splits_auto` and verify `split_health.ok` (never lock test without asking me).\n3. Call `reps_propose` (`keyframes: 9`, wait with `jobs_wait`) and summarize rep counts.";
    }
    if (presetKey === "label") return STEP_WORKSPACE_META.labels.prompt;
    if (presetKey === "train") {
      return "Check `pipeline_status` over MCP. Once accepted/gold labels exist in both train and test splits, ask me to confirm `splits_lock` and `train_start`, wait with `jobs_wait`, compare `benchmark_get` vs Angle Rules, and verify with `bundle_verify`.";
    }
    return buildFullPipelinePrompt();
  }

  function getAutoPresetKey(computed) {
    const idx = computed.activeIdx;
    if (idx === 0) return "import";
    if (idx === 1) return "prep";
    if (idx === 2) return "label";
    return "train";
  }

  function trStageLabelForStep(stepId) {
    if (stepId === "seeing_model" || stepId === "videos") return "01 · Inputs";
    if (stepId === "dots" || stepId === "splits" || stepId === "reps") return "02 · Prep";
    if (stepId === "labels") return "03 · Review";
    if (stepId === "trained" || stepId === "bundle") return "04 · Model";
    return "System";
  }

  function renderTrainingTabs(computed) {
    const sub = state.trainingSubTab || "overview";
    document.querySelectorAll("#trainingTabBar [data-tr-tab]").forEach((btn) => {
      const active = btn.dataset.trTab === sub;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", String(active));
    });
    document.querySelectorAll("#panel-training .tr-tab-panel").forEach((panel) => {
      const match = panel.dataset.trPanel === sub;
      panel.classList.toggle("active", match);
      panel.hidden = !match;
    });

    setText($("trTabDatasetCount"), String(computed.videos.length));
    setText($("trTabReviewCount"), String(computed.disputed > 0 ? computed.disputed : computed.totalLabels));
    const reviewDot = $("trTabReviewDot");
    if (reviewDot) reviewDot.classList.toggle("hidden", computed.disputed === 0);
    setText($("trTabModelsCount"), String(computed.runs.length));

    const agentBtn = $("trAgentStatusBtn");
    const agentDot = $("trAgentStatusDot");
    const agentText = $("trAgentStatusText");
    if (agentBtn && agentDot && agentText) {
      const running = getRunningJobs();
      if (running.length > 0) {
        agentDot.className = "status-dot warn";
        setText(agentText, `Running · ${running.length} job${running.length === 1 ? "" : "s"}`);
      } else if (state.activityConnected) {
        agentDot.className = "status-dot ok";
        setText(agentText, "MCP Ready");
      } else {
        agentDot.className = "status-dot connecting";
        setText(agentText, "Reconnecting…");
      }
    }
  }

  function renderTrainingOverview(computed) {
    const overallPill = $("trOverallPill");
    if (overallPill) {
      const activeNum = computed.activeIdx + 1;
      setText(overallPill, computed.overallPct === 100
        ? "100% complete · Ready in Testing"
        : `${computed.overallPct}% overall · Stage ${activeNum} active`);
      overallPill.className = computed.overallPct === 100 ? "badge ok mono" : "badge accent mono";
    }

    const flowEl = $("trPipelineFlow");
    if (flowEl) {
      const sig = computed.stages.map((s, i) => `${s.id}:${s.pct}:${s.done}:${s.working}:${s.error}:${s.warn}:${i === computed.activeIdx}:${s.sub}`).join("|");
      renderIntoIfChanged(flowEl, sig, computed.stages.map((s, i) => {
        const isActive = i === computed.activeIdx && !s.done;
        const cardCls = `tr-stage-card${s.error ? " is-error" : s.done ? " is-done" : isActive ? " is-active" : ""}`;
        const pctCls = `tr-sc-pct${s.error ? " is-error" : s.done ? " is-pass" : s.warn ? " is-warn" : ""}`;
        const fillCls = `tr-tick-fill${s.warn || (isActive && !s.done) ? " is-warn" : ""}`;
        const nodeContent = s.done
          ? `<svg class="icon" style="width:12px;height:12px" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3.5 8.2 3 3 6-6.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
          : s.working
            ? `<span class="mini-spinner" aria-hidden="true"></span>`
            : s.num;
        const cardHtml = `
          <button type="button" class="${cardCls}" data-tr-stage-tab="${s.tab}"${s.panel ? ` data-tr-stage-panel="${s.panel}"` : ""}>
            <div class="tr-sc-top">
              <div class="tr-sc-title-group">
                <span class="tr-sc-node">${nodeContent}</span>
                <span class="tr-sc-name">${escapeHtml(s.label)}</span>
                ${isActive ? `<span class="tr-sc-active-pill">Active</span>` : ""}
              </div>
              <span class="${pctCls}">${s.pct}%</span>
            </div>
            <div class="tr-tick-meter" aria-hidden="true"><div class="${fillCls}" style="transform:scaleX(${(Math.max(0, Math.min(100, s.pct)) / 100).toFixed(3)})"></div></div>
            <div class="tr-sc-foot">${s.disputed > 0 ? `${computed.readyLabels} accepted · <span class="tr-sc-foot-warn">${s.disputed} disputed</span>` : escapeHtml(s.sub)}</div>
          </button>`;
        if (i === computed.stages.length - 1) return cardHtml;
        const arrowCls = s.done ? (i + 1 === computed.activeIdx ? " is-active" : " is-pass") : "";
        const dashAttr = s.done ? "" : ` stroke-dasharray="3 3"`;
        return `${cardHtml}
          <div class="tr-flow-arrow${arrowCls}" aria-hidden="true">
            <svg width="26" height="16" viewBox="0 0 26 16" fill="none">
              <path d="M2 8h18" stroke="currentColor" stroke-width="1.8"${dashAttr} stroke-linecap="round"/>
              <path d="M16 3.5 21.5 8 16 12.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>`;
      }).join(""));
    }

    // Agent Reports (2 calm status cards)
    const reportsMount = $("trAgentReportsMount");
    if (reportsMount) {
      const sh = state.pipelineStatus?.split_health;
      const splitLeak = Boolean(computed.videos.length > 0 && sh && sh.ok === false);
      const lc = state.pipelineStatus?.label_counts || {};
      const canTrain = computed.withDots > 0 && Number(lc.accepted_train || 0) > 0 && Number(lc.accepted_test || 0) > 0;
      const models = state.index?.models || [];

      let card1;
      if (splitLeak) {
        card1 = { cls: "is-alert", kicker: "Split leakage detected", text: sh?.error || "A person appears in more than one split.", btn: "Fix in Dataset →", action: "goto-tr-tab", tab: "dataset", panel: "prep" };
      } else if (computed.disputed > 0) {
        card1 = { cls: "is-warn", kicker: "Needs your decision", text: `${computed.disputed} disputed rep label${computed.disputed === 1 ? "" : "s"} need your call before training.`, btn: `Review ${computed.disputed} dispute${computed.disputed === 1 ? "" : "s"} →`, action: "review-disputed" };
      } else if (models.length === 0) {
        card1 = { cls: "is-accent", kicker: "Step 1 · Setup", text: "Choose a commercially clean Apache-2.0 seeing model to begin.", btn: "Choose seeing model →", action: "goto-tr-tab", tab: "dataset", panel: "model" };
      } else if (computed.videos.length === 0) {
        card1 = { cls: "is-accent", kicker: "Next step · Import", text: "No training clips imported yet. Upload videos or paste a local path.", btn: "Add videos →", action: "goto-tr-tab", tab: "dataset", panel: "import" };
      } else if (computed.withDots < computed.videos.length) {
        const rem = computed.videos.length - computed.withDots;
        card1 = { cls: "is-accent", kicker: "Next step · Prep", text: `${rem} clip${rem === 1 ? "" : "s"} still need body dots extracted before splitting and labeling.`, btn: "Open Dataset & Prep →", action: "goto-tr-tab", tab: "dataset", panel: "prep" };
      } else if (!computed.splitHealthy) {
        card1 = { cls: "is-accent", kicker: "Next step · Splits", text: "Assign person-level Train / Val / Test splits so people never leak across partitions.", btn: "Assign person splits →", action: "goto-tr-tab", tab: "dataset", panel: "prep" };
      } else if (computed.cards.length === 0) {
        card1 = { cls: "is-accent", kicker: "Next step · Rep cards", text: "Generate rep evidence cards from your extracted body dots for review.", btn: "Generate rep cards →", action: "goto-tr-tab", tab: "dataset", panel: "prep" };
      } else if (!canTrain) {
        card1 = { cls: "is-accent", kicker: "Next step · Review", text: "Score reps in Review so both Train and Test splits have accepted or gold labels.", btn: "Open Review →", action: "goto-tr-tab", tab: "review" };
      } else if (!state.bundleLoaded) {
        card1 = { cls: "is-accent", kicker: "Ready to train", text: "All data and label checks pass. Train and benchmark models on locked splits.", btn: "Open Models →", action: "goto-tr-tab", tab: "models" };
      } else {
        card1 = { cls: "is-ok", kicker: "Model ready", text: "A verified ONNX model bundle is loaded and ready for human Testing.", btn: "Open Testing →", action: "open-testing" };
      }

      const card2 = computed.videos.length > 0 && computed.splitHealthy && !splitLeak
        ? { cls: "is-ok", kicker: "Data & splits clean", text: `${computed.withDots}/${computed.videos.length} body dots extracted with zero person leakage across splits.`, btn: "Open Dataset →", action: "goto-tr-tab", tab: "dataset", panel: "" }
        : models.length > 0
          ? { cls: "is-ok", kicker: "Seeing model ready", text: `${state.index?.active_pose_model_id || models[0].model_id} is installed and ready to extract body dots.`, btn: "View Dataset →", action: "goto-tr-tab", tab: "dataset", panel: "model" }
          : { cls: "is-neutral", kicker: "On-device only", text: "Videos, dot tables, and trained bundles stay strictly on this computer.", btn: "Connect AI agent →", action: "open-settings", pref: "pref-env" };

      const rSig = `${card1.kicker}|${card1.text}|${card2.kicker}|${card2.text}`;
      renderIntoIfChanged(reportsMount, rSig, [card1, card2].map((c) => `
        <div class="tr-report-card ${c.cls}">
          <span class="tr-rc-kicker">${escapeHtml(c.kicker)}</span>
          <p class="tr-rc-text">${escapeHtml(c.text)}</p>
          <button type="button" class="tr-rc-btn" data-ws-action="${c.action}"${c.tab ? ` data-tr-tab-target="${c.tab}"` : ""}${c.panel ? ` data-tr-panel-target="${c.panel}"` : ""}${c.pref ? ` data-pref="${c.pref}"` : ""}>${escapeHtml(c.btn)}</button>
        </div>`).join(""));
    }

    // Recent Agent Activity ledger (latest 5 entries)
    const actMount = $("trRecentActivityMount");
    const recentEntries = state.agentLogEntries.slice().reverse().slice(0, 5);
    setText($("trRecentActivityMeta"), `${state.agentLogEntries.length} total event${state.agentLogEntries.length === 1 ? "" : "s"}`);
    if (actMount) {
      const aSig = recentEntries.map((e) => `${e.ts_ms || e.ts}:${e.summary}:${e.status}:${e.step_id}`).join("|");
      const aHtml = recentEntries.length === 0
        ? `<div class="tr-ledger-empty"><strong>No activity yet</strong><p>Connect an AI agent over MCP or start importing videos in Dataset — live actions will stream here.</p></div>`
        : `<table class="tr-ledger-table">
            <thead>
              <tr>
                <th>Action</th>
                <th>Stage</th>
                <th>Result</th>
                <th style="text-align:right">When</th>
              </tr>
            </thead>
            <tbody>
              ${recentEntries.map((e) => {
                const status = Number(e.status || 200);
                const ok = status < 400;
                const ts = e.ts_ms ? formatClockTime(e.ts_ms) : (e.ts ? String(e.ts).slice(11, 16) : "—");
                return `<tr class="is-clickable" data-ws-action="goto-step" data-step="${escapeHtml(e.step_id || "videos")}">
                  <td>${escapeHtml(e.summary || e.path || "Pipeline action")}</td>
                  <td class="mono" style="font-size:12px;color:var(--color-ink-secondary)">${escapeHtml(trStageLabelForStep(e.step_id))}</td>
                  <td><span class="badge ${ok ? "ok" : "error"}">${ok ? "OK" : `HTTP ${status}`}</span></td>
                  <td class="tr-num" style="color:var(--color-ink-secondary)">${escapeHtml(ts)}</td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>`;
      renderIntoIfChanged(actMount, aSig, aHtml);
    }

    // Instruct Your AI Agent prompt rail
    const activePreset = state.trPromptPreset || getAutoPresetKey(computed);
    setText($("trPromptText"), getPromptPresetText(activePreset));
    document.querySelectorAll("#trPromptPresets [data-tr-preset]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.trPreset === activePreset);
    });

    const directMount = $("trDirectActionsMount");
    if (directMount) {
      const dSig = `${computed.disputed > 0}|${computed.videos.length > 0}|${computed.withDots < computed.videos.length}`;
      renderIntoIfChanged(directMount, dSig, `
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-tr-tab" data-tr-tab-target="dataset" data-tr-panel-target="import">Add Videos</button>
        ${computed.disputed > 0
          ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="review-disputed">Review Disputes</button>`
          : computed.withDots < computed.videos.length
            ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-tr-tab" data-tr-tab-target="dataset" data-tr-panel-target="prep">Extract Dots</button>`
            : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-tr-tab" data-tr-tab-target="models">Open Models</button>`}`);
    }

    // Collapsed 8-step checks accordion
    const steps = getStepsForRender();
    const doneCount = steps.filter((s) => s.done).length;
    setText($("trAllChecksCount"), `(${doneCount}/${steps.length})`);
    const toggleBtn = $("btnTrToggleChecks");
    const checksList = $("trAllChecksList");
    if (toggleBtn) toggleBtn.setAttribute("aria-expanded", String(state.trChecksExpanded));
    if (checksList) {
      checksList.classList.toggle("hidden", !state.trChecksExpanded);
      if (state.trChecksExpanded) {
        const cSig = STEP_ORDER.map((id) => {
          const info = computeStepStatus(id);
          return `${id}:${info.done}:${info.badgeText}:${info.disputedCount}`;
        }).join("|");
        renderIntoIfChanged(checksList, cSig, STEP_ORDER.map((id, idx) => {
          const info = computeStepStatus(id);
          const rowCls = info.isError ? " is-error" : (info.disputedCount > 0 && id === "labels") ? " is-warn" : "";
          const stateCls = info.done ? " is-ok" : info.isError ? " is-error" : (info.disputedCount > 0 && id === "labels") ? " is-warn" : "";
          const stateText = info.done ? "Done" : (id === "labels" && info.disputedCount > 0) ? `${info.disputedCount} disputed` : info.badgeText;
          return `<button type="button" class="tr-check-row${rowCls}" data-ws-action="goto-step" data-step="${id}">
            <span class="tr-check-left"><span class="tr-check-idx">${idx + 1}</span><span>${escapeHtml(SPINE_SHORT_TITLES[id])}</span></span>
            <span class="tr-check-state${stateCls}">${escapeHtml(stateText)}</span>
          </button>`;
        }).join(""));
      }
    }
  }

  function renderTrainingDataset(computed) {
    const videos = computed.videos;
    const withDots = computed.withDots;
    const dotsPct = videos.length ? Math.round((withDots / videos.length) * 100) : 0;
    const sh = state.pipelineStatus?.split_health;
    const recs = sh?.summary?.recordings_per_split || {};
    const tr = Number(recs.train || 0);
    const va = Number(recs.val || 0);
    const te = Number(recs.test || 0);
    const splitPct = computed.splitHealthy ? 100 : (videos.length > 0 && (tr + va + te) > 0 ? 50 : 0);
    const processedReps = videos.filter((v) => v.reps_proposed).length;
    const repsPct = computed.cards.length > 0 ? 100 : (videos.length > 0 && processedReps > 0 ? 50 : 0);
    const activeModelId = state.index?.active_pose_model_id || "None";

    const tickBand = $("trDatasetTickBand");
    if (tickBand) {
      const tbSig = `${dotsPct}|${withDots}|${videos.length}|${activeModelId}|${splitPct}|${tr}|${va}|${te}|${sh?.ok}|${repsPct}|${computed.cards.length}`;
      renderIntoIfChanged(tickBand, tbSig, `
        <div class="tr-tick-cell">
          <div class="tr-tick-head">
            <span class="tr-tick-title">Body Dots</span>
            <span class="tr-tick-metric${dotsPct === 100 ? " is-pass" : ""}">${dotsPct}%</span>
          </div>
          <div class="tr-tick-meter" aria-hidden="true"><div class="tr-tick-fill" style="transform:scaleX(${(dotsPct / 100).toFixed(3)})"></div></div>
          <div class="tr-tick-foot">
            <span>${withDots} / ${videos.length} clips extracted</span>
            <button type="button" class="tr-inline-link mono" data-ws-action="toggle-ds-panel" data-panel="model">${escapeHtml(activeModelId)} ▾</button>
          </div>
        </div>
        <div class="tr-tick-cell">
          <div class="tr-tick-head">
            <span class="tr-tick-title">Person Splits</span>
            <span class="tr-tick-metric${computed.splitHealthy ? " is-pass" : splitPct > 0 ? " is-warn" : ""}">${splitPct}%</span>
          </div>
          <div class="tr-tick-meter" aria-hidden="true"><div class="tr-tick-fill${computed.splitHealthy ? "" : " is-warn"}" style="transform:scaleX(${(splitPct / 100).toFixed(3)})"></div></div>
          <div class="tr-tick-foot">
            <span>${sh?.ok === false && videos.length ? "Overlap detected" : computed.splitHealthy ? "Healthy · 0 leakage" : "Needs Train & Test"}</span>
            <span class="mono">${tr} / ${va} / ${te}</span>
          </div>
        </div>
        <div class="tr-tick-cell">
          <div class="tr-tick-head">
            <span class="tr-tick-title">Rep Cards</span>
            <span class="tr-tick-metric${computed.cards.length > 0 ? " is-pass" : ""}">${repsPct}%</span>
          </div>
          <div class="tr-tick-meter" aria-hidden="true"><div class="tr-tick-fill" style="transform:scaleX(${(repsPct / 100).toFixed(3)})"></div></div>
          <div class="tr-tick-foot">
            <span>${computed.cards.length} card${computed.cards.length === 1 ? "" : "s"} generated</span>
            <button type="button" class="tr-inline-link" data-ws-action="toggle-ds-panel" data-panel="prep">Configure ▾</button>
          </div>
        </div>`);
    }

    // Collapsible inline workspace panel (model / import / prep)
    const panelsMount = $("trDatasetPanelsMount");
    if (panelsMount) {
      const p = state.trDatasetPanel;
      let built = { sig: "none", html: "", after: null };
      if (p === "model") {
        const inner = buildStep1Body("seeing_model");
        built = {
          sig: `model|${inner.sig}`,
          html: `<div class="tr-drawer-panel">
            <div class="tr-drawer-panel-head">
              <h3>Seeing Model &amp; Custom ONNX Registration</h3>
              <div class="inline-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-models">Model Settings</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="close-ds-panel">Close</button>
              </div>
            </div>
            ${inner.html}
          </div>`,
          after: inner.after,
        };
      } else if (p === "import") {
        const mode = state.step2ImportMode || "upload";
        built = {
          sig: `import|${mode}|${state.lastImportPerson || ""}|${state.lastImportExercise || ""}|${state.lastImportLicence || ""}`,
          html: `<div class="tr-drawer-panel">
            <div class="tr-drawer-panel-head">
              <h3>Add Training Videos</h3>
              <div class="inline-actions">
                <button type="button" class="btn btn-sm ${mode === "upload" ? "btn-primary" : "btn-secondary"}" data-ws-action="step2-import-mode" data-mode="upload">Upload File</button>
                <button type="button" class="btn btn-sm ${mode === "path" ? "btn-primary" : "btn-secondary"}" data-ws-action="step2-import-mode" data-mode="path">Local Path</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="close-ds-panel">Close</button>
              </div>
            </div>
            ${buildStep2ImportForm(mode)}
          </div>`,
          after: null,
        };
      } else if (p === "prep") {
        const trRatio = Number(state.settings?.split_train_ratio ?? 0.7).toFixed(2).replace(/\.?0+$/, "") || "0.7";
        const vaRatio = Number(state.settings?.split_val_ratio ?? 0.15).toFixed(2).replace(/\.?0+$/, "") || "0.15";
        const seed = state.settings?.split_seed ?? 42;
        const locked = Boolean(state.pipelineStatus?.test_split_locked);
        built = {
          sig: `prep|${videos.length}|${withDots}|${locked}|${trRatio}|${vaRatio}|${seed}`,
          html: `<div class="tr-drawer-panel">
            <div class="tr-drawer-panel-head">
              <h3>Prep Controls — Body Dots, Person Splits &amp; Rep Cards</h3>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="close-ds-panel">Close</button>
            </div>
            <div class="ws-form-grid">
              <div class="ws-col-4">
                <div class="ws-inline-note" style="margin-bottom:8px"><strong>1. Body Dots</strong> — Extract COCO keypoints with active model.</div>
                <label class="ws-check-label" style="margin-bottom:8px"><input type="checkbox" id="wsExtractSkipExisting" checked /> Skip clips that already have dots</label>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-all" ${videos.length ? "" : "disabled"}>Extract Body Dots</button>
              </div>
              <div class="ws-col-4">
                <div class="ws-inline-note" style="margin-bottom:8px"><strong>2. Person Splits</strong> — Keep every person in one split only.</div>
                <form id="wsSplitOptionsForm" class="inline-actions" style="flex-wrap:wrap;gap:6px;margin-bottom:8px">
                  <input type="number" id="wsSplitTrainRatio" step="0.05" min="0.1" max="0.9" value="${trRatio}" style="width:68px" aria-label="Train ratio" title="Train share" />
                  <input type="number" id="wsSplitValRatio" step="0.05" min="0" max="0.5" value="${vaRatio}" style="width:68px" aria-label="Val ratio" title="Val share" />
                  <input type="number" id="wsSplitSeed" step="1" value="${seed}" style="width:64px" aria-label="Random seed" title="Seed" />
                  <button type="submit" class="btn btn-secondary btn-sm" ${videos.length ? "" : "disabled"}>Auto-Split</button>
                </form>
                ${!locked ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="lock-splits" ${trClipsReady(state) && teClipsReady(state) ? "" : "disabled"}>Lock Test Split</button>` : `<span class="badge ok">Test split locked</span>`}
              </div>
              <div class="ws-col-4">
                <div class="ws-inline-note" style="margin-bottom:8px"><strong>3. Rep Cards</strong> — Detect reps and render picture grids.</div>
                <form id="wsRepOptionsForm" class="inline-actions" style="flex-wrap:wrap;gap:6px;margin-bottom:8px">
                  <input type="number" id="wsRepKeyframes" min="4" max="16" value="9" style="width:64px" aria-label="Keyframes" title="Keyframes per card" />
                  <label class="ws-check-label"><input type="checkbox" id="wsRepOverwrite" /> Overwrite</label>
                  <button type="submit" class="btn btn-secondary btn-sm" ${withDots ? "" : "disabled"}>Generate Rep Cards</button>
                </form>
              </div>
            </div>
          </div>`,
          after: null,
        };
      }
      renderIntoIfChanged(panelsMount, built.sig, built.html, built.after);
    }

    // Dataset Ledger table
    const ledgerMount = $("trDatasetLedgerMount");
    if (ledgerMount) {
      const exFilter = state.trDatasetExerciseFilter || "all";
      const spFilter = state.trDatasetSplitFilter || "all";
      const editOn = Boolean(state.trDatasetEditMode);
      const filtered = videos.filter((v) => {
        if (exFilter !== "all" && v.exercise_id !== exFilter) return false;
        if (spFilter !== "all" && (v.split || "unassigned") !== spFilter) return false;
        return true;
      });
      const repCounts = {};
      for (const c of computed.cards) {
        if (c.video_id) repCounts[c.video_id] = (repCounts[c.video_id] || 0) + 1;
      }
      const lSig = [
        editOn, exFilter, spFilter, filtered.length,
        filtered.map((v) => `${v.video_id}:${v.person_id}:${v.exercise_id}:${v.split}:${Boolean(v.dot_table_path)}:${repCounts[v.video_id] || 0}:${v.licence || ""}`).join(","),
      ].join("|");

      const tableHtml = filtered.length === 0
        ? `<div class="tr-ledger-empty">
            <strong>${videos.length ? "No clips match these filters" : "No training clips yet"}</strong>
            <p>${videos.length ? "Clear the exercise or split filter to see your imported dataset." : "Upload exercise videos from this computer or import a local folder path. Training clips stay strictly isolated from Testing uploads."}</p>
            ${videos.length ? "" : `<button type="button" class="btn btn-primary btn-sm" data-ws-action="toggle-ds-panel" data-panel="import">+ Add Videos</button>`}
          </div>`
        : `<table class="tr-ledger-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Clip</th>
                <th>Person</th>
                <th>Exercise</th>
                <th>Dots</th>
                <th>Split</th>
                <th style="text-align:right">Reps</th>
                <th>Licence</th>
                ${editOn ? `<th style="text-align:right">Edit</th>` : ""}
              </tr>
            </thead>
            <tbody>
              ${filtered.map((v, i) => {
                const split = v.split || "unassigned";
                const splitBadge = split === "test" ? "warn" : split === "val" ? "accent" : "neutral";
                const repsN = repCounts[v.video_id] || 0;
                const dotScore = v.dot_table_path ? `<span class="badge ok">Extracted</span>` : `<span class="badge neutral">Pending</span>`;
                return `<tr>
                  <td class="tr-idx-col">${String(i + 1).padStart(2, "0")}</td>
                  <td>
                    <div class="tr-clip-stack">
                      <span class="tr-clip-primary">${escapeHtml(v.filename || v.video_id)}</span>
                      <span class="tr-clip-meta">${escapeHtml(v.camera_view || "unspecified")} view${v.dataset ? ` · ${escapeHtml(v.dataset)}` : ""}</span>
                    </div>
                  </td>
                  <td class="mono">${editOn
                    ? `<input type="text" data-video-id="${escapeHtml(v.video_id)}" data-video-field="person_id" value="${escapeHtml(v.person_id || "")}" style="width:110px" />`
                    : escapeHtml(v.person_id || "—")}</td>
                  <td>${editOn
                    ? `<select data-video-id="${escapeHtml(v.video_id)}" data-video-field="exercise_id">
                        <option value="squat"${v.exercise_id === "squat" ? " selected" : ""}>Squat</option>
                        <option value="glute_bridge"${v.exercise_id === "glute_bridge" ? " selected" : ""}>Glute Bridge</option>
                        <option value="bird_dog"${v.exercise_id === "bird_dog" ? " selected" : ""}>Bird-Dog</option>
                      </select>`
                    : escapeHtml(formatExercise(v.exercise_id || "squat"))}</td>
                  <td>${dotScore}</td>
                  <td>${editOn
                    ? `<select data-video-id="${escapeHtml(v.video_id)}" data-video-field="split">
                        <option value=""${!v.split ? " selected" : ""}>Unassigned</option>
                        <option value="train"${v.split === "train" ? " selected" : ""}>Train</option>
                        <option value="val"${v.split === "val" ? " selected" : ""}>Val</option>
                        <option value="test"${v.split === "test" ? " selected" : ""}>Test</option>
                      </select>`
                    : `<span class="badge ${splitBadge}">${escapeHtml(split.charAt(0).toUpperCase() + split.slice(1))}</span>`}</td>
                  <td class="tr-num">${repsN}</td>
                  <td><span class="badge neutral">${escapeHtml(v.licence || "None")}</span></td>
                  ${editOn ? `<td class="tr-row-actions"><button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-video" data-video-id="${escapeHtml(v.video_id)}">Delete</button></td>` : ""}
                </tr>`;
              }).join("")}
            </tbody>
          </table>`;

      renderIntoIfChanged(ledgerMount, lSig, `
        <div class="tr-ledger-toolbar">
          <div class="tr-ledger-title-group">
            <h2>Dataset Ledger</h2>
            <select class="tr-ledger-select" id="trDsExFilter" aria-label="Filter by exercise">
              <option value="all"${exFilter === "all" ? " selected" : ""}>All exercises</option>
              <option value="squat"${exFilter === "squat" ? " selected" : ""}>Squat</option>
              <option value="glute_bridge"${exFilter === "glute_bridge" ? " selected" : ""}>Glute Bridge</option>
              <option value="bird_dog"${exFilter === "bird_dog" ? " selected" : ""}>Bird-Dog</option>
            </select>
            <select class="tr-ledger-select" id="trDsSpFilter" aria-label="Filter by split">
              <option value="all"${spFilter === "all" ? " selected" : ""}>All splits</option>
              <option value="train"${spFilter === "train" ? " selected" : ""}>Train</option>
              <option value="val"${spFilter === "val" ? " selected" : ""}>Val</option>
              <option value="test"${spFilter === "test" ? " selected" : ""}>Test</option>
              <option value="unassigned"${spFilter === "unassigned" ? " selected" : ""}>Unassigned</option>
            </select>
          </div>
          <div class="inline-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-ds-edit" aria-pressed="${editOn}">${editOn ? "Done Editing" : "Edit"}</button>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-ds-panel" data-panel="prep">Configure Prep</button>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="run-smart-prep" ${videos.length ? "" : "disabled"}>Run Prep</button>
            <button type="button" class="btn btn-primary btn-sm" data-ws-action="toggle-ds-panel" data-panel="import">+ Add Videos</button>
          </div>
        </div>
        <div class="tr-ledger-frame">${tableHtml}</div>`);
    }

    // Bottom Next Action Bar
    const nextBar = $("trDatasetNextBar");
    if (nextBar) {
      const msg = videos.length === 0
        ? "Start by importing real exercise videos from at least 2 people."
        : withDots < videos.length
          ? `${videos.length - withDots} clip(s) still need body dots extracted.`
          : !computed.splitHealthy
            ? "Assign person-level Train / Val / Test splits next."
            : computed.cards.length === 0
              ? "Body dots and splits are ready — generate rep cards next."
              : computed.disputed > 0
                ? `Dataset checks pass. ${computed.disputed} disputed rep label(s) remain in Review.`
                : "Dataset checks pass. Continue to Review to score or verify reps.";
      const nSig = `${videos.length}|${withDots}|${computed.splitHealthy}|${computed.cards.length}|${computed.disputed}`;
      renderIntoIfChanged(nextBar, nSig, `
        <div class="tr-next-copy">
          <span class="status-dot ${computed.disputed > 0 ? "warn" : (computed.cards.length > 0 && computed.splitHealthy ? "ok" : "accent")}"></span>
          <span>${escapeHtml(msg)}</span>
        </div>
        <button type="button" class="btn btn-primary btn-sm" data-ws-action="goto-tr-tab" data-tr-tab-target="review">Go to Review${computed.disputed > 0 ? ` (${computed.disputed})` : ""} →</button>`);
    }
  }

  function renderTrainingReview(computed) {
    setText($("trReviewStatusText"), computed.totalLabels
      ? `${computed.readyLabels} of ${computed.totalLabels} reps ready for training${computed.disputed ? ` · ${computed.disputed} disputed need a human decision` : ""}.`
      : "AI reviewers score each rep against its exercise checklist while code checks measurements.");

    const actionsEl = $("trReviewActions");
    if (actionsEl) {
      const sig = `${computed.disputed}|${state.step6AutolabelOpen}|${state.trReviewHandoffOpen}|${state.step6ManualClipOpen}`;
      renderIntoIfChanged(actionsEl, sig, `
        ${computed.disputed > 0
          ? `<button type="button" class="btn btn-primary btn-sm" data-ws-action="review-disputed">Review Disputed (${computed.disputed})</button>`
          : `<button type="button" class="btn btn-primary btn-sm" data-ws-action="toggle-autolabel" aria-pressed="${state.step6AutolabelOpen}">${state.step6AutolabelOpen ? "Hide Auto-Label" : "Auto-Label Reps"}</button>`}
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-calibration">Calibration</button>
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-manual-labeler">Mark Clip</button>
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-review-handoff" aria-expanded="${state.trReviewHandoffOpen}">Ask AI Agent</button>`);
    }

    const handoffEl = $("trReviewHandoffMount");
    if (handoffEl) {
      handoffEl.classList.toggle("hidden", !state.trReviewHandoffOpen);
      if (state.trReviewHandoffOpen) {
        renderIntoIfChanged(handoffEl, "labels-handoff", `
          <div class="agent-handoff-head">
            <span class="agent-handoff-title">Copy this prompt to review reps with your MCP-connected AI agent</span>
            <div class="inline-actions">
              <button type="button" class="btn btn-primary btn-sm" data-ws-action="copy-label-prompt">Copy prompt</button>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-review-handoff">Close</button>
            </div>
          </div>
          <pre class="agent-handoff-prompt mono">${escapeHtml(STEP_WORKSPACE_META.labels.prompt)}</pre>`);
      }
    }

    renderStep6Extras();
    syncStep6ManualView();
    renderLabelBrowser();
  }

  function renderTrainingModels(computed) {
    const runs = computed.runs;
    const activeRun = runs.find((r) => r.run_id === state.activeRunId) || runs[0] || null;
    const lc = state.pipelineStatus?.label_counts || {};
    const canTrain = computed.withDots > 0 && Number(lc.accepted_train || 0) > 0 && Number(lc.accepted_test || 0) > 0;
    const info = state.bundleInfo;

    const bandEl = $("trModelsBundleBand");
    if (bandEl) {
      const bSig = `${state.bundleLoaded}|${activeRun?.run_id || ""}|${canTrain}|${state.bundleVerifyBusy}|${state.bundleLoadBusy}|${state.trModelsOptionsOpen}|${info?.bundle_version || ""}`;
      const titleText = state.bundleLoaded
        ? `${activeRun?.run_id ? `${activeRun.run_id} · ` : ""}Trained Model Bundle`
        : activeRun
          ? `${activeRun.run_id} · Ready to Load`
          : "No Trained Model Yet";
      const badgesHtml = state.bundleLoaded
        ? `<span class="badge ok">Loaded in Testing</span>${info?.bundle_version ? `<span class="badge neutral mono">v${escapeHtml(info.bundle_version)}</span>` : ""}`
        : activeRun
          ? `<span class="badge accent">Saved snapshot</span>`
          : `<span class="badge neutral">Angle Rules live in Testing</span>`;
      const metaHtml = state.bundleLoaded
        ? `<span>Skeleton: ${escapeHtml(info?.skeleton_id || "coco17")}</span><span>·</span><span>Pose model: ${escapeHtml(info?.pose_model_id || state.index?.active_pose_model_id || "—")}</span>`
        : canTrain
          ? `<span>Ready to train on ${Number(lc.accepted_train || 0)} train &amp; ${Number(lc.accepted_test || 0)} test accepted/gold labels</span>`
          : `<span>Training gate: needs dots + accepted/gold labels in both train (${Number(lc.accepted_train || 0)}) and test (${Number(lc.accepted_test || 0)})</span>`;

      renderIntoIfChanged(bandEl, bSig, `
        <div class="tr-bundle-left">
          <div class="tr-bundle-title-row">
            <span class="tr-bundle-title">${escapeHtml(titleText)}</span>
            ${badgesHtml}
          </div>
          <div class="tr-bundle-meta-row">${metaHtml}</div>
        </div>
        <div class="tr-bundle-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="verify-bundle" ${state.bundleVerifyBusy ? "disabled" : ""}>${state.bundleVerifyBusy ? "Verifying…" : "Verify Bundle"}</button>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-models-options" aria-expanded="${state.trModelsOptionsOpen}">Options ▾</button>
          <button type="button" class="btn ${state.bundleLoaded ? "btn-secondary" : "btn-primary"} btn-sm" data-ws-action="train-model" ${canTrain ? "" : "disabled"} title="${canTrain ? "Train and benchmark on locked person splits" : "Needs dots and accepted/gold labels in both train and test splits"}">${runs.length ? "Train New Run" : "Train &amp; Benchmark"}</button>
          ${state.bundleLoaded
            ? `<button type="button" class="btn btn-primary btn-sm" data-ws-action="open-testing">Test This Model →</button>`
            : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="load-bundle" ${state.bundleLoadBusy ? "disabled" : ""}>${state.bundleLoadBusy ? "Loading…" : "Load Bundle"}</button>`}
        </div>`);
    }

    const optsMount = $("trModelsOptionsMount");
    if (optsMount) {
      const oSig = `${state.trModelsOptionsOpen}|${state.bundleVerifyError || ""}|${Boolean(state.bundleVerifyResult)}`;
      if (!state.trModelsOptionsOpen && !state.bundleVerifyError && !state.bundleVerifyResult) {
        renderIntoIfChanged(optsMount, oSig, "");
      } else {
        const epochs = state.settings?.default_train_epochs ?? 12;
        renderIntoIfChanged(optsMount, oSig, `
          <div class="tr-drawer-panel">
            <div class="tr-drawer-panel-head">
              <h3>Training &amp; Bundle Options</h3>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-models-options">Close</button>
            </div>
            <div class="ws-form-grid">
              <form id="wsTrainOptionsForm" class="ws-col-6 inline-actions" style="flex-wrap:wrap;gap:10px">
                <label class="field-inline"><span>Epochs</span><input type="number" id="wsTrainEpochs" min="1" max="200" value="${epochs}" style="width:74px" /></label>
                <label class="ws-check-label"><input type="checkbox" id="wsTrainForcePromote" /> Force promote over champion</label>
              </form>
              <div class="ws-col-6 inline-actions" style="flex-wrap:wrap;gap:8px">
                <input type="text" id="wsBundleCustomDir" class="input-mono" placeholder="Custom bundle directory (optional)" style="flex:1;min-width:200px" />
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="verify-bundle">Verify Dir</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="load-bundle">Load Dir</button>
              </div>
            </div>
            <div id="wsBundleReportMount"></div>
          </div>`, () => renderBundleReportMount());
        renderBundleReportMount();
      }
    }

    // Model Benchmark Leaderboard
    const lbMount = $("trModelsLeaderboardMount");
    if (lbMount) {
      const rows = Array.isArray(state.benchmarkRows) ? state.benchmarkRows : [];
      const sorted = rows.slice().sort((a, b) => Number(b.combined_score || 0) - Number(a.combined_score || 0));
      const bestScore = sorted.length ? Math.max(...sorted.map((r) => Number(r.combined_score || 0))) : 0;
      const bestRep = sorted.length ? Math.max(...sorted.map((r) => Number(r.rep_f1 || 0))) : 0;
      const bestFault = sorted.length ? Math.max(...sorted.map((r) => Number(r.fault_f1 || 0))) : 0;
      const lbSig = `${sorted.length}|${sorted.map((r) => `${r.model}:${r.combined_score}:${r.rep_f1}:${r.fault_f1}`).join(",")}`;

      const bodyHtml = sorted.length === 0
        ? `<table class="tr-ledger-table">
            <thead><tr><th>Model</th><th>Type</th><th>Role</th><th>Status</th></tr></thead>
            <tbody>
              <tr><td><span class="tr-model-name">Rust Angle Rules</span></td><td class="mono">baseline_1</td><td>Simple rule threshold baseline</td><td><span class="badge neutral">Available in Testing</span></td></tr>
              <tr><td><span class="tr-model-name">Supervised TCN</span></td><td class="mono">baseline_2</td><td>Small supervised sequence model</td><td><span class="badge neutral">Not trained</span></td></tr>
              <tr><td><span class="tr-model-name">Skeleton JEPA (SIGReg)</span></td><td class="mono">candidate_3a</td><td>Self-supervised embedding model</td><td><span class="badge neutral">Not trained</span></td></tr>
              <tr><td><span class="tr-model-name">Skeleton MAE</span></td><td class="mono">candidate_3b</td><td>Masked autoencoder candidate</td><td><span class="badge neutral">Not trained</span></td></tr>
            </tbody>
          </table>`
        : `<table class="tr-ledger-table">
            <thead>
              <tr>
                <th>Rank</th>
                <th>Model</th>
                <th>Combined Score</th>
                <th style="text-align:right">Rep F1</th>
                <th style="text-align:right">Fault F1</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              ${sorted.map((r, i) => {
                const score = Number(r.combined_score || 0);
                const rep = Number(r.rep_f1 || 0);
                const fault = Number(r.fault_f1 || 0);
                const isChamp = i === 0 && score > 0;
                return `<tr class="${isChamp ? "is-champion" : ""}">
                  <td class="tr-idx-col">${isChamp ? `<span class="tr-rank-champ"><span class="status-dot ok"></span>01</span>` : String(i + 1).padStart(2, "0")}</td>
                  <td><div class="tr-clip-stack"><span class="tr-model-name">${escapeHtml(formatModelName(r.model))}</span><span class="tr-clip-meta">${escapeHtml(r.model)}</span></div></td>
                  <td><div class="tr-score-cell"><span class="tr-score-val${isChamp ? " is-best" : ""}">${score.toFixed(2)}</span><div class="tr-conf-track"><div class="tr-conf-fill${isChamp ? "" : (score < 0.75 ? " is-muted" : " is-warn")}" style="transform:scaleX(${Math.max(0, Math.min(1, score)).toFixed(3)})"></div></div></div></td>
                  <td class="tr-num${rep === bestRep && bestRep > 0 ? " is-best" : ""}">${rep.toFixed(2)}</td>
                  <td class="tr-num${fault === bestFault && bestFault > 0 ? " is-best" : ""}">${fault.toFixed(2)}</td>
                  <td><span class="badge ${isChamp ? "ok" : "neutral"}">${isChamp ? "Champion" : "Evaluated"}</span></td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>`;

      renderIntoIfChanged(lbMount, lbSig, `
        <div class="tr-ov-head">
          <h2>Model Benchmark Leaderboard</h2>
          <span class="tr-ov-meta">Locked person-level test split · All models evaluated on identical recordings</span>
        </div>
        <div class="tr-ledger-frame">${bodyHtml}</div>`);
    }

    // Run History
    const runsMount = $("trModelsRunsMount");
    if (runsMount) {
      const editOn = Boolean(state.trModelsEditMode);
      const rSig = `${editOn}|${state.activeRunId || ""}|${state.promotingRunId || ""}|${runs.map((r) => `${r.run_id}:${r.status}:${r.metrics?.combined_score || ""}`).join(",")}`;
      const bodyHtml = runs.length === 0
        ? `<div class="tr-ledger-empty"><strong>No saved training runs yet</strong><p>When you run Train &amp; Benchmark, each run saves an isolated snapshot folder here for safe champion/challenger promotion and rollback.</p></div>`
        : `<table class="tr-ledger-table">
            <thead>
              <tr>
                <th>Run</th>
                <th>Details</th>
                <th style="text-align:right">Score</th>
                <th>Status</th>
                <th style="text-align:right">Actions</th>
              </tr>
            </thead>
            <tbody>
              ${runs.map((r) => {
                const isActive = r.run_id === state.activeRunId;
                const score = r.metrics?.combined_score;
                return `<tr>
                  <td class="mono" style="font-weight:600">${escapeHtml(r.run_id)}</td>
                  <td class="mono" style="font-size:12px;color:var(--color-ink-secondary)">${escapeHtml(r.created_at ? String(r.created_at).slice(0, 16).replace("T", " ") : "—")}${r.git_commit ? ` · ${escapeHtml(r.git_commit)}` : ""}</td>
                  <td class="tr-num${isActive ? " is-best" : ""}">${score != null ? Number(score).toFixed(2) : "—"}</td>
                  <td><span class="badge ${isActive ? "ok" : "neutral"}">${isActive ? "Active Champion" : escapeHtml(r.status || "Archived")}</span></td>
                  <td class="tr-row-actions">
                    ${isActive ? `<span class="tr-ov-meta">In use</span>` : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(r.run_id)}" ${state.promotingRunId ? "disabled" : ""}>Promote</button>`}
                    ${!isActive && editOn ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-run" data-run-id="${escapeHtml(r.run_id)}">Delete</button>` : ""}
                  </td>
                </tr>`;
              }).join("")}
            </tbody>
          </table>`;

      renderIntoIfChanged(runsMount, rSig, `
        <div class="tr-ov-head">
          <h2>Run History</h2>
          <div class="inline-actions">
            <span class="tr-ov-meta">Folder-based snapshots for instant rollback</span>
            ${runs.length ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-models-edit" aria-pressed="${editOn}">${editOn ? "Done" : "Manage"}</button>` : ""}
          </div>
        </div>
        <div class="tr-ledger-frame">${bodyHtml}</div>`);
    }
  }

  function renderTrainingWorkspace() {
    if (!$("trainingTabBar")) return;
    const computed = computePipelineStages();
    renderTrainingTabs(computed);
    renderStepFeedbackBanner();
    syncStepJobStrip();
    if (state.trainingSubTab === "overview") renderTrainingOverview(computed);
    else if (state.trainingSubTab === "dataset") renderTrainingDataset(computed);
    else if (state.trainingSubTab === "review") renderTrainingReview(computed);
    else if (state.trainingSubTab === "models") renderTrainingModels(computed);
  }

  function getLatestJobForStep(stepId) {
    return Object.values(state.activeJobs)
      .filter((j) => j && j.step_id === stepId)
      .sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0))[0] || null;
  }

  function getStationMetric(stepId) {
    const idx = state.index;
    const videos = idx?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const cards = state.repCards || [];
    const lc = state.pipelineStatus?.label_counts || {};
    const sum = state.labelQueueSummary || {};
    switch (stepId) {
      case "seeing_model": {
        if (!idx?.active_pose_model_id) return "None yet";
        const m = (idx?.models || []).find((x) => x.model_id === idx.active_pose_model_id);
        if (m?.name) return m.name.replace(" SinglePose", "").replace(/\s*\(v\d+\)/, "");
        return idx.active_pose_model_id.replace("movenet_", "MoveNet ");
      }
      case "videos": {
        const people = new Set(videos.map((v) => v.person_id)).size;
        return videos.length
          ? `${videos.length} clip${videos.length === 1 ? "" : "s"} · ${people} ${people === 1 ? "person" : "people"}`
          : "No clips yet";
      }
      case "dots":
        return videos.length ? `${withDots}/${videos.length} extracted` : "Waiting for clips";
      case "splits": {
        const counts = state.pipelineStatus?.split_health?.summary?.recordings_per_split || {};
        const tr = Number(counts.train) || 0;
        const va = Number(counts.val) || 0;
        const te = Number(counts.test) || 0;
        return tr + va + te > 0 ? `${tr} / ${va} / ${te} (T/V/T)` : "Unassigned";
      }
      case "reps":
        if (cards.length) return `${cards.length} card${cards.length === 1 ? "" : "s"}`;
        return videos.some((v) => v.reps_proposed) ? "0 found · checked" : "Not run yet";
      case "labels": {
        const activeLeases = Object.keys(state.activeLeasesByRep).length;
        if (activeLeases > 0) return `${activeLeases} reviewing now`;
        const ready = Number(sum.accepted ?? lc.accepted ?? 0) + Number(sum.gold ?? lc.gold ?? 0);
        const total = Number(sum.total ?? lc.total ?? 0);
        return total > 0 ? `${ready}/${total} ready` : "Queue empty";
      }
      case "trained": {
        const job = getRunningJobForStep("trained");
        if (job) return `${Math.round((Number(job.progress) || 0) * 100)}% complete`;
        const rc = (state.trainingRuns || []).length;
        return rc > 0 ? `${rc} saved run${rc === 1 ? "" : "s"}` : "Not run yet";
      }
      case "bundle":
        return state.bundleLoaded ? "Live in Testing" : "Not loaded";
      default:
        return "";
    }
  }

  function computeStepStatus(stepId) {
    const stepObj = getStepsForRender().find((s) => s.id === stepId) || { id: stepId, done: false };
    const done = Boolean(stepObj.done);
    const idx = state.index;
    const videos = idx?.videos || [];
    const models = idx?.models || [];
    const activeModelId = idx?.active_pose_model_id || "";
    const activeModel = models.find((m) => m.model_id === activeModelId) || null;
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const cards = state.repCards || [];
    const runs = state.trainingRuns || [];
    const sh = state.pipelineStatus?.split_health || idx?.split_health || null;
    const locked = Boolean(state.pipelineStatus?.test_split_locked ?? idx?.test_split_locked);
    const lc = state.pipelineStatus?.label_counts || {};
    const lsum = state.labelQueueSummary || {};

    const runningJob = getRunningJobForStep(stepId);
    const leaseWorking = stepId === "labels" && Object.keys(state.activeLeasesByRep).length > 0;
    const recent = state.recentStepActivity[stepId] || null;
    const recentAgent = recent && recent.actor !== "ui" ? recent : null;
    const isWorking = Boolean(runningJob || leaseWorking || recentAgent);
    const latestJob = getLatestJobForStep(stepId);
    const splitLeak = stepId === "splits" && sh?.ok === false;
    const isError = !isWorking && (splitLeak || (!done && latestJob?.status === "failed"));

    const targetId = getPipelineTargetStepId();
    const isTarget = !done && !isWorking && targetId === stepId;

    let ready = true;
    let prereqStepId = null;
    let statusText = "";
    const licenceTagged = videos.filter((v) => Boolean(v.licence)).length;
    const uniquePeople = new Set(videos.map((v) => v.person_id)).size;
    const counts = sh?.summary?.recordings_per_split || {};
    const tr = Number(counts.train) || 0;
    const va = Number(counts.val) || 0;
    const te = Number(counts.test) || 0;
    const acceptedTrain = Number(lc.accepted_train || 0);
    const acceptedTest = Number(lc.accepted_test || 0);
    const disputedCount = Number(lsum.disputed ?? lc.disputed ?? 0);
    const labelTotal = Number(lsum.total ?? lc.total ?? 0);
    const readyLabels = Number(lsum.accepted ?? lc.accepted ?? 0) + Number(lsum.gold ?? lc.gold ?? 0);

    switch (stepId) {
      case "seeing_model":
        statusText = activeModel
          ? `Active: ${activeModel.name} · skeleton ${activeModel.skeleton_id || "coco17"} · licence ${activeModel.licence || "unlisted"}.`
          : "No seeing model is active yet. Download an Apache-2.0 MoveNet model below or register a local ONNX file.";
        break;
      case "videos":
        statusText = videos.length
          ? `${videos.length} clip${videos.length === 1 ? "" : "s"} from ${uniquePeople} person${uniquePeople === 1 ? "" : "s"} in the training dataset. ${licenceTagged}/${videos.length} have licence tags.`
          : "No training clips imported yet. Add a video below or hand this step to your AI agent.";
        break;
      case "dots":
        prereqStepId = videos.length === 0 ? "videos" : (!activeModelId ? "seeing_model" : null);
        ready = !prereqStepId;
        statusText = videos.length
          ? `${withDots} of ${videos.length} clips have dot tables${withDots < videos.length ? ` — ${videos.length - withDots} remaining` : " — all clips extracted"}. Pose model: ${activeModelId || "none"}.`
          : "Import clips in Step 2 first — body dots come from real videos.";
        break;
      case "splits":
        prereqStepId = videos.length === 0 ? "videos" : null;
        ready = videos.length > 0;
        statusText = splitLeak
          ? `Split leakage detected: ${sh?.error || "a person appears in more than one split."}`
          : !videos.length
            ? "Import clips in Step 2 before assigning person-level splits."
            : te === 0
              ? `${tr} train · ${va} val · ${te} test clips across ${uniquePeople} people. Test group needs at least one person before training.`
              : tr === 0
                ? `${tr} train · ${va} val · ${te} test clips across ${uniquePeople} people. Train group needs at least one person.`
                : `${tr} train · ${va} val · ${te} test clips across ${uniquePeople} people. Test split is ${locked ? "locked" : "unlocked"}.`;
        break;
      case "reps": {
        prereqStepId = withDots === 0 ? "dots" : null;
        ready = withDots > 0;
        const processedN = videos.filter((v) => v.reps_proposed).length;
        statusText = cards.length
          ? `${cards.length} rep card${cards.length === 1 ? "" : "s"} built from ${new Set(cards.map((c) => c.video_id)).size} clip(s) · ${processedN} dot-ready clips processed.`
          : !ready
            ? "Extract body dots in Step 3 before proposing rep cards."
            : processedN > 0
              ? `Rep detection ran on ${processedN} clip(s) but found 0 complete repetitions. Check camera view, dot quality, or exercise labels — or mark reps manually.`
              : "Body dots are ready — generate rep cards to create review evidence for Step 6.";
        break;
      }
      case "labels": {
        prereqStepId = withDots === 0 ? "dots" : null;
        ready = withDots > 0;
        const proposed = Number(lsum.proposed ?? lc.proposed ?? 0);
        statusText = labelTotal
          ? `${readyLabels} of ${labelTotal} reps ready for training · ${proposed} proposed${disputedCount ? ` · ${disputedCount} disputed need a decision` : ""}.`
          : (withDots
            ? "Dot tables are ready. Build rep cards in Step 5 for vision review, or mark clips manually."
            : "Labeling starts after body dots and rep cards exist (Steps 3–5).");
        break;
      }
      case "trained": {
        ready = withDots > 0 && acceptedTrain > 0 && acceptedTest > 0;
        if (!ready) {
          if (withDots === 0) prereqStepId = "dots";
          else if (tr === 0 || te === 0) prereqStepId = "splits";
          else prereqStepId = "labels";
        }
        statusText = ready
          ? `Ready to train on ${acceptedTrain} train and ${acceptedTest} test accepted/gold labels. Test split locks automatically when training starts.`
          : runs.length
            ? `${runs.length} saved run${runs.length === 1 ? "" : "s"} so far. New runs need accepted/gold labels in both train (${acceptedTrain}) and test (${acceptedTest}).`
            : `Training gate: at least 1 accepted/gold label in train (have ${acceptedTrain}) and 1 in test (have ${acceptedTest}).`;
        break;
      }
      case "bundle": {
        prereqStepId = null;
        ready = Boolean(state.bundleLoaded || runs.length > 0);
        const info = state.bundleInfo;
        statusText = state.bundleLoaded
          ? `Trained ONNX bundle ${info?.bundle_version ? `v${info.bundle_version}` : ""} is loaded and active for Testing.`
          : runs.length
            ? `${runs.length} saved run snapshot${runs.length === 1 ? "" : "s"} on disk — load or verify the exported bundle.`
            : "No trained bundle is loaded yet. Train a model in Step 7 or verify an existing bundle folder.";
        break;
      }
      default:
        break;
    }

    let badgeText = "Not started";
    let badgeCls = "badge neutral";
    if (isWorking) {
      badgeText = runningJob?.status === "queued" ? "Queued" : (leaseWorking && !runningJob ? "Reviewing" : "Working");
      badgeCls = "badge working";
    } else if (splitLeak) {
      badgeText = "Leakage";
      badgeCls = "badge error";
    } else if (isError) {
      badgeText = "Run failed";
      badgeCls = "badge error";
    } else if (done) {
      badgeText = stepId === "bundle" ? "Loaded" : "Done";
      badgeCls = "badge ok";
    } else if (stepId === "labels" && disputedCount > 0) {
      badgeText = "Needs review";
      badgeCls = "badge warn";
    } else if (stepId === "reps" && cards.length === 0 && withDots > 0 && videos.some((v) => v.reps_proposed)) {
      badgeText = "No reps found";
      badgeCls = "badge warn";
    } else if (isTarget) {
      badgeText = "Up next";
      badgeCls = "badge accent";
    } else if (ready) {
      badgeText = "Ready";
      badgeCls = "badge neutral";
    }

    return {
      stepObj,
      done,
      isWorking,
      isError,
      isTarget,
      ready,
      prereqStepId,
      statusText,
      badgeText,
      badgeCls,
      runningJob,
      latestJob,
      disputedCount,
    };
  }

  // ---------- Spine & toolbar (signature-preserving updates) ----------
  function getActiveStepWorking() {
    const running = getRunningJobs().sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0));
    if (running[0]?.step_id) {
      return { stepId: running[0].step_id, actor: running[0].startedByUi ? "ui" : "agent:job", failed: false };
    }
    const leases = Object.values(state.activeLeasesByRep);
    if (leases[0]) {
      return { stepId: "labels", actor: leases[0].actor || "agent", failed: false };
    }
    return null;
  }

  function ensureSpineDom(spine) {
    if (!spine || spine.dataset.built === "1") return;
    spine.innerHTML = "";
    for (const group of STEP_GROUPS) {
      const groupLi = document.createElement("li");
      groupLi.className = "spine-group";
      const label = document.createElement("div");
      label.className = "spine-group-label";
      label.textContent = group.label;
      const subList = document.createElement("ol");
      subList.className = "spine-group-items";
      for (const stepId of group.ids) {
        const idx = STEP_ORDER.indexOf(stepId);
        const li = document.createElement("li");
        li.className = "spine-item";
        li.dataset.stepId = stepId;
        li.innerHTML = `
          <button type="button" class="spine-btn" aria-current="false">
            <span class="spine-node"></span>
            <span class="spine-copy">
              <span class="spine-top-row">
                <span class="spine-title">${escapeHtml(SPINE_SHORT_TITLES[stepId])}</span>
                <span class="spine-tag-mount"></span>
              </span>
              <span class="spine-metric"></span>
              <span class="spine-progress-mount hidden"><span class="spine-progress" style="display:block"><span class="spine-progress-fill" style="display:block"></span></span></span>
            </span>
          </button>
        `;
        li.querySelector(".spine-btn").addEventListener("click", () => {
          selectPipelineStep(stepId, { followLive: false });
        });
        subList.appendChild(li);
      }
      groupLi.appendChild(label);
      groupLi.appendChild(subList);
      spine.appendChild(groupLi);
    }
    spine.dataset.built = "1";
  }

  function renderFlowBoard() {
    renderTrainingWorkspace();
    const followBtn = $("btnFollowLive");
    if (followBtn) {
      followBtn.setAttribute("aria-pressed", String(state.followLiveStage));
      followBtn.classList.toggle("is-following", state.followLiveStage);
      followBtn.title = state.followLiveStage
        ? "Auto-follow is on: the view switches to whichever step the AI agent is working on. Click to pin the current step."
        : "Auto-follow is off: you are viewing a pinned step. Click to follow the AI agent live again.";
    }
    const followTxt = $("followLiveText");
    if (followTxt) setText(followTxt, state.followLiveStage ? "Auto-follow on" : "Auto-follow off");
    const followDot = $("followLiveDot");
    if (followDot) followDot.className = `status-dot ${state.followLiveStage ? "ok" : "off"}`;

    const spine = $("pipelineSpine");
    const steps = getStepsForRender();
    const selectedStepId = getTheaterStationId();
    const targetStepId = getPipelineTargetStepId();

    if (spine) {
      ensureSpineDom(spine);
      for (const step of steps) {
        const li = spine.querySelector(`.spine-item[data-step-id="${step.id}"]`);
        if (!li) continue;
        const info = computeStepStatus(step.id);
        const isSelected = step.id === selectedStepId;
        const blockedCls = !info.done && !info.isWorking && !info.isError && !info.ready;
        const cls = [
          "spine-item",
          info.isError ? "is-error" : info.isWorking ? "is-working" : info.done ? "is-done" : blockedCls ? "is-blocked" : "",
          info.isTarget ? "is-target" : "",
          isSelected ? "is-selected" : "",
        ].filter(Boolean).join(" ");
        if (li.className !== cls) li.className = cls;

        const btn = li.querySelector(".spine-btn");
        if (btn) {
          btn.setAttribute("aria-current", isSelected ? "step" : "false");
          btn.title = `${SPINE_SHORT_TITLES[step.id]} — ${info.badgeText}${info.prereqStepId ? ` (needs ${SPINE_SHORT_TITLES[info.prereqStepId]})` : ""}`;
        }

        const node = li.querySelector(".spine-node");
        const nodeKey = info.isWorking ? "spin" : info.isError ? "err" : info.done ? "check" : String(STEP_ORDER.indexOf(step.id) + 1);
        if (node && li.dataset.nodeKey !== nodeKey) {
          li.dataset.nodeKey = nodeKey;
          if (nodeKey === "spin") node.innerHTML = `<span class="mini-spinner" aria-hidden="true"></span>`;
          else if (nodeKey === "check") node.innerHTML = checkSvg();
          else if (nodeKey === "err") node.innerHTML = `<svg viewBox="0 0 16 16" width="12" height="12" fill="none" aria-hidden="true"><path d="M8 3.2v5.2M8 11.6v.3" stroke="currentColor" stroke-width="1.8" stroke-linecap="round"/></svg>`;
          else node.textContent = nodeKey;
        }

        const metric = getStationMetric(step.id);
        let liveMetric = metric;
        if (info.runningJob) {
          const pct = Math.round(Math.max(0, Math.min(1, Number(info.runningJob.progress) || 0)) * 100);
          liveMetric = `${pct}% · ${info.runningJob.startedByUi ? "running here" : "agent job"}`;
        } else if (info.isWorking && step.id === "labels" && Object.keys(state.activeLeasesByRep).length > 0) {
          liveMetric = `${Object.keys(state.activeLeasesByRep).length} reviewing now`;
        }
        const metricEl = li.querySelector(".spine-metric");
        if (metricEl) {
          setText(metricEl, liveMetric);
          metricEl.title = step.id === "splits" ? "Train / Val / Test clip counts" : liveMetric;
        }

        const tagMount = li.querySelector(".spine-tag-mount");
        let tagHtml = "";
        if (isStepTakenOver(step.id)) tagHtml = `<span class="spine-tag takeover">Manual</span>`;
        else if (info.isError) tagHtml = `<span class="spine-tag error">${step.id === "splits" && state.pipelineStatus?.split_health?.ok === false ? "Leak" : "Failed"}</span>`;
        else if (info.isTarget && !info.isWorking) tagHtml = `<span class="spine-tag">Next</span>`;
        if (tagMount && tagMount.dataset.html !== tagHtml) {
          tagMount.dataset.html = tagHtml;
          tagMount.innerHTML = tagHtml;
        }

        const progMount = li.querySelector(".spine-progress-mount");
        if (progMount) {
          progMount.classList.toggle("hidden", !info.runningJob);
          const fill = progMount.querySelector(".spine-progress-fill");
          if (fill && info.runningJob) {
            const p = Math.max(0.02, Math.min(1, Number(info.runningJob.progress) || 0));
            fill.style.transform = `scaleX(${p})`;
          }
        }
      }
    }

    const doneCount = steps.filter((s) => s.done).length;
    const total = steps.length || 8;
    setText($("trainingProgressText"), `${doneCount} / ${total}`);
    const segWrap = $("trainingProgressSegments");
    if (segWrap) {
      if (segWrap.children.length !== total) {
        segWrap.innerHTML = steps.map(() => `<span class="tp-seg"></span>`).join("");
      }
      steps.forEach((s, i) => {
        const el = segWrap.children[i];
        if (!el) return;
        const info = computeStepStatus(s.id);
        el.className = `tp-seg${s.done ? " is-done" : info.isWorking ? " is-working" : s.id === targetStepId ? " is-target" : ""}`;
      });
    }
    setText($("spineOverviewCount"), `${doneCount} / ${total}`);
    const workingNow = getActiveStepWorking();
    setText(
      $("spineOverviewSub"),
      workingNow
        ? `Active: ${SPINE_SHORT_TITLES[workingNow.stepId] || workingNow.stepId}`
        : state.bundleLoaded
          ? "Bundle ready for Testing"
          : state.followLiveStage
            ? "Following AI agent live"
            : `Pinned to ${SPINE_SHORT_TITLES[selectedStepId] || "step"}`
    );

    const spineDot = $("spineAgentDot");
    const spineStatus = $("spineAgentStatusText");
    if (spineDot) {
      const hasAgentWork = workingNow && workingNow.actor !== "ui";
      spineDot.className = `status-dot ${hasAgentWork ? "warn" : state.activityConnected ? "ok" : "connecting"}`;
    }
    if (spineStatus) {
      const hasAgentWork = workingNow && workingNow.actor !== "ui";
      setText(
        spineStatus,
        hasAgentWork
          ? "AI agent is working now"
          : state.activityConnected
            ? "Live agent stream connected"
            : "Polling workbench status"
      );
    }

    // Activity pill
    const actBtn = $("activityPillBtn");
    const actDot = $("activityPillDot");
    const actTxt = $("activityPillText");
    const actCnt = $("activityPillCount");
    const latestEntry = state.agentLogEntries[state.agentLogEntries.length - 1];
    const watchedJob = state.watchedJobId ? state.activeJobs[state.watchedJobId] : null;
    const hasErr = Boolean(
      (watchedJob && watchedJob.status === "failed") ||
      state.agentLogEntries.some((e) => Number(e?.status) >= 400)
    );
    if (actCnt) setText(actCnt, String(state.agentLogEntries.length));
    if (actTxt) setText(actTxt, workingNow && !workingNow.failed ? "Working" : "Activity");
    if (actBtn) {
      actBtn.classList.toggle("has-error", hasErr);
      actBtn.title = latestEntry
        ? (latestEntry.summary || `${latestEntry.actor} · ${latestEntry.path}`)
        : state.activityConnected ? "Live · waiting for agent activity" : "Connecting to live stream...";
    }
    if (actDot) {
      const dotCls = hasErr && !workingNow
        ? "error"
        : state.activityConnected
          ? (workingNow ? "live-pulse warn" : "ok")
          : "connecting";
      actDot.className = `status-dot ${dotCls}`;
    }
  }

  function renderHeroStatus() {
    // Pipeline summary is rendered in the toolbar progress chip and grouped spine.
  }

  function findRepCard(repId) {
    if (!repId) return null;
    return (state.repCards || []).find((c) => c && c.rep_id === repId) || null;
  }

  function findLabelForRep(repId) {
    if (!repId) return null;
    return (state.labelMonitorLabels || []).find((l) => l && l.rep_id === repId) || null;
  }

  // ---------- Shared HTML helpers ----------
  function setText(el, value) {
    if (el && el.textContent !== String(value)) el.textContent = String(value);
  }

  function exerciseOptionsHtml(selected) {
    const opts = [["squat", "Squat"], ["glute_bridge", "Glute Bridge"], ["bird_dog", "Bird-Dog"]];
    return opts.map(([v, label]) => `<option value="${v}"${selected === v ? " selected" : ""}>${label}</option>`).join("");
  }

  function splitOptionsHtml(selected) {
    const opts = [["train", "Train"], ["val", "Validation"], ["test", "Test"]];
    return opts.map(([v, label]) => `<option value="${v}"${selected === v ? " selected" : ""}>${label}</option>`).join("");
  }

  function splitBadgeHtml(split) {
    if (split === "test") return `<span class="badge ok">Test</span>`;
    if (split === "val") return `<span class="badge neutral">Val</span>`;
    if (split === "train") return `<span class="badge accent">Train</span>`;
    return `<span class="badge neutral">Unassigned</span>`;
  }

  function formatSplitName(split) {
    return { train: "Train", val: "Validation", test: "Test" }[split] || "Unassigned";
  }

  function formatDurationSec(ms) {
    const n = Number(ms);
    return Number.isFinite(n) && n > 0 ? `${(n / 1000).toFixed(1)}s` : "--";
  }

  function modelInputLabel(inputSize) {
    if (!Array.isArray(inputSize) || inputSize.length !== 4) return "--";
    // NHWC [1,H,W,3] or NCHW [1,3,H,W]
    if (inputSize[3] === 3 || inputSize[3] === 1) return `${inputSize[1]}×${inputSize[2]}`;
    if (inputSize[1] === 3 || inputSize[1] === 1) return `${inputSize[2]}×${inputSize[3]}`;
    return "--";
  }

  function step2ImportIsOpen(videos) {
    return state.step2ImportOpen !== null ? Boolean(state.step2ImportOpen) : videos.length === 0;
  }

  function footerNavHtml(stationId, info) {
    const idx = STEP_ORDER.indexOf(stationId);
    const prevId = idx > 0 ? STEP_ORDER[idx - 1] : null;
    const nextId = idx >= 0 && idx < STEP_ORDER.length - 1 ? STEP_ORDER[idx + 1] : null;
    let left = `<span></span>`;
    if (prevId) {
      left = `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="${prevId}">← Previous: ${escapeHtml(SPINE_SHORT_TITLES[prevId])}</button>`;
    }
    let right = "";
    if (nextId) {
      const nextDoneHighlight = info.done ? "btn-primary" : "btn-secondary";
      right = `<button type="button" class="btn ${nextDoneHighlight} btn-sm" data-ws-action="goto-step" data-step="${nextId}">Next: ${escapeHtml(SPINE_SHORT_TITLES[nextId])} →</button>`;
    } else {
      right = `<button type="button" class="btn ${state.bundleLoaded ? "btn-primary" : "btn-secondary"} btn-sm" data-ws-action="open-testing" ${state.bundleLoaded ? "" : "disabled title=\"Load or train a bundle before evaluating in Testing\""}>Open Testing</button>`;
    }
    return `<div class="ws-footer-nav"><div>${left}</div><div>${right}</div></div>`;
  }

  // ---------- Agent handoff & feedback & job strip ----------
  function renderHandoffPanel(stationId) {
    const panel = $("agentHandoffPanel");
    if (!panel) return;
    if (!state.agentHandoffOpen) {
      panel.classList.add("hidden");
      panel.innerHTML = "";
      panel.dataset.sig = "";
      return;
    }
    const meta = getStepMeta(stationId);
    const idx = STEP_ORDER.indexOf(stationId);
    const cliCmd = state.pipelineStatus?.next_action?.step_id === stationId && state.pipelineStatus?.next_action?.command
      ? state.pipelineStatus.next_action.command
      : meta.cli;
    const sig = `${stationId}|${cliCmd}`;
    panel.classList.remove("hidden");
    if (panel.dataset.sig !== sig) {
      panel.dataset.sig = sig;
      panel.innerHTML = `
        <div class="agent-handoff-head">
          <span class="agent-handoff-title">Hand Step ${idx + 1} (${escapeHtml(SPINE_SHORT_TITLES[stationId])}) to your AI agent</span>
          <button type="button" class="icon-btn" data-ws-action="toggle-handoff" aria-label="Close agent handoff panel" title="Close">
            <svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true"><path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
          </button>
        </div>
        <p class="agent-handoff-copy">Paste this into any AI chat connected to the <strong>motions</strong> MCP server (Antigravity, Claude, Cursor, OpenCode, etc.). It uses the exact MCP tools for this step and asks before irreversible actions.</p>
        <pre class="agent-handoff-prompt" id="wsHandoffPromptText">${escapeHtml(meta.prompt)}</pre>
        <div class="agent-handoff-actions">
          <button type="button" class="btn btn-primary btn-sm" data-ws-action="copy-handoff-prompt">Copy prompt</button>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="copy-handoff-cli">Copy CLI command</button>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-agent-tools">Open Agent Tools</button>
          <span class="agent-handoff-meta">MCP prompt name: ${stationId === "labels" ? "motions_label_reps" : "motions_run_training_pipeline"}</span>
        </div>
        <span class="agent-handoff-meta">CLI preview: ${escapeHtml(cliCmd)}</span>
      `;
    }
  }

  function renderStepFeedbackBanner() {
    const row = $("wsFeedbackRow");
    if (!row) return;
    const stationId = getTheaterStationId();
    const fb = state.stepFeedback[stationId];
    if (!fb || !fb.message) {
      row.classList.add("hidden");
      row.innerHTML = "";
      row.dataset.sig = "";
      return;
    }
    row.classList.remove("hidden");
    if (row.dataset.sig !== String(fb.ts)) {
      row.dataset.sig = String(fb.ts);
      row.className = `ws-feedback-row ${fb.tone || "info"}`;
      row.innerHTML = `
        <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:10px">
          <span>${escapeHtml(fb.message)}</span>
          <button type="button" class="icon-btn" data-ws-action="dismiss-feedback" aria-label="Dismiss message" title="Dismiss" style="margin:-4px -4px 0 0">
            <svg viewBox="0 0 16 16" width="12" height="12" fill="none" aria-hidden="true"><path d="m4 4 8 8M12 4l-8 8" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
          </button>
        </div>
      `;
    }
  }

  function syncStepJobStrip() {
    const strip = $("stepJobStrip");
    if (!strip) return;
    const stationId = getTheaterStationId();
    const runningJob = getRunningJobForStep(stationId);
    const latestJob = runningJob || getLatestJobForStep(stationId);
    const showFailed = !runningJob && latestJob && latestJob.status === "failed";

    if (!runningJob && !showFailed) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      strip.dataset.jobId = "";
      return;
    }

    const job = runningJob || latestJob;
    strip.classList.remove("hidden");
    const isFailed = job.status === "failed";
    const isCancelled = job.status === "cancelled";
    const pct = isFailed || isCancelled ? Math.round((Number(job.progress) || 0) * 100) : Math.round(Math.max(0, Math.min(1, Number(job.progress) || 0)) * 100);
    const label = String(job.kind || "job").replaceAll("_", " ");
    const lastLog = Array.isArray(job.logs) && job.logs.length > 0
      ? job.logs[job.logs.length - 1]
      : (job.error || (isFailed ? "Job failed — open Activity for full logs." : "Running…"));

    if (strip.dataset.jobId !== job.job_id) {
      strip.dataset.jobId = job.job_id;
      strip.innerHTML = `
        <div class="step-job-strip-top">
          <span class="step-job-strip-title">
            <span id="wsJobStripSpinner" class="mini-spinner" aria-hidden="true"></span>
            <span id="wsJobStripTitleText"></span>
            <span class="badge neutral" id="wsJobStripPct"></span>
          </span>
          <span class="step-job-strip-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-activity" data-logs="1">Logs &amp; Activity</button>
            <button type="button" class="btn btn-secondary btn-sm hidden" id="wsJobStripCancelBtn" data-ws-action="cancel-job">Cancel</button>
          </span>
        </div>
        <div class="progress-track" aria-hidden="true"><div class="progress-fill" id="wsJobStripFill"></div></div>
        <div class="step-job-strip-log" id="wsJobStripLog"></div>
      `;
    }

    const spinner = $("wsJobStripSpinner");
    if (spinner) spinner.style.display = runningJob ? "" : "none";
    setText($("wsJobStripTitleText"), runningJob ? `Running: ${label}${job.startedByUi ? " (started here)" : " (started via agent/API)"}` : `Last job failed: ${label}`);
    setText($("wsJobStripPct"), isFailed ? "Failed" : `${pct}%`);
    const fill = $("wsJobStripFill");
    if (fill) {
      fill.style.transform = `scaleX(${isFailed ? 1 : Math.max(0.02, Math.min(1, Number(job.progress) || 0))})`;
      fill.style.background = isFailed ? "var(--color-alert-border)" : "";
    }
    const logEl = $("wsJobStripLog");
    if (logEl) {
      setText(logEl, String(lastLog || ""));
      logEl.title = String(lastLog || "");
    }
    const cancelBtn = $("wsJobStripCancelBtn");
    if (cancelBtn) {
      const canCancel = Boolean(runningJob && (runningJob.startedByUi || isStepTakenOver(stationId)));
      cancelBtn.classList.toggle("hidden", !canCancel);
      cancelBtn.dataset.jobId = job.job_id;
    }
  }

  // ---------- Header actions ----------
  function trClipsReady(st) {
    return Number(st.pipelineStatus?.split_health?.summary?.recordings_per_split?.train || 0) > 0;
  }
  function teClipsReady(st) {
    return Number(st.pipelineStatus?.split_health?.summary?.recordings_per_split?.test || 0) > 0;
  }

  function getStepHeaderButtons(stationId, info) {
    const videos = state.index?.videos || [];
    const models = state.index?.models || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const remaining = Math.max(0, videos.length - withDots);
    const locked = Boolean(state.pipelineStatus?.test_split_locked);
    const lc = state.pipelineStatus?.label_counts || {};
    const canTrain = withDots > 0 && Number(lc.accepted_train || 0) > 0 && Number(lc.accepted_test || 0) > 0;
    const runs = state.trainingRuns || [];

    switch (stationId) {
      case "seeing_model":
        if (models.length === 0) {
          const dl = state.downloadingModelId;
          return [
            { action: "download-model", modelId: "movenet_thunder", label: dl ? "Downloading model…" : "Download MoveNet Thunder", primary: true, noJob: true, extraDisabled: Boolean(dl) },
            { action: "open-settings", pref: "pref-models", label: "Register Custom ONNX" },
          ];
        }
        return [
          info.done
            ? { action: "goto-step", step: "videos", label: "Next: Import Videos", primary: true }
            : { action: "download-model", modelId: "movenet_lightning", label: state.downloadingModelId ? "Downloading…" : "Get Faster Model (Lightning)", primary: false, noJob: true, extraDisabled: Boolean(state.downloadingModelId) },
          { action: "open-settings", pref: "pref-models", label: "Model Settings" },
        ];
      case "videos":
        return [{ action: "focus-import", label: videos.length ? "Add Another Video" : "Import Video", primary: true }];
      case "dots":
        return [{
          action: "extract-all",
          label: (videos.length === 0 || remaining > 0) ? (videos.length && remaining > 0 ? `Extract Body Dots (${remaining})` : "Extract Body Dots") : "Re-extract All Dots",
          primary: true,
          noJob: true,
          disableIf: videos.length === 0 ? "no-videos" : "",
          disableTip: videos.length === 0 ? "Import videos in Step 2 first" : "Run the active seeing model on imported clips",
        }];
      case "splits":
        return [
          { action: "auto-split", label: "Auto-Assign Splits", primary: true, disableIf: videos.length ? "" : "no-videos", disableTip: "Import videos in Step 2 first" },
          ...(!locked ? [{ action: "lock-splits", label: "Lock Test Split", disableIf: "lock-not-ready", lockReady: trClipsReady(state) && teClipsReady(state), disableTip: "Both Train and Test need at least one clip before locking Test — adjust shares and Auto-Assign first" }] : []),
        ];
      case "reps":
        return [
          { action: "generate-reps", label: "Generate Rep Cards", primary: true, noJob: true, disableIf: withDots ? "" : "no-dots", disableTip: "Extract body dots in Step 3 first" },
          ...((state.repCards || []).length > 0 ? [{ action: "goto-step", step: "labels", label: "Review in Labels" }] : []),
        ];
      case "labels":
        return [
          info.disputedCount > 0
            ? { action: "review-disputed", label: `Review Disputed (${info.disputedCount})`, primary: true }
            : { action: "toggle-autolabel", label: state.step6AutolabelOpen ? "Hide Batch Setup" : "Auto-Label Reps", primary: true, noJob: true },
          { action: "open-calibration", label: "Calibration" },
          ...(!state.step6ManualClipOpen || !isStepTakenOver("labels") ? [{ action: "open-manual-labeler", label: "Mark Clip" }] : []),
        ];
      case "trained":
        return [{
          action: "train-model",
          label: runs.length ? "Train New Run" : "Train & Benchmark",
          primary: true,
          noJob: true,
          disableIf: canTrain ? "" : "cannot-train",
          disableTip: canTrain ? "Train and compare models on locked person splits" : "Needs extracted body dots plus at least 1 accepted/gold label in both train and test splits",
        }];
      case "bundle":
        return state.bundleLoaded
          ? [
              { action: "open-testing", label: "Test This Model Now", primary: true },
              { action: "verify-bundle", label: "Verify Files" },
            ]
          : [
              { action: "load-bundle", label: state.bundleLoadBusy ? "Loading…" : "Load Bundle", primary: true, noJob: true, extraDisabled: state.bundleLoadBusy },
              { action: "verify-bundle", label: state.bundleVerifyBusy ? "Verifying…" : "Verify Files", noJob: true, extraDisabled: state.bundleVerifyBusy },
            ];
      default:
        return [];
    }
  }

  function renderTheaterActions(stationId, info, actionsEl) {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const remaining = Math.max(0, videos.length - withDots);
    const takeover = isStepTakenOver(stationId);
    const lc = state.pipelineStatus?.label_counts || {};
    const canTrain = withDots > 0 && Number(lc.accepted_train || 0) > 0 && Number(lc.accepted_test || 0) > 0;
    const sig = [
      stationId, info.done, info.badgeText, takeover, state.agentHandoffOpen,
      videos.length > 0, remaining > 0, canTrain, state.bundleLoaded, state.step6AutolabelOpen,
      info.disputedCount, Boolean(state.pipelineStatus?.test_split_locked),
      Boolean(state.downloadingModelId), state.bundleLoadBusy, state.bundleVerifyBusy,
      state.step6ManualClipOpen, trClipsReady(state), teClipsReady(state),
    ].join("|");

    if (actionsEl.dataset.sig !== sig) {
      actionsEl.dataset.sig = sig;
      actionsEl.innerHTML = "";
      const btns = getStepHeaderButtons(stationId, info);
      for (const b of btns) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = `btn ${b.primary ? "btn-primary" : "btn-secondary"}`;
        btn.dataset.wsAction = b.action;
        btn.dataset.baseLabel = b.label;
        if (b.step) btn.dataset.step = b.step;
        if (b.pref) btn.dataset.pref = b.pref;
        if (b.modelId) btn.dataset.modelId = b.modelId;
        if (b.noJob) btn.dataset.noJob = "1";
        if (b.disableIf) btn.dataset.disableIf = b.disableIf;
        if (b.extraDisabled) btn.dataset.extraDisabled = "1";
        if (b.disableTip) btn.title = b.disableTip;
        if (b.action === "toggle-autolabel") btn.setAttribute("aria-pressed", String(state.step6AutolabelOpen));
        btn.textContent = b.label;
        actionsEl.appendChild(btn);
      }

      const handoffBtn = document.createElement("button");
      handoffBtn.type = "button";
      handoffBtn.className = "btn btn-secondary";
      handoffBtn.dataset.wsAction = "toggle-handoff";
      handoffBtn.setAttribute("aria-expanded", String(state.agentHandoffOpen));
      handoffBtn.title = "Copy a ready-made prompt to run this step with your MCP-connected AI agent";
      handoffBtn.textContent = "Ask AI agent";
      actionsEl.appendChild(handoffBtn);

      const takeoverBtn = document.createElement("button");
      takeoverBtn.type = "button";
      takeoverBtn.className = "btn btn-secondary takeover-btn";
      takeoverBtn.dataset.wsAction = "toggle-takeover";
      takeoverBtn.setAttribute("aria-pressed", String(takeover));
      takeoverBtn.title = takeover
        ? "Finish editing and lock direct record controls on this step"
        : `Unlock direct record editing on Step ${STEP_ORDER.indexOf(stationId) + 1} only (other steps stay agent-led)`;
      takeoverBtn.textContent = takeover ? "Done editing" : "Do this step myself";
      actionsEl.appendChild(takeoverBtn);
    }

    // Keep running/job-dependent disabled states & progress labels fresh without rebuilding DOM.
    const stepJob = getRunningJobForStep(stationId);
    actionsEl.querySelectorAll("button").forEach((btn) => {
      if (btn.dataset.noJob === "1") {
        const jobBlock = btn.dataset.wsAction !== "load-bundle" && btn.dataset.wsAction !== "verify-bundle";
        const disabled = Boolean(btn.dataset.extraDisabled === "1" || (jobBlock && stepJob));
        btn.disabled = disabled;
        if (jobBlock && stepJob) {
          const pct = Math.round(Math.max(0, Math.min(1, Number(stepJob.progress) || 0)) * 100);
          btn.textContent = `Working… ${pct}%`;
        } else if (btn.textContent.startsWith("Working…") && btn.dataset.baseLabel) {
          btn.textContent = btn.dataset.baseLabel;
        }
      }
      if (btn.dataset.disableIf) {
        let condDisabled = false;
        if (btn.dataset.disableIf === "no-videos") condDisabled = videos.length === 0;
        else if (btn.dataset.disableIf === "no-dots") condDisabled = withDots === 0;
        else if (btn.dataset.disableIf === "cannot-train") condDisabled = !canTrain;
        else if (btn.dataset.disableIf === "lock-not-ready") condDisabled = !(trClipsReady(state) && teClipsReady(state));
        if (condDisabled) btn.disabled = true;
      }
    });
  }

  // ---------- Per-step takeover panel ----------
  function renderTakeoverPanel(stationId) {
    const box = $("stepManualBox");
    if (!box) return;
    const on = isStepTakenOver(stationId);
    box.classList.toggle("hidden", !on);
    if (!on) {
      box.innerHTML = "";
      box.dataset.sig = "";
      return;
    }
    const videos = state.index?.videos || [];
    const idx = STEP_ORDER.indexOf(stationId) + 1;
    let sig = `${stationId}|1`;
    if (stationId === "videos") sig += `|${state.step2ImportMode}`;
    if (stationId === "labels") sig += `|${videos.length === 0}`;

    if (box.dataset.sig !== sig) {
      box.dataset.sig = sig;
      let inner = "";

      if (stationId === "seeing_model") {
        const activeId = state.index?.active_pose_model_id || "";
        const models = state.index?.models || [];
        const modelOpts = models.length
          ? models.map((m) => `<option value="${escapeHtml(m.model_id)}"${m.model_id === activeId ? " selected" : ""}>${escapeHtml(m.name || m.model_id)}</option>`).join("")
          : `<option value="">No models installed</option>`;
        inner = `
          <form id="wsRegisterModelForm" class="ws-form-grid" style="margin-top:10px">
            <div class="field ws-col-3">
              <label for="wsTakeoverModelSelect">Switch active model</label>
              <select id="wsTakeoverModelSelect" ${models.length ? "" : "disabled"}>${modelOpts}</select>
            </div>
            <div class="field ws-col-3">
              <label for="reg_ws_model_id">Model ID</label>
              <input type="text" id="reg_ws_model_id" class="input-mono" placeholder="my_pose_model" required />
            </div>
            <div class="field ws-col-3">
              <label for="reg_ws_name">Display name</label>
              <input type="text" id="reg_ws_name" placeholder="My Pose Model v1" required />
            </div>
            <div class="field ws-col-3">
              <label for="reg_ws_skel">Skeleton</label>
              <select id="reg_ws_skel"><option value="coco17" selected>COCO 17 keypoints</option><option value="halpe26">Halpe 26 keypoints</option></select>
            </div>
            <div class="field ws-col-6">
              <label for="reg_ws_path">Local .onnx file path</label>
              <input type="text" id="reg_ws_path" class="input-mono" placeholder="/path/to/pose_model.onnx" required />
            </div>
            <div class="field ws-col-3">
              <label for="reg_ws_licence">Licence</label>
              <input type="text" id="reg_ws_licence" value="Apache-2.0" required />
            </div>
            <div class="field ws-col-3">
              <label style="margin-bottom:2px">&nbsp;</label>
              <label class="ws-check-label"><input type="checkbox" id="reg_ws_comm" checked /> Commercial use OK</label>
            </div>
            <div class="ws-col-12 ws-form-actions">
              <button type="submit" class="btn btn-primary btn-sm">Register ONNX &amp; Hash SHA-256</button>
              <span class="ws-inline-note">Server computes SHA-256 and detects NCHW/NHWC input shape automatically.</span>
            </div>
          </form>
        `;
      } else if (stationId === "videos") {
        inner = `
          <p class="ws-inline-note">In the <strong>Imported clips</strong> table below, edit Person ID, Exercise, or Split and click outside (or press Enter) to save immediately. Delete removes the clip and its dot table from Training.</p>
          <p class="ws-inline-note" style="margin-top:6px">Only testing a clip without training on it? Add it on the <strong>Testing</strong> page instead — Testing uploads stay completely isolated from Training.</p>
        `;
      } else if (stationId === "dots") {
        inner = `
          <div class="ws-check-row">
            <label class="ws-check-label" for="wsExtractSkipExisting">
              <input type="checkbox" id="wsExtractSkipExisting" checked />
              Skip clips that already have dot tables (saves time)
            </label>
            <span class="ws-inline-note">Use <strong>Re-extract</strong> on an individual clip row to force rebuilding it after changing the seeing model.</span>
          </div>
          <div class="ws-form-actions" style="margin-top:10px">
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-bridge">Confidence &amp; Tracker Thresholds in Settings</button>
          </div>
        `;
      } else if (stationId === "splits") {
        inner = `
          <p class="ws-inline-note">Use the <strong>Per-clip manual overrides</strong> table below to edit individual Person IDs, Split assignments, or Reference-clip flags. Reference clips serve as known-good templates for phase alignment. Split health re-checks person leakage after every edit.</p>
        `;
      } else if (stationId === "reps") {
        inner = `
          <div class="ws-check-row">
            <label class="ws-check-label" for="wsRepOverwrite">
              <input type="checkbox" id="wsRepOverwrite" />
              Overwrite rep cards that already exist on disk
            </label>
            <span class="ws-inline-note">Use the Scope dropdown in the run options above to regenerate cards for one specific video.</span>
          </div>
        `;
      } else if (stationId === "labels") {
        inner = `
          <div class="ws-form-actions">
            <button type="button" id="btnTakeoverManualLabel" class="btn ${state.step6ManualClipOpen ? "btn-primary" : "btn-secondary"} btn-sm" data-ws-action="toggle-manual-labeler" aria-pressed="${state.step6ManualClipOpen ? "true" : "false"}">
              ${state.step6ManualClipOpen ? "Back to Rep Cards" : "Mark Rep on Raw Clip"}
            </button>
            <span class="ws-inline-note">Disputed labels can always be settled by a human without takeover. Takeover also unlocks overriding non-disputed labels and deleting labels.</span>
          </div>
        `;
      } else if (stationId === "trained") {
        inner = `
          <div class="ws-form-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-tracker">Default Epochs &amp; Split Ratios in Settings</button>
            <span class="ws-inline-note">Takeover lets you delete old archived run snapshots from Run history (the live champion cannot be deleted).</span>
          </div>
        `;
      } else if (stationId === "bundle") {
        inner = `
          <div class="ws-form-grid">
            <div class="field ws-col-8">
              <label for="wsBundleCustomDir">Custom bundle directory (optional)</label>
              <input type="text" id="wsBundleCustomDir" class="input-mono" placeholder="./bundle (default) — or /path/to/other/bundle" />
            </div>
            <div class="ws-col-4 ws-form-actions">
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="verify-bundle">Verify This Folder</button>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="load-bundle">Load This Folder</button>
            </div>
          </div>
        `;
      }

      box.innerHTML = `
        <div class="ws-takeover-head">
          <div>
            <h3>Manual controls — Step ${idx}: ${escapeHtml(SPINE_SHORT_TITLES[stationId])}</h3>
            <span class="ws-takeover-note">Unlocked for this step only. Every change is recorded in Activity.</span>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-takeover">Done editing</button>
        </div>
        ${inner}
      `;
    }

    if (stationId === "labels") {
      const b = $("btnTakeoverManualLabel");
      if (b) {
        b.textContent = state.step6ManualClipOpen ? "Back to Rep Cards" : "Mark Rep on Raw Clip";
        b.setAttribute("aria-pressed", String(state.step6ManualClipOpen));
        b.className = `btn ${state.step6ManualClipOpen ? "btn-primary" : "btn-secondary"} btn-sm`;
      }
    }
  }

  // ---------- Step body renderers (signature-gated, inputs never wiped by background events) ----------
  function renderIntoIfChanged(el, sig, html, afterRender) {
    if (!el) return false;
    if (el.dataset.sig === sig) return false;
    el.dataset.sig = sig;
    el.innerHTML = html;
    if (afterRender) afterRender(el);
    return true;
  }

  function buildStep1Body(stationId) {
    const idx = state.index;
    const models = idx?.models || [];
    const catalog = state.downloadableModels || [];
    const activeId = idx?.active_pose_model_id || "";
    const active = models.find((m) => m.model_id === activeId) || null;
    const installedIds = new Set(models.map((m) => m.model_id));
    const skelDots = active?.skeleton_id === "halpe26" ? "26" : "17";

    const sig = [
      stationId, activeId,
      models.map((m) => `${m.model_id}:${m.status}:${m.licence}:${m.commercial_ok}:${m.sha256 || ""}`).join(","),
      catalog.map((c) => c.model_id).join(","),
      state.downloadingModelId || "",
    ].join("|");

    const installedHtml = models.length
      ? `<div class="ws-model-grid">${models.map((m) => {
          const isActive = m.model_id === activeId;
          return `
            <div class="ws-model-option${isActive ? " is-active" : ""}">
              <div class="ws-model-top">
                <span class="ws-model-name">${escapeHtml(m.name || m.model_id)}</span>
                ${isActive ? `<span class="badge accent">Active</span>` : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="use-model" data-model-id="${escapeHtml(m.model_id)}">Use</button>`}
              </div>
              ${m.notes ? `<p class="ws-model-desc">${escapeHtml(m.notes)}</p>` : ""}
              <div class="ws-badge-row">
                <span class="badge neutral">${escapeHtml(m.skeleton_id || "coco17")}</span>
                <span class="badge ${m.commercial_ok ? "ok" : "warn"}">${escapeHtml(m.licence || "licence?")}</span>
                <span class="badge neutral mono">${escapeHtml(modelInputLabel(m.input_size))}</span>
              </div>
              <div class="ws-model-foot">
                <span class="ws-sha" title="SHA-256 ${escapeHtml(m.sha256 || "")}">sha256: ${escapeHtml(String(m.sha256 || "").slice(0, 12) || "--")}…</span>
              </div>
            </div>
          `;
        }).join("")}</div>`
      : `<p class="ws-inline-note">No seeing models installed yet. Download one of the Apache-2.0 MoveNet models below — it is verified by SHA-256 before use.</p>`;

    const catalogHtml = catalog.length
      ? `<div class="ws-model-grid">${catalog.map((c) => {
          const installed = installedIds.has(c.model_id);
          const thisDl = state.downloadingModelId === c.model_id;
          const anyDl = Boolean(state.downloadingModelId);
          const sizeMb = c.size_bytes ? `${(Number(c.size_bytes) / 1_000_000).toFixed(1)} MB` : "--";
          let action = `<button type="button" class="btn btn-primary btn-sm" data-ws-action="download-model" data-model-id="${escapeHtml(c.model_id)}" ${anyDl ? "disabled" : ""}>${thisDl ? "Downloading…" : "Download"}</button>`;
          if (installed) {
            const isActive = c.model_id === activeId;
            action = isActive
              ? `<span class="badge accent">Active</span>`
              : `<span class="badge ok">Installed</span><button type="button" class="btn btn-secondary btn-sm" data-ws-action="use-model" data-model-id="${escapeHtml(c.model_id)}">Use</button>`;
          }
          return `
            <div class="ws-model-option${installed && c.model_id === activeId ? " is-active" : ""}">
              <div class="ws-model-top">
                <span class="ws-model-name">${escapeHtml(c.name)}</span>
                <span class="badge ok">${escapeHtml(c.licence || "Apache-2.0")}</span>
              </div>
              <p class="ws-model-desc">${escapeHtml(c.description || "")}</p>
              <div class="ws-model-foot">
                <span class="ws-badge-row"><span class="badge neutral mono">${sizeMb}</span><span class="badge neutral mono">${escapeHtml(modelInputLabel(c.input_size))}</span></span>
                <div class="ws-badge-row">${action}</div>
              </div>
            </div>
          `;
        }).join("")}</div>`
      : `<p class="ws-inline-note">Model catalog unavailable — check server connection.</p>`;

    return {
      sig,
      html: `
        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Active seeing model</span>
            <span class="ws-kpi-value text-val wrap">${escapeHtml(active ? (active.name || active.model_id) : "None")}</span>
            <span class="ws-kpi-sub">${escapeHtml(activeId || "Download one below to begin")}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Keypoints per frame</span>
            <span class="ws-kpi-value">${active ? skelDots : "--"}</span>
            <span class="ws-kpi-sub">${escapeHtml(active?.skeleton_id || "Skeleton definition")}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Model licence</span>
            <span class="ws-kpi-value text-val">${escapeHtml(active?.licence || "--")}</span>
            <span class="ws-kpi-sub">${active ? (active.commercial_ok ? "Commercial use marked OK" : "Review licence before shipping") : "Commercial hygiene checked first"}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Input resolution</span>
            <span class="ws-kpi-value">${active ? escapeHtml(modelInputLabel(active.input_size)) : "--"}</span>
            <span class="ws-kpi-sub">Pixels per input frame</span>
          </div>
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Installed seeing models</h3>
              <p class="ws-section-sub">Switching changes which model extracts future dot tables. Re-extract existing videos after switching so every dot table comes from the same seeing model.</p>
            </div>
          </div>
          ${installedHtml}
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Download recommended models (Apache-2.0)</h3>
              <p class="ws-section-sub">Downloaded directly to this machine with SHA-256 verification. <strong>Lightning</strong> is fastest; <strong>Thunder</strong> is more accurate on slow stretches and lying-down poses.</p>
            </div>
          </div>
          ${catalogHtml}
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Have your own ONNX pose model?</h3>
              <p class="ws-section-sub">Register a local <code>.onnx</code> file to fingerprint its SHA-256 checksum. Check its training-data licence before commercial use — code licence and dataset licence can differ.</p>
            </div>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="enable-takeover-focus" data-focus="reg_ws_model_id">Register ONNX Manually</button>
          </div>
        </div>
      `,
    };
  }

  function buildImportFormHtml() {
    const mode = state.step2ImportMode === "path" ? "path" : "upload";
    const tabs = `
      <div class="step-manual-tabs" role="group" aria-label="Import method">
        <button type="button" class="step-manual-tab${mode === "upload" ? " active" : ""}" data-ws-action="step2-import-mode" data-mode="upload" aria-pressed="${mode === "upload"}">Upload File</button>
        <button type="button" class="step-manual-tab${mode === "path" ? " active" : ""}" data-ws-action="step2-import-mode" data-mode="path" aria-pressed="${mode === "path"}">Local Path</button>
      </div>
    `;

    const sharedFields = `
      <div class="field ws-col-3">
        <label for="wsImpPerson">Person ID (required)</label>
        <input type="text" id="wsImpPerson" class="input-mono" placeholder="person_01" value="${escapeHtml(state.lastImportPerson || "")}" required />
      </div>
      <div class="field ws-col-3">
        <label for="wsImpExercise">Exercise</label>
        <select id="wsImpExercise">${exerciseOptionsHtml(state.lastImportExercise || "squat")}</select>
      </div>
      <div class="field ws-col-2">
        <label for="wsImpCamera">Camera view</label>
        <select id="wsImpCamera">
          <option value="">Unspecified</option>
          <option value="side">Side view</option>
          <option value="front">Front view</option>
          <option value="other">Other angle</option>
        </select>
      </div>
      <div class="field ws-col-2">
        <label for="wsImpLicence">Dataset licence</label>
        <input type="text" id="wsImpLicence" placeholder="e.g. CC BY 4.0" value="${escapeHtml(state.lastImportLicence || "")}" />
      </div>
      <div class="field ws-col-2">
        <label for="wsImpDataset">Dataset name</label>
        <input type="text" id="wsImpDataset" placeholder="Optional source" />
      </div>
    `;

    return `
      <div class="ws-import-panel" id="wsStep2ImportPanel">
        <div class="ws-section-head">
          <div>
            <h3>Add videos to the training dataset</h3>
            <p class="ws-section-sub">Same person = same <code>person_id</code> across every clip. Never put two different people under one ID.</p>
          </div>
          <div class="ws-badge-row">
            ${tabs}
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="close-step2-import" title="Close import form">Close</button>
          </div>
        </div>
        ${mode === "upload" ? `
          <form id="wsVideoUploadForm" class="ws-form-grid">
            <div class="field ws-col-12">
              <label for="wsUploadFile">Video file</label>
              <input type="file" id="wsUploadFile" accept="video/*" class="step-manual-file-input" required />
            </div>
            ${sharedFields}
            <div class="field ws-col-4">
              <label style="margin-bottom:2px">&nbsp;</label>
              <label class="ws-check-label" for="wsImpComm"><input type="checkbox" id="wsImpComm" /> Commercial use OK (licence verified)</label>
            </div>
            <div class="ws-col-8 ws-form-actions">
              <button type="submit" id="wsImportSubmitBtn" class="btn btn-primary" ${state.importSubmitting ? "disabled" : ""}>${state.importSubmitting ? "Uploading…" : "Upload Video"}</button>
              <span class="ws-inline-note">Stored in Training's own folder — never mixed with Testing uploads.</span>
            </div>
          </form>
        ` : `
          <form id="wsVideoPathForm" class="ws-form-grid">
            <div class="field ws-col-12">
              <label for="wsImpPath">Local video path on this machine</label>
              <input type="text" id="wsImpPath" class="input-mono" placeholder="/home/you/datasets/clip.mp4" required />
            </div>
            ${sharedFields}
            <div class="field ws-col-4">
              <label style="margin-bottom:2px">&nbsp;</label>
              <label class="ws-check-label" for="wsImpComm"><input type="checkbox" id="wsImpComm" /> Commercial use OK (licence verified)</label>
            </div>
            <div class="ws-col-8 ws-form-actions">
              <button type="submit" id="wsImportSubmitBtn" class="btn btn-primary" ${state.importSubmitting ? "disabled" : ""}>${state.importSubmitting ? "Importing…" : "Import Video Path"}</button>
              <span class="ws-inline-note">Reads the file in place via ffmpeg — nothing leaves your device.</span>
            </div>
          </form>
        `}
      </div>
    `;
  }

  function buildStep2Body(stationId) {
    const idx = state.index;
    const videos = idx?.videos || [];
    const uniquePeople = new Set(videos.map((v) => v.person_id)).size;
    const licenceTagged = videos.filter((v) => Boolean(v.licence)).length;
    const takeover = isStepTakenOver("videos");
    const importOpen = step2ImportIsOpen(videos);
    const selectedVid = videos.find((v) => v.video_id === state.selectedStageVideoId) || videos[videos.length - 1] || null;

    const exCounts = {};
    videos.forEach((v) => { exCounts[v.exercise_id] = (exCounts[v.exercise_id] || 0) + 1; });
    const exSummary = Object.entries(exCounts).map(([k, n]) => `${formatExercise(k)} ${n}`).join(" · ");

    const sig = [
      stationId, importOpen, state.step2ImportMode, takeover,
      selectedVid?.video_id || "none",
      videos.map((v) => [v.video_id, v.person_id, v.exercise_id, v.split, v.dot_table_path ? "1" : "0", v.licence || "", v.commercial_ok, v.camera_view || ""].join(":")).join("|"),
    ].join("|");

    let libraryHtml = "";
    if (videos.length > 0 && selectedVid) {
      const camLabel = { side: "Side view", front: "Front view", other: "Other angle" }[selectedVid.camera_view] || "Not recorded";
      const rows = videos.map((v) => {
        const dur = formatDurationSec(v.duration_ms);
        return `
          <tr class="${v.video_id === selectedVid.video_id ? "ws-row-selected" : ""}${takeover ? "" : " ws-clickable-row"}" data-ws-select-kind="stage" data-ws-select-video="${escapeHtml(v.video_id)}">
            <td>
              <span class="ws-table-name">${escapeHtml(v.filename || v.video_id)}</span>
              <span class="ws-table-sub">${escapeHtml(v.video_id)}</span>
            </td>
            <td>${takeover
              ? `<input type="text" class="ws-cell-input input-mono" data-video-field="person_id" data-video-id="${escapeHtml(v.video_id)}" value="${escapeHtml(v.person_id)}" aria-label="Person ID for ${escapeHtml(v.filename)}" />`
              : `<span class="mono">${escapeHtml(v.person_id)}</span>`}</td>
            <td>${takeover
              ? `<select class="ws-cell-select" data-video-field="exercise_id" data-video-id="${escapeHtml(v.video_id)}" aria-label="Exercise for ${escapeHtml(v.filename)}">${exerciseOptionsHtml(v.exercise_id)}</select>`
              : escapeHtml(formatExercise(v.exercise_id))}</td>
            <td>${takeover
              ? `<select class="ws-cell-select" data-video-field="split" data-video-id="${escapeHtml(v.video_id)}" aria-label="Split for ${escapeHtml(v.filename)}">${splitOptionsHtml(v.split || "train")}</select>`
              : splitBadgeHtml(v.split)}</td>
            <td><span class="badge ${v.licence ? "neutral" : "warn"}" title="${escapeHtml(v.licence || "No licence recorded")}">${v.licence ? escapeHtml(v.licence) : "Missing"}</span></td>
            <td>${v.dot_table_path ? `<span class="badge ok">Dots</span>` : `<span class="badge neutral">Raw</span>`}</td>
            <td class="num mono">${dur}</td>
            ${takeover ? `<td class="num"><button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-video" data-video-id="${escapeHtml(v.video_id)}">Delete</button></td>` : ""}
          </tr>
        `;
      }).join("");

      libraryHtml = `
        <div class="ws-section">
          <div class="ws-split-preview">
            <div>
              <div class="ws-video-bar-pair">
                <div class="ws-video-frame">
                  <video src="/api/videos/${encodeURIComponent(selectedVid.video_id)}/stream" muted playsinline controls preload="metadata"></video>
                </div>
                <div class="ws-video-meta-bar">
                  <span><strong>${escapeHtml(formatExercise(selectedVid.exercise_id))}</strong> · ${escapeHtml(selectedVid.filename)}</span>
                  <span class="mono">${escapeHtml(selectedVid.person_id)} · ${escapeHtml(formatSplitName(selectedVid.split))}</span>
                </div>
              </div>
            </div>
            <div class="ws-panel">
              <div class="ws-badge-row" style="margin-bottom:10px">
                ${splitBadgeHtml(selectedVid.split)}
                ${selectedVid.dot_table_path ? `<span class="badge ok">Dots extracted</span>` : `<span class="badge neutral">Raw clip</span>`}
                <span class="badge ${selectedVid.licence ? "neutral" : "warn"}">${escapeHtml(selectedVid.licence || "No licence tag")}</span>
              </div>
              <p class="ws-model-desc" style="margin-bottom:10px">Person <strong class="mono">${escapeHtml(selectedVid.person_id)}</strong> · Camera: ${escapeHtml(camLabel)}${selectedVid.dataset ? ` · Source: ${escapeHtml(selectedVid.dataset)}` : ""}.</p>
              <div class="ws-verify-grid">
                <div class="ws-verify-item"><span>Resolution</span><span class="mono">${selectedVid.width || "--"}×${selectedVid.height || "--"}</span></div>
                <div class="ws-verify-item"><span>Frame rate</span><span class="mono">${selectedVid.fps ? `${Number(selectedVid.fps).toFixed(1)} fps` : "--"}</span></div>
                <div class="ws-verify-item"><span>Duration</span><span class="mono">${formatDurationSec(selectedVid.duration_ms)}</span></div>
                <div class="ws-verify-item"><span>Commercial OK</span><span>${selectedVid.commercial_ok == null ? "--" : selectedVid.commercial_ok ? "Yes" : "No"}</span></div>
              </div>
              <div class="ws-form-actions" style="margin-top:12px">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-one" data-video-id="${escapeHtml(selectedVid.video_id)}">${selectedVid.dot_table_path ? "Re-extract Dots" : "Extract Dots Now"}</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="dots">Open Body Dots</button>
              </div>
            </div>
          </div>
        </div>

        <div class="ws-section flush">
          <div class="ws-section-head">
            <div>
              <h3>Imported clips <span class="count-tag">${videos.length}</span></h3>
              <p class="ws-section-sub">${takeover ? "Takeover is on — click any field in Person, Exercise, or Split to edit and save. Test-split clips cannot move once locked." : "Click any row to preview it. Turn on Do this step myself to edit person IDs, splits, or delete clips."}</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Clip</th><th>Person</th><th>Exercise</th><th>Split</th><th>Licence</th><th>Body dots</th><th class="num">Length</th>${takeover ? `<th class="num">Action</th>` : ""}
                </tr>
              </thead>
              <tbody>${rows}</tbody>
            </table>
          </div>
        </div>
      `;
    } else {
      libraryHtml = `
        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>What makes a clean training dataset?</h3>
              <p class="ws-section-sub">Three rules keep your movement scores honest before training ever starts.</p>
            </div>
          </div>
          <div class="ws-grid-3">
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Rule 1 · Person splits</span>
              <h4>One person = one ID, kept in one split</h4>
              <p>If a person appears in both train and test, the model memorizes their body shape and scores look fake. Import at least 2–3 people so one can be held out.</p>
            </div>
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Rule 2 · Licences</span>
              <h4>Record dataset licences up front</h4>
              <p>Note each source's licence (for example CC BY 4.0). Non-commercial research licences like CC BY-NC block commercial shipping without permission.</p>
            </div>
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Rule 3 · Checklists</span>
              <h4>Three starter exercises ready</h4>
              <p><strong>Squat</strong>, <strong>Glute Bridge</strong>, and <strong>Bird-Dog</strong> ship with versioned rubrics: 3 code-checked angle faults and 3 AI-judged form faults each.</p>
            </div>
          </div>
        </div>
      `;
    }

    return {
      sig,
      html: `
        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Training clips</span>
            <span class="ws-kpi-value">${videos.length}</span>
            <span class="ws-kpi-sub">Isolated from Testing uploads</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Unique people</span>
            <span class="ws-kpi-value">${uniquePeople}</span>
            <span class="ws-kpi-sub">${uniquePeople >= 2 ? "Enough people for holdout splits" : "Import at least 2 for person holdout"}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Exercises</span>
            <span class="ws-kpi-value text-val wrap">${escapeHtml(exSummary || "None yet")}</span>
            <span class="ws-kpi-sub">${videos.length ? "Starter rubrics loaded" : "Squat, Glute Bridge & Bird-Dog supported"}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Licence tags</span>
            <span class="ws-kpi-value">${licenceTagged}/${videos.length}</span>
            <span class="ws-kpi-sub">Clips with recorded licence</span>
          </div>
        </div>
        ${importOpen ? buildImportFormHtml() : ""}
        ${libraryHtml}
      `,
    };
  }

  function buildStep3Body(stationId) {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const activeModelId = state.index?.active_pose_model_id || "None";
    const takeover = isStepTakenOver("dots");
    if (videos.length > 0 && !videos.some((v) => v.video_id === state.selectedDotsVideoId)) {
      const firstWithDots = videos.find((v) => v.dot_table_path) || videos[0];
      state.selectedDotsVideoId = firstWithDots.video_id;
    }
    const selVideo = videos.find((v) => v.video_id === state.selectedDotsVideoId) || null;

    const sig = [
      stationId, videos.length === 0, selVideo?.video_id || "none", activeModelId, takeover,
      videos.map((v) => v.video_id).join(","),
    ].join("|");

    if (videos.length === 0) {
      return {
        sig,
        html: `
          <div class="ws-prereq-band">
            <div class="ws-prereq-copy">
              <div class="ws-prereq-icon">
                <svg viewBox="0 0 24 24" width="18" height="18" fill="none" aria-hidden="true"><circle cx="12" cy="5.5" r="2.2" stroke="currentColor" stroke-width="1.5"/><path d="M12 8v7m0-5-4 2.5M12 10l4 2.5M12 15l-3 5m3-5 3 5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round"/></svg>
              </div>
              <div>
                <h3>Import videos in Step 2 first</h3>
                <p>Body-dot tables are extracted from real imported videos. Once you add clips, this step runs the seeing model over every frame and shows the skeleton overlay right here.</p>
              </div>
            </div>
            <div class="ws-prereq-actions">
              <button type="button" class="btn btn-primary btn-sm" data-ws-action="goto-step" data-step="videos">Go to Step 2 · Videos</button>
            </div>
          </div>
          <div class="ws-section">
            <div class="ws-section-head">
              <div>
                <h3>What a body-dot table stores</h3>
                <p class="ws-section-sub">Lightweight, private movement coordinates — no video pixels ever enter the judging model.</p>
              </div>
            </div>
            <div class="ws-grid-3">
              <div class="ws-contender-card">
                <span class="ws-contender-tag">Structure</span>
                <h4>Frame-by-frame keypoints</h4>
                <p>Each frame stores 17 joint <code>(x, y, score)</code> positions plus a bounding box and exact clock timestamp in milliseconds.</p>
              </div>
              <div class="ws-contender-card">
                <span class="ws-contender-tag">Traceability (Invariant #4)</span>
                <h4>Seeing-model fingerprint</h4>
                <p>Every file records the seeing model ID, version, skeleton name, and SHA-256 hash — and the Rust bridge verifies that fingerprint.</p>
              </div>
              <div class="ws-contender-card">
                <span class="ws-contender-tag">Safety gate</span>
                <h4>"Not sure" before scoring</h4>
                <p>Low-confidence dots, limbs cut off by the frame edge, tiny people, or tilted cameras trigger a deterministic <code>not sure</code> state before scoring.</p>
              </div>
            </div>
          </div>
        `,
      };
    }

    const listHtml = videos.map((v) => `
      <div class="ws-extract-row${v.video_id === selVideo?.video_id ? " is-selected" : ""}">
        <div class="ws-extract-copy" data-ws-select-kind="dots" data-ws-select-video="${escapeHtml(v.video_id)}" role="button" tabindex="0">
          <span class="ws-extract-title">${escapeHtml(v.filename || v.video_id)}</span>
          <span class="ws-extract-meta">${escapeHtml(v.person_id)} · <span data-dot-status="${escapeHtml(v.video_id)}">${v.dot_table_path ? "Extracted" : "Pending"}</span></span>
        </div>
        <div class="ws-badge-row">
          <span class="badge ${v.dot_table_path ? "ok" : "neutral"}" data-dot-badge="${escapeHtml(v.video_id)}">${v.dot_table_path ? "Ready" : "Pending"}</span>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-one" data-video-id="${escapeHtml(v.video_id)}" data-dot-extract-btn="${escapeHtml(v.video_id)}">${v.dot_table_path ? "Redo" : "Extract"}</button>
        </div>
      </div>
    `).join("");

    return {
      sig,
      html: `
        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Extracted clips</span>
            <span class="ws-kpi-value" id="wsDotsDoneKpi">${withDots} / ${videos.length}</span>
            <span class="ws-kpi-sub">Clips with saved dot tables</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Remaining</span>
            <span class="ws-kpi-value" id="wsDotsRemKpi">${Math.max(0, videos.length - withDots)}</span>
            <span class="ws-kpi-sub">Still need extraction</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Batch coverage</span>
            <span class="ws-kpi-value" id="wsDotsPctKpi">${videos.length ? Math.round((withDots / videos.length) * 100) : 0}%</span>
            <div class="progress-track" aria-hidden="true"><div class="progress-fill" id="wsDotsPctBar" style="transform:scaleX(${videos.length ? withDots / videos.length : 0})"></div></div>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Active pose model</span>
            <span class="ws-kpi-value text-val">${escapeHtml(activeModelId)}</span>
            <span class="ws-kpi-sub">Used for all new extractions</span>
          </div>
        </div>

        <div class="ws-split-60">
          <div class="ws-split-col">
            <div class="ws-section-head">
              <div>
                <h3>Skeleton overlay preview</h3>
                <p class="ws-section-sub">${selVideo ? `${escapeHtml(selVideo.filename)} · ${escapeHtml(selVideo.person_id)}` : "Select a clip on the right"}</p>
              </div>
              <span class="badge ${selVideo?.dot_table_path ? "ok" : "neutral"}" id="wsDotsPreviewBadge">${selVideo?.dot_table_path ? "Dots on disk" : "Not extracted yet"}</span>
            </div>
            ${selVideo ? `
              <div class="ws-video-bar-pair" id="wsDotsVideoWrap" data-video="${escapeHtml(selVideo.video_id)}">
                <div class="ws-video-frame">
                  <video id="wsDotsVideo" src="/api/videos/${encodeURIComponent(selVideo.video_id)}/stream" muted playsinline controls preload="metadata"></video>
                  <canvas id="wsDotsCanvas"></canvas>
                </div>
                <div class="ws-video-meta-bar">
                  <label class="ws-check-label" for="wsDotsOverlayChk">
                    <input type="checkbox" id="wsDotsOverlayChk" checked /> Draw skeleton
                  </label>
                  <span class="mono" id="wsDotsFrameStats">${selVideo.dot_table_path ? "Play or scrub to inspect keypoints" : "Extract dots to draw this skeleton"}</span>
                </div>
              </div>
            ` : ""}
          </div>
          <div class="ws-split-col">
            <div class="ws-section-head">
              <div>
                <h3>Batch queue</h3>
                <p class="ws-section-sub">Click a clip to inspect its skeleton.</p>
              </div>
              <button type="button" id="wsDotsBatchSideBtn" class="btn btn-secondary btn-sm" data-ws-action="extract-all" ${getRunningJobForStep("dots") ? "disabled" : ""}>${videos.length - withDots > 0 ? "Extract Pending" : "Re-extract All"}</button>
            </div>
            <div class="ws-extract-list">${listHtml}</div>
          </div>
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Dot-table quality summary</h3>
              <p class="ws-section-sub">Solid dots = confident joints (&gt;30%) · hollow rings = low-confidence estimates · measured from the saved dot table.</p>
            </div>
          </div>
          <div id="wsDotsSummaryMount">
            <p class="ws-inline-note">${selVideo?.dot_table_path ? "Loading summary…" : "No dot table for this clip yet. Click Extract to generate it."}</p>
          </div>
        </div>
      `,
      afterRender: bindDotsPreviewVideo,
    };
  }

  function bindDotsPreviewVideo() {
    const vid = $("wsDotsVideo");
    if (!vid || vid.dataset.bound === "1") return;
    vid.dataset.bound = "1";
    ["timeupdate", "seeked", "loadedmetadata", "play", "pause"].forEach((ev) => {
      vid.addEventListener(ev, updateDotsPreviewOverlay);
    });
    loadDotsPreviewForVideo(vid);
    updateDotsPreviewOverlay();
  }

  async function loadDotsPreviewForVideo(vid) {
    const videos = state.index?.videos || [];
    const curId = state.selectedDotsVideoId;
    const v = videos.find((x) => x.video_id === curId);
    if (!v?.dot_table_path) {
      if (state.dotsPreview.videoId !== curId || state.dotsPreview.table || state.dotsPreview.loading) {
        state.dotsPreview = { videoId: curId || null, table: null, summary: null, loading: false };
        renderDotsSummaryMount();
        updateDotsPreviewOverlay();
      }
      return;
    }
    if (state.dotsPreview.loading && state.dotsPreview.videoId === curId) return;
    if (state.dotsPreview.videoId === curId && state.dotsPreview.table && !state.dotsPreview.stale) {
      renderDotsSummaryMount();
      updateDotsPreviewOverlay();
      return;
    }
    state.dotsPreview = { videoId: curId, table: null, summary: null, loading: true };
    try {
      const [table, summary] = await Promise.all([
        api(`/api/videos/${encodeURIComponent(curId)}/dots`),
        api(`/api/videos/${encodeURIComponent(curId)}/dots/summary`),
      ]);
      if (state.selectedDotsVideoId !== curId) return;
      state.dotsPreview = { videoId: curId, table, summary, loading: false };
    } catch (err) {
      if (state.selectedDotsVideoId !== curId) return;
      state.dotsPreview = { videoId: curId, table: null, summary: null, loading: false, error: err.message };
    }
    renderDotsSummaryMount();
    updateDotsPreviewOverlay();
  }

  function drawDotsPreviewFrame(canvas, kps) {
    if (!canvas || !Array.isArray(kps)) return;
    const ctx = canvas.getContext("2d");
    const styles = getComputedStyle(document.documentElement);
    const accent = styles.getPropertyValue("--color-accent-bright").trim() || "#df822c";
    const ink = styles.getPropertyValue("--color-ink-primary").trim() || "#f2ede6";
    const dim = styles.getPropertyValue("--color-border-strong").trim() || "#4d4740";
    ctx.lineCap = "round";
    for (const [a, b] of BONES_COCO17) {
      if (kps[a] && kps[b] && kps[a].score > 0.3 && kps[b].score > 0.3) {
        ctx.lineWidth = 4;
        ctx.strokeStyle = accent;
        ctx.beginPath();
        ctx.moveTo(kps[a].x, kps[a].y);
        ctx.lineTo(kps[b].x, kps[b].y);
        ctx.stroke();
      }
    }
    kps.forEach((kp) => {
      const conf = Number(kp.score) || 0;
      if (conf <= 0) return; // untracked placeholder — do not draw at (0,0)
      ctx.beginPath();
      if (conf > 0.3) {
        ctx.arc(kp.x, kp.y, 5, 0, Math.PI * 2);
        ctx.fillStyle = ink;
        ctx.fill();
      } else {
        ctx.arc(kp.x, kp.y, 3.5, 0, Math.PI * 2);
        ctx.strokeStyle = dim;
        ctx.lineWidth = 1.6;
        ctx.stroke();
      }
    });
  }

  function updateDotsPreviewOverlay() {
    const vid = $("wsDotsVideo");
    const canvas = $("wsDotsCanvas");
    if (!vid || !canvas) return;
    const ctx = canvas.getContext("2d");
    const chk = $("wsDotsOverlayChk");
    const showOverlay = chk ? chk.checked : true;
    const table = state.dotsPreview.videoId === state.selectedDotsVideoId ? state.dotsPreview.table : null;
    const curVideoId = vid.getAttribute("src") || "";
    const expectedId = state.selectedDotsVideoId || "";
    if (!curVideoId.includes(encodeURIComponent(expectedId)) || !table || !Array.isArray(table.frames) || table.frames.length === 0) {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      const stats = $("wsDotsFrameStats");
      if (stats) {
        const sel = (state.index?.videos || []).find((v) => v.video_id === state.selectedDotsVideoId);
        setText(stats, sel?.dot_table_path ? "Loading dot table…" : "Extract dots to draw this skeleton");
      }
      return;
    }
    const w = table.header?.width || vid.videoWidth || 640;
    const h = table.header?.height || vid.videoHeight || 480;
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const ms = Math.round((vid.currentTime || 0) * 1000);
    const idx = findFrameIndexForTime(table.frames, ms);
    const frame = table.frames[idx];
    if (!frame) return;
    if (showOverlay) drawDotsPreviewFrame(canvas, frame.keypoints);
    const kps = Array.isArray(frame.keypoints) ? frame.keypoints : [];
    const tracked = kps.filter((kp) => (Number(kp.score) || 0) > 0).length;
    const confident = kps.filter((kp) => (Number(kp.score) || 0) > 0.3).length;
    const lowConf = Math.max(0, tracked - confident);
    const stats = $("wsDotsFrameStats");
    if (stats) {
      setText(
        stats,
        tracked === 0
          ? `Frame ${idx + 1}/${table.frames.length} · no person dots detected`
          : `Frame ${idx + 1}/${table.frames.length} · ${confident} confident${lowConf ? ` · ${lowConf} low-conf (rings)` : ""}`
      );
    }
  }

  function renderDotsSummaryMount() {
    const mount = $("wsDotsSummaryMount");
    if (!mount) return;
    if (getTheaterStationId() !== "dots") return;
    const dp = state.dotsPreview;
    const s = dp.summary;
    if (!s) {
      const msg = dp.error
        ? `Could not load dot summary: ${escapeHtml(dp.error)}`
        : dp.table === null && dp.videoId
          ? (state.index?.videos || []).find((v) => v.video_id === dp.videoId)?.dot_table_path ? "Loading summary…" : "No dot table saved for this clip yet."
          : "Select an extracted clip to inspect dot confidence.";
      const html = `<p class="ws-inline-note">${msg}</p>`;
      if (mount.dataset.sig !== html) {
        mount.dataset.sig = html;
        mount.innerHTML = html;
      }
      return;
    }
    const html = `
      <div class="ws-verify-grid">
        <div class="ws-verify-item"><span>Frames saved</span><span class="mono">${s.frame_count ?? "--"}</span></div>
        <div class="ws-verify-item"><span>Mean keypoint score</span><span class="mono">${s.mean_keypoint_score != null ? `${Math.round(Number(s.mean_keypoint_score) * 100)}%` : "--"}</span></div>
        <div class="ws-verify-item"><span>Low-confidence frames</span><span class="mono">${s.low_confidence_frame_fraction != null ? `${(Number(s.low_confidence_frame_fraction) * 100).toFixed(1)}%` : "--"}</span></div>
        <div class="ws-verify-item"><span>Source fps</span><span class="mono">${s.source_fps != null ? Number(s.source_fps).toFixed(1) : "--"}</span></div>
        <div class="ws-verify-item"><span>Skeleton</span><span class="mono">${escapeHtml(s.skeleton_id || "--")}</span></div>
        <div class="ws-verify-item"><span>Pose SHA-256</span><span class="mono" title="${escapeHtml(s.pose_model_sha256 || "")}">${escapeHtml(String(s.pose_model_sha256 || "--").slice(0, 12))}…</span></div>
      </div>
    `;
    if (mount.dataset.sig !== html) {
      mount.dataset.sig = html;
      mount.innerHTML = html;
    }
  }

  function buildStep4Body(stationId) {
    const videos = state.index?.videos || [];
    const sh = state.pipelineStatus?.split_health || state.index?.split_health || null;
    const counts = sh?.summary?.recordings_per_split || {};
    const peopleCounts = sh?.summary?.people_per_split || {};
    const tr = Number(counts.train) || 0;
    const va = Number(counts.val) || 0;
    const te = Number(counts.test) || 0;
    const total = tr + va + te;
    const locked = Boolean(state.pipelineStatus?.test_split_locked ?? state.index?.test_split_locked);
    const ok = sh?.ok !== false;
    const takeover = isStepTakenOver("splits");

    const sig = [
      stationId, locked, ok, sh?.error || "", takeover,
      videos.map((v) => `${v.video_id}:${v.person_id}:${v.split}:${v.is_reference ? 1 : 0}`).join("|"),
    ].join("|");

    const peopleMap = new Map();
    videos.forEach((v) => {
      const key = v.person_id || "(missing person_id)";
      if (!peopleMap.has(key)) peopleMap.set(key, { personId: key, clips: 0, splits: new Set(), exercises: new Set() });
      const entry = peopleMap.get(key);
      entry.clips += 1;
      entry.splits.add(v.split || "train");
      entry.exercises.add(formatExercise(v.exercise_id));
    });
    const peopleRows = [...peopleMap.values()].map((p) => {
      const splitsArr = [...p.splits];
      const leak = splitsArr.length > 1;
      const mainSplit = splitsArr[0] || "train";
      const roleText = leak ? "Leakage — fix split" : mainSplit === "test" ? "Held out — never seen in training" : mainSplit === "val" ? "Checkpoint tuning & early checks" : "Used to fit model weights";
      return `
        <tr>
          <td><span class="mono">${escapeHtml(p.personId)}</span></td>
          <td class="num">${p.clips}</td>
          <td>${escapeHtml([...p.exercises].join(", "))}</td>
          <td>${leak ? `<span class="badge error">Mixed splits</span>` : splitBadgeHtml(mainSplit)}</td>
          <td><span class="ws-inline-note">${escapeHtml(roleText)}</span></td>
        </tr>
      `;
    }).join("");

    const savedRatios = state.splitUiRatios || {};
    const trainDef = savedRatios.train ?? (state.settings?.split_train_ratio != null ? Number(Number(state.settings.split_train_ratio).toFixed(2)) : 0.7);
    const valDef = savedRatios.val ?? (state.settings?.split_val_ratio != null ? Number(Number(state.settings.split_val_ratio).toFixed(2)) : 0.15);
    const seedDef = savedRatios.seed ?? (state.settings?.split_seed != null ? Number(state.settings.split_seed) : 42);

    const clipOverrideRows = videos.map((v) => `
      <tr>
        <td><span class="ws-table-name">${escapeHtml(v.filename)}</span><span class="ws-table-sub">${escapeHtml(v.video_id)}</span></td>
        <td><input type="text" class="ws-cell-input input-mono" data-video-field="person_id" data-video-id="${escapeHtml(v.video_id)}" value="${escapeHtml(v.person_id)}" aria-label="Person ID" /></td>
        <td><select class="ws-cell-select" data-video-field="split" data-video-id="${escapeHtml(v.video_id)}" aria-label="Split">${splitOptionsHtml(v.split || "train")}</select></td>
        <td><label class="ws-check-label"><input type="checkbox" data-video-field="is_reference" data-video-id="${escapeHtml(v.video_id)}" ${v.is_reference ? "checked" : ""} /> Reference</label></td>
      </tr>
    `).join("");

    return {
      sig,
      html: `
        <div class="ws-split-visual">
          <div class="ws-section-head" style="margin-bottom:12px">
            <div>
              <h3>Dataset split allocation</h3>
              <p class="ws-section-sub">The model never sees a Test person's body during training. Lock Test before running benchmarks you compare against each other.</p>
            </div>
            <div class="ws-badge-row">
              <span class="badge ${!ok ? "error" : videos.length ? "ok" : "neutral"}">${!ok ? "Person leakage!" : videos.length ? "No person overlap" : "Awaiting clips"}</span>
              <span class="badge ${locked ? "ok" : "neutral"}">${locked ? "Test locked" : "Test unlocked"}</span>
            </div>
          </div>
          <div class="ws-split-track" title="Train ${tr} · Val ${va} · Test ${te}">
            ${total > 0 ? `<span class="ws-seg-train" style="flex:${tr || 0.001}"></span><span class="ws-seg-val" style="flex:${va || 0.001}"></span><span class="ws-seg-test" style="flex:${te || 0.001}"></span>` : ""}
          </div>
          <div class="ws-split-legend">
            <div class="ws-legend-item">
              <span class="ws-legend-head"><span class="ws-legend-dot ws-seg-train"></span>Train</span>
              <span class="ws-legend-val">${tr} clips</span>
              <span class="ws-legend-sub">${Number(peopleCounts.train) || 0} people learn model weights</span>
            </div>
            <div class="ws-legend-item">
              <span class="ws-legend-head"><span class="ws-legend-dot ws-seg-val"></span>Validation</span>
              <span class="ws-legend-val">${va} clips</span>
              <span class="ws-legend-sub">${Number(peopleCounts.val) || 0} people for model selection</span>
            </div>
            <div class="ws-legend-item">
              <span class="ws-legend-head"><span class="ws-legend-dot ws-seg-test"></span>Test</span>
              <span class="ws-legend-val">${te} clips</span>
              <span class="ws-legend-sub">${Number(peopleCounts.test) || 0} people for honest final scores</span>
            </div>
            <div class="ws-legend-item">
              <span class="ws-legend-head">Unique people</span>
              <span class="ws-legend-val">${peopleMap.size}</span>
              <span class="ws-legend-sub">${peopleMap.size === 0 ? "No people imported yet" : peopleMap.size < 2 ? "Add a second person to hold out test" : ok ? "Person-level isolation active" : "Split leakage detected"}</span>
            </div>
          </div>
          ${!ok ? `<div class="inline-banner error" style="margin-top:12px">${escapeHtml(sh?.error || "A person appears in more than one split. Fix splits before training.")}</div>` : ""}
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Automatic person-level assignment</h3>
              <p class="ws-section-sub">Groups clips by <code>person_id</code> first, then assigns whole people to splits so a person can never straddle train and test.</p>
            </div>
          </div>
          <form id="wsSplitOptionsForm" class="ws-form-grid">
            <div class="field ws-col-2">
              <label for="wsSplitTrainRatio">Train share</label>
              <input type="number" id="wsSplitTrainRatio" min="0" max="1" step="0.05" value="${trainDef}" />
            </div>
            <div class="field ws-col-2">
              <label for="wsSplitValRatio">Val share</label>
              <input type="number" id="wsSplitValRatio" min="0" max="1" step="0.05" value="${valDef}" />
            </div>
            <div class="field ws-col-2">
              <label for="wsSplitSeed">Random seed</label>
              <input type="number" id="wsSplitSeed" min="0" step="1" value="${seedDef}" />
            </div>
            <div class="ws-col-6 ws-form-actions">
              <span class="ws-inline-note">Press Enter here or click <strong>Auto-Assign Splits</strong> above to apply these shares.</span>
            </div>
          </form>
          <p class="ws-inline-note" style="margin-top:8px">With 0.70 / 0.15 shares, the remaining ~0.15 goes to Test. When Test is already locked, re-assigning keeps all Test people frozen and only reshuffles non-test people across Train/Val.</p>
        </div>

        <div class="ws-section flush">
          <div class="ws-section-head">
            <div>
              <h3>Who is in each split?</h3>
              <p class="ws-section-sub">Grouped by person — a clean split has exactly one split badge per person.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Person ID</th><th class="num">Clips</th><th>Exercises</th><th>Split</th><th>Role</th></tr></thead>
              <tbody>${peopleRows || `<tr><td colspan="5" class="empty-cell">No people imported yet — import clips in Step 2.</td></tr>`}</tbody>
            </table>
          </div>
        </div>

        ${takeover ? `
          <div class="ws-section flush">
            <div class="ws-section-head">
              <div>
                <h3>Per-clip manual overrides <span class="badge accent">Takeover</span></h3>
                <p class="ws-section-sub">Edits save as soon as you leave the field. Moving clips into or out of Test is blocked by the server once Test is locked.</p>
              </div>
            </div>
            <div class="table-wrap">
              <table>
                <thead><tr><th>Clip</th><th>Person ID</th><th>Split</th><th>Template flag</th></tr></thead>
                <tbody>${clipOverrideRows}</tbody>
              </table>
            </div>
          </div>
        ` : ""}
      `,
    };
  }

  function buildStep5Body(stationId) {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const cards = state.repCards || [];
    const takeover = isStepTakenOver("reps");
    const filter = state.repGalleryFilter || "all";
    const filtered = filter === "all" ? cards : cards.filter((c) => c.exercise_id === filter);
    const shownCards = filtered.slice(-36).reverse();
    const processedClips = Math.max(videos.filter((v) => v.reps_proposed).length, new Set(cards.map((c) => c.video_id)).size);

    const sig = [
      stationId, withDots, processedClips, takeover, filter,
      videos.filter((v) => v.dot_table_path).map((v) => v.video_id).join(","),
      shownCards.map((c) => c.rep_id).join(","),
      cards.length,
    ].join("|");

    const galleryHtml = shownCards.length
      ? `<div class="ws-rep-grid">${shownCards.map((c) => {
          const repIdx = Number(c.rep?.index ?? 0) + 1;
          const startSec = (Number(c.rep?.start_ms || 0) / 1000).toFixed(1);
          const endSec = (Number(c.rep?.end_ms || 0) / 1000).toFixed(1);
          return `
            <button type="button" class="ws-rep-card" data-ws-action="open-rep" data-rep-id="${escapeHtml(c.rep_id)}" title="Open this rep in Step 6 Labels">
              <div class="ws-rep-thumb"><img src="/api/label-tasks/${encodeURIComponent(c.rep_id)}/files/grid.png?format=jpeg" alt="Rep keyframes for ${escapeHtml(c.rep_id)}" loading="lazy" /></div>
              <div class="ws-rep-cap">
                <span class="ws-rep-cap-title">${escapeHtml(formatExercise(c.exercise_id))} · Rep ${repIdx}</span>
                <span class="ws-rep-cap-meta">${escapeHtml(c.person_id || "")} · ${startSec}s–${endSec}s${c.split ? ` · ${escapeHtml(c.split)}` : ""}</span>
                <span class="ws-rep-cap-link">Review in Labels →</span>
              </div>
            </button>
          `;
        }).join("")}</div>`
      : filter !== "all"
        ? `<p class="ws-inline-note">No cards for this exercise yet. Switch back to All to see other exercises.</p>`
        : "";

    return {
      sig,
      html: `
        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Rep cards built</span>
            <span class="ws-kpi-value">${cards.length}</span>
            <span class="ws-kpi-sub">Evidence packages on disk</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Clips with cards</span>
            <span class="ws-kpi-value">${processedClips}/${withDots}</span>
            <span class="ws-kpi-sub">Of dot-extracted clips</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Dot-ready clips</span>
            <span class="ws-kpi-value">${withDots}</span>
            <span class="ws-kpi-sub">${videos.length - withDots} clips still need dots</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Ready for Step 6</span>
            <span class="ws-kpi-value text-val">${cards.length ? "Cards in queue" : "Not yet"}</span>
            <span class="ws-kpi-sub">Labeling reviews these cards</span>
          </div>
        </div>

        ${withDots === 0 ? `
          <div class="ws-prereq-band">
            <div class="ws-prereq-copy">
              <div>
                <h3>Extract body dots before building rep cards</h3>
                <p>The rep finder looks for movement cycles in body-dot coordinates. Import videos (Step 2) and extract dots (Step 3) first.</p>
              </div>
            </div>
            <div class="ws-prereq-actions">
              <button type="button" class="btn btn-primary btn-sm" data-ws-action="goto-step" data-step="dots">Go to Step 3 · Body Dots</button>
            </div>
          </div>
        ` : `
          <div class="ws-section">
            <div class="ws-section-head">
              <div>
                <h3>Generate evidence cards</h3>
                <p class="ws-section-sub">Runs the deterministic Rust rep finder on saved dot tables — no AI model needed to propose reps.</p>
              </div>
            </div>
            <form id="wsRepOptionsForm" class="ws-form-grid">
              <div class="field ws-col-6">
                <label for="wsRepVideoScope">Clips to process</label>
                <select id="wsRepVideoScope">
                  <option value="">All clips with dot tables (${withDots})</option>
                  ${videos.filter((v) => v.dot_table_path).map((v) => `<option value="${escapeHtml(v.video_id)}">${escapeHtml(v.filename)} · ${escapeHtml(formatExercise(v.exercise_id))}</option>`).join("")}
                </select>
              </div>
              <div class="field ws-col-2">
                <label for="wsRepKeyframes">Keyframes (5–12)</label>
                <input type="number" id="wsRepKeyframes" min="5" max="12" step="1" value="9" />
              </div>
              <div class="ws-col-4 ws-form-actions">
                <span class="ws-inline-note">Press Enter here or click <strong>Generate Rep Cards</strong> above.</span>
              </div>
            </form>
          </div>
          <div class="ws-section">
            <div class="ws-section-head">
              <div>
                <h3>Rep card gallery</h3>
                <p class="ws-section-sub">${cards.length ? `Showing ${shownCards.length} of ${filtered.length} matching cards (${cards.length} total). Click any card to review it in Step 6.` : "Generated cards appear here with keyframe grids and angle summaries."}</p>
              </div>
              <div class="label-pill-strip">
                ${[["all", "All"], ["squat", "Squat"], ["glute_bridge", "Bridge"], ["bird_dog", "Bird-Dog"]].map(([k, label]) => `
                  <button type="button" class="label-pill${filter === k ? " active" : ""}" data-ws-action="filter-rep-gallery" data-filter="${k}" aria-pressed="${filter === k}">${label}</button>
                `).join("")}
              </div>
            </div>
            ${cards.length === 0 ? (
              processedClips > 0 ? `
                <div class="ws-prereq-band" style="border:1px solid var(--color-border-subtle);border-radius:var(--radius-xs);padding:16px">
                  <div class="ws-prereq-copy">
                    <div>
                      <h3>Detection ran, but found 0 complete reps</h3>
                      <p>This happens when a clip has no clear start-to-peak-to-return cycle, the wrong <code>exercise_id</code> was recorded, the camera hides the working joints, or dots were low-confidence. You can re-run detection or mark reps directly on the clip.</p>
                    </div>
                  </div>
                  <div class="ws-prereq-actions">
                    <button type="button" class="btn btn-secondary btn-sm" data-ws-action="generate-reps">Run Detection Again</button>
                    <button type="button" class="btn btn-primary btn-sm" data-ws-action="open-manual-labeler">Mark Reps Manually in Step 6</button>
                  </div>
                </div>
              ` : `
                <div class="ws-prereq-band" style="border:1px solid var(--color-border-subtle);border-radius:var(--radius-xs);padding:16px">
                  <div class="ws-prereq-copy">
                    <div>
                      <h3>Ready to propose repetitions</h3>
                      <p>Your body dots are ready. Click <strong>Generate Rep Cards</strong> to find rep boundaries and render the first evidence cards.</p>
                    </div>
                  </div>
                  <div class="ws-prereq-actions">
                    <button type="button" class="btn btn-primary btn-sm" data-ws-action="generate-reps">Generate Rep Cards</button>
                  </div>
                </div>
              `
            ) : galleryHtml}
          </div>
        `}
      `,
    };
  }

  function buildStep6GuideBody(stationId) {
    const lsum = state.labelQueueSummary || {};
    const total = Number(lsum.total || 0);
    const gold = Number(lsum.gold || 0);
    const envs = state.configuredApiKeyEnvs || [];
    const report = state.calibrationReport;
    const sig = `guide|${stationId}|${total}|${gold}|${envs.join(",")}|${report ? (report.applied ? "a" : "e") : "n"}|${state.step6AutolabelOpen}`;

    return {
      sig,
      html: `
        <div class="ws-section" style="padding-top:14px;padding-bottom:14px">
          <div class="ws-grid-2">
            <div class="ws-panel">
              <div class="ws-badge-row" style="justify-content:space-between;margin-bottom:6px">
                <span class="ws-panel-title" style="margin:0">Connected AI agent (MCP)</span>
                <span class="badge ok">No API key needed</span>
              </div>
              <p class="ws-model-desc" style="margin-bottom:10px">Your chat AI reviews task cards itself using MCP tools <code>label_next_task</code> and <code>label_submit</code> — its vision model scores the reps.</p>
              <div class="ws-form-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="copy-label-prompt">Copy agent labeling prompt</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-handoff">Customize prompt</button>
              </div>
            </div>
            <div class="ws-panel">
              <div class="ws-badge-row" style="justify-content:space-between;margin-bottom:6px">
                <span class="ws-panel-title" style="margin:0">Built-in batch auto-labeler</span>
                <span class="badge ${envs.length ? "ok" : "neutral"}">${envs.length ? `${envs.length} API key env${envs.length === 1 ? "" : "s"} ready` : "Uses your API key"}</span>
              </div>
              <p class="ws-model-desc" style="margin-bottom:10px">Runs a background job that calls Gemini or an OpenAI-compatible endpoint for you. Key is read from a server environment variable — never typed into logs.</p>
              <div class="ws-form-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-autolabel">${state.step6AutolabelOpen ? "Hide batch settings" : "Open batch settings"}</button>
                ${total > 0 ? `<span class="ws-inline-note">${gold} gold labels in project</span>` : ""}
              </div>
            </div>
          </div>
        </div>
      `,
    };
  }

  function renderStep6Extras() {
    const bar = $("step6AutolabelBar");
    if (!bar) return;
    const open = Boolean(state.step6AutolabelOpen);
    bar.classList.toggle("hidden", !open);
    if (!open) {
      bar.innerHTML = "";
      bar.dataset.sig = "";
      return;
    }
    const envs = state.configuredApiKeyEnvs || [];
    const sig = `autolabel|${envs.join(",")}`;
    if (bar.dataset.sig !== sig) {
      bar.dataset.sig = sig;
      bar.innerHTML = `
        <div class="ws-section-head">
          <div>
            <h3>Batch auto-label configuration</h3>
            <p class="ws-section-sub">Submissions from this job are tagged as agent labels and go through the exact same strict answer checker and consensus rules as MCP agents.</p>
          </div>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-autolabel">Close</button>
        </div>
        <form id="wsAutolabelForm" class="ws-form-grid">
          <div class="field ws-col-3">
            <label for="wsAlProvider">Provider</label>
            <select id="wsAlProvider">
              <option value="gemini" selected>Google Gemini</option>
              <option value="openai_compat">OpenAI-compatible API</option>
            </select>
          </div>
          <div class="field ws-col-3">
            <label for="wsAlModel">Model name</label>
            <input type="text" id="wsAlModel" value="gemini-2.5-flash" placeholder="gemini-2.5-flash" required />
          </div>
          <div class="field ws-col-3">
            <label for="wsAlKeyEnv">API key env var name</label>
            ${envs.length
              ? `<select id="wsAlKeyEnv">${envs.map((e) => `<option value="${escapeHtml(e)}" selected>${escapeHtml(e)}</option>`).join("")}</select>`
              : `<input type="text" id="wsAlKeyEnv" placeholder="GEMINI_API_KEY" required />`}
          </div>
          <div class="field ws-col-2">
            <label for="wsAlMaxTasks">Max tasks</label>
            <input type="number" id="wsAlMaxTasks" min="1" max="500" value="50" required />
          </div>
          <div class="field ws-col-12">
            <label for="wsAlExercise">Exercise filter (optional)</label>
            <select id="wsAlExercise" style="max-width:260px">
              <option value="">All exercises</option>
              <option value="squat">Squat</option>
              <option value="glute_bridge">Glute Bridge</option>
              <option value="bird_dog">Bird-Dog</option>
            </select>
          </div>
          <div class="ws-col-12 ws-form-actions">
            <button type="submit" class="btn btn-primary btn-sm" id="wsAlSubmitBtn">Start Batch Auto-Label</button>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-env">Open AI Agent Settings</button>
            ${envs.length === 0
              ? `<span class="ws-inline-note">No API key env vars detected on the server process. Start the server with <code>GEMINI_API_KEY</code> exported, or use the MCP agent prompt above (no key needed).</span>`
              : `<span class="ws-inline-note">Detected env vars on server: ${envs.map(escapeHtml).join(", ")}</span>`}
          </div>
        </form>
      `;
    }
  }

  function buildStep7Body(stationId) {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const lc = state.pipelineStatus?.label_counts || {};
    const trainLabels = Number(lc.accepted_train || 0);
    const testLabels = Number(lc.accepted_test || 0);
    const trClips = Number(state.pipelineStatus?.split_health?.summary?.recordings_per_split?.train || 0);
    const teClips = Number(state.pipelineStatus?.split_health?.summary?.recordings_per_split?.test || 0);
    const locked = Boolean(state.pipelineStatus?.test_split_locked);
    const pyReady = state.environment?.python_training_ready !== false;
    const rows = state.benchmarkRows || [];
    const runs = state.trainingRuns || [];
    const takeover = isStepTakenOver("trained");
    const defaultEpochs = state.settings?.default_train_epochs || 12;

    const canTrain = withDots > 0 && trainLabels > 0 && testLabels > 0;
    const sig = [
      stationId, withDots, trainLabels, testLabels, locked, pyReady, takeover, state.activeRunId || "", state.promotingRunId || "",
      rows.map((r) => `${r.model}:${r.phase_accuracy}:${r.rep_count_mae}:${r.quality_f1}:${r.fault_f1}`).join(","),
      runs.map((r) => `${r.run_id}:${r.status}:${r.metrics?.combined_score}`).join(","),
    ].join("|");

    const gateItem = (title, sub, ok, warnText, okText) => `
      <div class="ws-check-item">
        <div class="ws-check-copy"><strong>${escapeHtml(title)}</strong><span>${escapeHtml(sub)}</span></div>
        <span class="badge ${ok ? "ok" : warnText ? "warn" : "neutral"}">${ok ? "Ready" : (warnText || "Missing")}</span>
      </div>
    `;

    let benchmarkHtml = "";
    if (rows.length > 0) {
      const maxPhase = Math.max(...rows.map((r) => Number(r.phase_accuracy) || 0));
      const minRepMae = Math.min(...rows.map((r) => Number(r.rep_count_mae ?? r.rep_mae ?? Infinity)));
      const maxQual = Math.max(...rows.map((r) => Number(r.quality_f1) || 0));
      const maxFault = Math.max(...rows.map((r) => Number(r.fault_f1) || 0));
      const trs = rows.map((r) => {
        const phase = Number(r.phase_accuracy) || 0;
        const mae = Number(r.rep_count_mae ?? r.rep_mae ?? 0);
        const qual = Number(r.quality_f1) || 0;
        const fault = Number(r.fault_f1) || 0;
        const budget = r.label_budget != null
          ? (r.label_budget > 0 ? `${Math.round(Number(r.label_budget) * 100)}%` : "Rule")
          : String(r.labels_used ?? r.num_labels ?? "--");
        return `
          <tr>
            <td><strong>${escapeHtml(formatModelName(r.model || r.name || "--"))}</strong></td>
            <td class="num">${escapeHtml(budget)}</td>
            <td class="num ${phase === maxPhase && maxPhase > 0 ? "best-val" : ""}">${(phase * 100).toFixed(1)}%</td>
            <td class="num ${mae === minRepMae ? "best-val" : ""}">${mae.toFixed(2)}</td>
            <td class="num ${qual === maxQual && maxQual > 0 ? "best-val" : ""}">${(qual * 100).toFixed(1)}%</td>
            <td class="num ${fault === maxFault && maxFault > 0 ? "best-val" : ""}">${(fault * 100).toFixed(1)}%</td>
          </tr>
        `;
      }).join("");
      benchmarkHtml = `
        <div class="table-wrap">
          <table>
            <thead><tr><th>Model</th><th class="num">Label budget</th><th class="num">Phase acc ↑</th><th class="num">Rep MAE ↓</th><th class="num">Quality F1 ↑</th><th class="num">Fault F1 ↑</th></tr></thead>
            <tbody>${trs}</tbody>
          </table>
        </div>
      `;
    } else {
      benchmarkHtml = `
        <div class="ws-section" style="border-bottom:0">
          <div class="ws-grid-3">
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Baseline 1 · Angle rules</span>
              <h4>Rust Angle Rules</h4>
              <p>Fixed joint-angle thresholds written in code. Uses zero training labels — the simple baseline any ML model must beat.</p>
            </div>
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Baseline 2 · Supervised</span>
              <h4>Supervised TCN</h4>
              <p>A small temporal convolution network trained directly on labeled dot windows. Tests whether plain supervision already suffices.</p>
            </div>
            <div class="ws-contender-card">
              <span class="ws-contender-tag">Candidate 3 · Self-supervised</span>
              <h4>JEPA (SIGReg) &amp; MAE</h4>
              <p>Learns movement structure from unlabeled dot windows, then adapts with labels. Adopted only if it beats both baselines on the same split.</p>
            </div>
          </div>
        </div>
      `;
    }

    const runRows = runs.map((run, rIdx) => {
      const isActive = run.run_id === state.activeRunId || run.status === "promoted";
      const prevRun = runs[rIdx + 1] || null;
      const score = Number(run.metrics?.combined_score ?? 0);
      let deltaHtml = `<span class="run-delta muted">--</span>`;
      if (prevRun && prevRun.metrics?.combined_score != null) {
        const delta = score - Number(prevRun.metrics.combined_score);
        const sign = delta >= 0 ? "+" : "";
        const cls = delta > 1e-6 ? "up" : delta < -1e-6 ? "down" : "muted";
        deltaHtml = `<span class="run-delta ${cls}">${sign}${delta.toFixed(3)}</span>`;
      }
      const statusLabel = isActive ? "Live" : run.status === "superseded" ? "Superseded" : "Archived";
      const statusCls = isActive ? "badge ok" : "badge neutral";
      const busy = state.promotingRunId === run.run_id;
      const canDelete = takeover && !isActive;
      return `
        <tr class="${isActive ? "run-row-active" : ""}">
          <td class="mono">${escapeHtml(run.run_id)}</td>
          <td><span class="${statusCls}">${statusLabel}</span></td>
          <td>${escapeHtml(formatModelName(run.selected_model || "--"))}</td>
          <td class="num">${escapeHtml(`${run.videos_total ?? 0}v · ${run.labels_used ?? 0}L`)}</td>
          <td class="num mono">${score.toFixed(3)} ${deltaHtml}</td>
          <td class="mono">${escapeHtml(run.git_commit || "--")}</td>
          <td class="num">
            <div class="ws-form-actions" style="justify-content:flex-end">
              ${isActive ? `<span class="ws-inline-note">In Testing</span>` : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(run.run_id)}" ${busy ? "disabled" : ""}>${busy ? "Promoting…" : "Promote"}</button>`}
              ${canDelete ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-run" data-run-id="${escapeHtml(run.run_id)}">Delete</button>` : ""}
            </div>
          </td>
        </tr>
      `;
    }).join("");

    return {
      sig,
      html: `
        <div class="ws-split-60">
          <div class="ws-split-col">
            <div class="ws-section-head">
              <div>
                <h3>Train &amp; benchmark run</h3>
                <p class="ws-section-sub">Trains on Train labels, selects the winner on Validation, and reports honest locked-test scores. Saves an isolated snapshot folder per run.</p>
              </div>
            </div>
            <form id="wsTrainOptionsForm">
              <div class="ws-form-grid">
                <div class="field ws-col-4">
                  <label for="wsTrainEpochs">Training epochs</label>
                  <input type="number" id="wsTrainEpochs" min="1" max="200" step="1" value="${defaultEpochs}" />
                </div>
                <div class="field ws-col-8">
                  <label>Label pool</label>
                  <div class="ws-panel" style="min-height:30px;display:flex;align-items:center;padding:5px 10px">
                    <span class="mono" style="font-size:12px">${trainLabels} train · ${testLabels} test accepted/gold labels</span>
                  </div>
                </div>
              </div>
              <div class="ws-check-row" style="margin-top:10px">
                <label class="ws-check-label" for="wsTrainForcePromote">
                  <input type="checkbox" id="wsTrainForcePromote" />
                  Promote to live Testing even if score does not beat current model
                </label>
              </div>
              <div class="ws-form-actions" style="margin-top:12px">
                <span class="ws-inline-note">Click <strong>${runs.length ? "Train New Run" : "Train & Benchmark"}</strong> above to start with these settings.</span>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="refresh-benchmark">Refresh Scores</button>
              </div>
            </form>
            <p class="ws-inline-note" style="margin-top:10px">${locked ? "Test split is locked — every run is scored on the exact same held-out people." : "Test split locks automatically when training starts so later runs stay comparable."}</p>
          </div>
          <div class="ws-split-col">
            <div class="ws-section-head">
              <div>
                <h3>Readiness gates</h3>
                <p class="ws-section-sub">Checked in Rust before training is allowed to start.</p>
              </div>
            </div>
            <div class="ws-check-list">
              ${gateItem("Body dots extracted", `${withDots} video(s) with dot tables`, withDots > 0)}
              ${gateItem("Train labels", `${trainLabels} accepted/gold in train (${trClips} train clips)`, trainLabels > 0)}
              ${gateItem("Held-out test labels", `${testLabels} accepted/gold in test (${teClips} test clips)`, testLabels > 0)}
              ${gateItem("Python training environment", pyReady ? "PyTorch virtual environment and motions_py ready" : (state.environment?.python_issue || "Missing Python training env"), pyReady, "Setup needed")}
            </div>
            ${!canTrain ? `
              <div class="ws-form-actions" style="margin-top:12px">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="${withDots === 0 ? "dots" : (trClips === 0 || teClips === 0 ? "splits" : "labels")}">Fix Gate: Open ${withDots === 0 ? "Body Dots" : (trClips === 0 || teClips === 0 ? "Splits" : "Labels")}</button>
              </div>
            ` : ""}
          </div>
        </div>

        <div class="ws-section flush">
          <div class="ws-section-head">
            <div>
              <h3>Three-way benchmark</h3>
              <p class="ws-section-sub">Compared on identical person-level splits. <strong>Phase acc</strong> = % of frames in right phase · <strong>Rep MAE</strong> = average reps off (lower is better) · <strong>Quality / Fault F1</strong> = form-score agreement (higher is better).</p>
            </div>
          </div>
          ${benchmarkHtml}
        </div>

        <div class="ws-section flush">
          <div class="ws-section-head">
            <div>
              <h3>Run history <span class="count-tag">${runs.length}</span></h3>
              <p class="ws-section-sub">Champion/challenger rule: a new run replaces the live Testing model only when it beats or ties the current champion on locked test — or when Force promote is checked. Promote rolls back instantly.</p>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead><tr><th>Run</th><th>Status</th><th>Winner</th><th class="num">Data</th><th class="num">Test score</th><th>Commit</th><th class="num">Action</th></tr></thead>
              <tbody>${runRows || `<tr><td colspan="7" class="empty-cell">No training runs saved yet. Your first completed run appears here with its locked-test score and rollback snapshot.</td></tr>`}</tbody>
            </table>
          </div>
        </div>
      `,
    };
  }

  function renderBundleReportMount() {
    const mount = $("wsBundleReportMount");
    if (!mount) return;
    if (getTheaterStationId() !== "bundle") return;
    let html = "";
    let sig = "idle";
    if (state.bundleVerifyBusy) {
      sig = "busy";
      html = `<p class="ws-inline-note"><span class="mini-spinner" style="display:inline-block;margin-right:6px;vertical-align:middle"></span>Verifying manifest, SHA-256 checksums, and running ONNX smoke inference…</p>`;
    } else if (state.bundleVerifyError) {
      sig = `err|${state.bundleVerifyError}`;
      html = `
        <div class="inline-banner error">${escapeHtml(state.bundleVerifyError)}</div>
        <div class="ws-form-actions" style="margin-top:10px">
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained">Open Step 7 · Train</button>
        </div>
      `;
    } else if (state.bundleVerifyResult) {
      const r = state.bundleVerifyResult;
      sig = `ok|${JSON.stringify(r)}`;
      const checkItem = (label, val) => `<div class="ws-verify-item"><span>${escapeHtml(label)}</span>${val}</div>`;
      html = `
        <div class="ws-verify-grid">
          ${checkItem("Bundle version", `<span class="badge ok">${escapeHtml(r.bundle_version || "OK")}</span>`)}
          ${checkItem("Pose SHA-256", `<span class="badge ${r.pose_sha256_ok ? "ok" : "error"}">${r.pose_sha256_ok ? "Match" : "Mismatch"}</span>`)}
          ${checkItem("Judging SHA-256", `<span class="badge ${r.judging_sha256_ok ? "ok" : "error"}">${r.judging_sha256_ok ? "Match" : "Mismatch"}</span>`)}
          ${checkItem("Detector SHA-256", r.detector_sha256_ok == null ? `<span class="badge neutral">Not separate</span>` : `<span class="badge ${r.detector_sha256_ok ? "ok" : "error"}">${r.detector_sha256_ok ? "Match" : "Mismatch"}</span>`)}
          ${checkItem("ONNX smoke pass", `<span class="badge ${r.smoke_inference_ok ? "ok" : "error"}">${r.smoke_inference_ok ? "Passed" : "Failed"}</span>`)}
          ${checkItem("Outputs finite", `<span class="badge ${r.all_outputs_finite ? "ok" : "error"}">${r.all_outputs_finite ? "Clean" : "NaN / Inf"}</span>`)}
          ${checkItem("Embedding dim", `<span class="mono">${escapeHtml(String(r.embedding_dim ?? "--"))}</span>`)}
          ${checkItem("Skeleton", `<span class="mono">${escapeHtml(r.skeleton_id || "--")}</span>`)}
        </div>
        <p class="ws-inline-note" style="margin-top:8px">Verified folder: <code class="mono">${escapeHtml(r.bundle_dir || "bundle")}</code> · Bridge ${escapeHtml(r.bridge_version || "--")}</p>
      `;
    } else {
      html = `<p class="ws-inline-note">Not verified in this session yet. Click <strong>Verify Files</strong> to run checksum verification and a real ONNX forward pass right now.</p>`;
    }
    if (mount.dataset.sig !== sig) {
      mount.dataset.sig = sig;
      mount.innerHTML = html;
    }
  }

  function buildStep8Body(stationId) {
    const info = state.bundleInfo || null;
    const runs = state.trainingRuns || [];
    const activeRun = runs.find((r) => r.run_id === state.activeRunId) || null;
    const loaded = Boolean(state.bundleLoaded);

    const sig = [
      stationId, loaded, info?.bundle_version || info?.version || "", info?.skeleton_id || "", info?.judging_model_path || "",
      state.activeRunId || "", runs.map((r) => `${r.run_id}:${r.status}`).join(","),
    ].join("|");

    const rollbackRuns = runs.filter((r) => r.run_id !== state.activeRunId && r.status !== "promoted").slice(0, 4);

    return {
      sig,
      html: `
        <div class="ws-bundle-status-band">
          <div class="ws-bundle-status-main">
            <div class="ws-bundle-badge-icon${loaded ? "" : " idle"}">
              ${loaded
                ? `<svg viewBox="0 0 24 24" width="22" height="22" fill="none" aria-hidden="true"><path d="m5 12.5 4.2 4.2L19 7" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
                : `<svg viewBox="0 0 24 24" width="20" height="20" fill="none" aria-hidden="true"><path d="M12 3 4 7.5v9L12 21l8-4.5v-9L12 3Z" stroke="currentColor" stroke-width="1.5"/><path d="M4 7.5 12 12l8-4.5M12 12v9" stroke="currentColor" stroke-width="1.5"/></svg>`}
            </div>
            <div>
              <h3>${loaded ? "Bundle loaded and live in Testing" : "Trained bundle is not loaded yet"}</h3>
              <p>${loaded
                ? "The ONNX judging model, seeing model weights, and bridge settings are packaged and verified in memory."
                : "Once Step 7 exports a bundle — or you load a bundle folder from disk — checksums and the live model appear here."}</p>
            </div>
          </div>
          <div class="ws-prereq-actions">
            ${loaded
              ? `<span class="badge ok">Active in Testing</span>`
              : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained">${runs.length ? "Open Training Runs" : "Go to Step 7 · Train"}</button>`}
          </div>
        </div>

        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Bundle version</span>
            <span class="ws-kpi-value text-val">${escapeHtml(loaded ? (info?.bundle_version || info?.version || "--") : "--")}</span>
            <span class="ws-kpi-sub">Recorded in manifest.json</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Skeleton definition</span>
            <span class="ws-kpi-value text-val">${escapeHtml(loaded ? (info?.skeleton_id || "--") : "--")}</span>
            <span class="ws-kpi-sub">Must match seeing model dots</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Active champion run</span>
            <span class="ws-kpi-value text-val mono">${escapeHtml(state.activeRunId || "--")}</span>
            <span class="ws-kpi-sub">${activeRun?.metrics?.combined_score != null ? `Locked-test score ${Number(activeRun.metrics.combined_score).toFixed(3)}` : (loaded ? "Exported bundle" : "No promoted run yet")}</span>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Saved snapshots</span>
            <span class="ws-kpi-value">${runs.length}</span>
            <span class="ws-kpi-sub">Self-contained rollback folders</span>
          </div>
        </div>

        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Bundle verification report</h3>
              <p class="ws-section-sub">Checks manifest.json, bridge version match, SHA-256 hashes of both ONNX models, and runs a live ONNX inference pass to confirm valid outputs.</p>
            </div>
            <span class="ws-inline-note">Click <strong>Verify Files</strong> above to run checks now.</span>
          </div>
          <div id="wsBundleReportMount"></div>
        </div>

        <div class="ws-section">
          <div class="ws-grid-2">
            <div>
              <h3 style="margin:0 0 8px;font-size:14px">What's inside bundle/</h3>
              <div class="ws-file-list">
                <div class="ws-file-row">
                  <div><strong>manifest.json</strong><span>Bundle version, skeleton ID &amp; joint names, bridge window settings, seeing-model SHA-256, and label summary.</span></div>
                </div>
                <div class="ws-file-row">
                  <div><strong>movement_encoder.onnx</strong><span>The winning judging network exported to ONNX — runs on desktop or phone without Python.</span></div>
                </div>
                <div class="ws-file-row">
                  <div><strong>&lt;pose_model&gt;.onnx</strong><span>Copy of the exact seeing-model weights so the app extracts dots with the same model training used.</span></div>
                </div>
              </div>
            </div>
            <div>
              <h3 style="margin:0 0 8px;font-size:14px">Switch live model or roll back</h3>
              <p class="ws-section-sub" style="margin-bottom:10px">Promoting a saved run verifies its snapshot on disk first, updates <code>bundle/</code>, and reloads Testing with zero downtime.</p>
              ${rollbackRuns.length
                ? `<div class="ws-check-list">${rollbackRuns.map((r) => `
                    <div class="ws-check-item">
                      <div class="ws-check-copy">
                        <strong class="mono">${escapeHtml(r.run_id)}</strong>
                        <span>${escapeHtml(formatModelName(r.selected_model || "--"))} · score ${Number(r.metrics?.combined_score ?? 0).toFixed(3)}</span>
                      </div>
                      <button type="button" class="btn btn-secondary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(r.run_id)}" ${state.promotingRunId === r.run_id ? "disabled" : ""}>${state.promotingRunId === r.run_id ? "Switching…" : "Roll back"}</button>
                    </div>
                  `).join("")}</div>`
                : `<div class="ws-panel"><p class="ws-inline-note">${runs.length === 0 ? "No training runs saved yet. Once you have multiple runs, earlier champions appear here for one-click rollback." : "Only one run exists so far — previous champions appear here for one-click rollback once you train additional runs."}</p></div>`}
              <div class="ws-form-actions" style="margin-top:12px">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained">Open Run History</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-bundle">Bundle Folder Settings</button>
              </div>
            </div>
          </div>
        </div>
      `,
      afterRender: () => {
        const mount = $("wsBundleReportMount");
        if (mount) mount.dataset.sig = "";
        renderBundleReportMount();
      },
    };
  }

  // ---------- Step body dispatcher & main renderTheater ----------
  function renderStepBody(stationId, info) {
    const body = $("theaterBody");
    const step6Stage = $("step6LabelingStage");
    if (!body || !step6Stage) return;

    const showStep6 = stationId === "labels";
    step6Stage.classList.toggle("hidden", !showStep6);
    const hideBodyForManualLabeler = showStep6 && state.step6ManualClipOpen && isStepTakenOver("labels");
    body.classList.toggle("hidden", hideBodyForManualLabeler);

    const step6FooterMount = $("step6FooterNavMount");
    if (hideBodyForManualLabeler) {
      body.innerHTML = "";
      body.dataset.sig = "";
      if (step6FooterMount) {
        step6FooterMount.innerHTML = "";
        step6FooterMount.dataset.sig = "";
      }
      return;
    }

    let built;
    if (stationId === "seeing_model") built = buildStep1Body(stationId);
    else if (stationId === "videos") built = buildStep2Body(stationId);
    else if (stationId === "dots") built = buildStep3Body(stationId);
    else if (stationId === "splits") built = buildStep4Body(stationId);
    else if (stationId === "reps") built = buildStep5Body(stationId);
    else if (stationId === "labels") built = buildStep6GuideBody(stationId);
    else if (stationId === "trained") built = buildStep7Body(stationId);
    else built = buildStep8Body(stationId);

    const fullHtml = stationId === "labels" ? built.html : built.html + footerNavHtml(stationId, info);
    if (stationId === "labels" && step6FooterMount) {
      renderIntoIfChanged(step6FooterMount, `f6|${info.done}|${state.bundleLoaded}`, footerNavHtml("labels", info));
    }
    renderIntoIfChanged(body, built.sig, fullHtml, (el) => {
      if (built.afterRender) built.afterRender(el);
      if (stationId === "videos" && state.step2ImportOpen !== false) bindStep2DropZone();
    });

    if (stationId === "dots") {
      // After first build, ensure dot preview loads for the selected video.
      bindDotsPreviewVideo();
      syncDotsDynamic();
      renderDotsSummaryMount();
    }
    if (stationId === "bundle") renderBundleReportMount();
  }

  function bindStep2DropZone() {
    const input = $("wsUploadFile");
    const panel = $("wsStep2ImportPanel");
    if (!input || !panel || panel.dataset.dropBound === "1") return;
    panel.dataset.dropBound = "1";
    ["dragenter", "dragover"].forEach((ev) => {
      panel.addEventListener(ev, (e) => {
        e.preventDefault();
        panel.style.borderBottomColor = "var(--color-accent-bright)";
      });
    });
    ["dragleave", "drop"].forEach((ev) => {
      panel.addEventListener(ev, (e) => {
        e.preventDefault();
        panel.style.borderBottomColor = "";
      });
    });
    panel.addEventListener("drop", (e) => {
      const files = e.dataTransfer?.files;
      if (files && files.length > 0) {
        input.files = files;
        showToast(`Selected ${files[0].name} — click Upload Video to import.`, "info");
      }
    });
  }

  function syncDotsDynamic() {
    const videos = state.index?.videos || [];
    if (!videos.length) return;
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const pct = withDots / videos.length;
    setText($("wsDotsDoneKpi"), `${withDots} / ${videos.length}`);
    setText($("wsDotsRemKpi"), String(Math.max(0, videos.length - withDots)));
    setText($("wsDotsPctKpi"), `${Math.round(pct * 100)}%`);
    const bar = $("wsDotsPctBar");
    if (bar) bar.style.transform = `scaleX(${pct})`;
    videos.forEach((v) => {
      const b = document.querySelector(`[data-dot-badge="${v.video_id}"]`);
      if (b) {
        b.className = `badge ${v.dot_table_path ? "ok" : "neutral"}`;
        setText(b, v.dot_table_path ? "Ready" : "Pending");
      }
      const s = document.querySelector(`[data-dot-status="${v.video_id}"]`);
      if (s) setText(s, v.dot_table_path ? "Extracted" : "Pending");
      const btn = document.querySelector(`[data-dot-extract-btn="${v.video_id}"]`);
      if (btn) setText(btn, v.dot_table_path ? "Redo" : "Extract");
    });
    const badge = $("wsDotsPreviewBadge");
    const sel = videos.find((v) => v.video_id === state.selectedDotsVideoId);
    if (badge && sel) {
      badge.className = `badge ${sel.dot_table_path ? "ok" : "neutral"}`;
      setText(badge, sel.dot_table_path ? "Dots on disk" : "Not extracted yet");
    }
    const sideBtn = $("wsDotsBatchSideBtn");
    if (sideBtn) {
      const job = getRunningJobForStep("dots");
      sideBtn.disabled = Boolean(job);
      setText(sideBtn, job ? "Extracting…" : (videos.length - withDots > 0 ? "Extract Pending" : "Re-extract All"));
    }
    loadDotsPreviewForVideo();
  }

  function syncWorkspaceDynamic(stationId) {
    // Keep Step 3 summary and Step 8 report synced with live data.
    if (stationId === "dots") {
      syncDotsDynamic();
      renderDotsSummaryMount();
    }
    if (stationId === "bundle") renderBundleReportMount();

    // Header primary buttons that depend on labels job running update their busy label cleanly.
    const actionsEl = $("theaterActions");
    if (actionsEl) {
      const stepJob = getRunningJobForStep(stationId);
      actionsEl.querySelectorAll("button[data-no-job='1']").forEach((btn) => {
        if (btn.dataset.disableIf && btn.disabled && !stepJob) return;
        if (stepJob && btn.dataset.wsAction !== "load-bundle" && btn.dataset.wsAction !== "verify-bundle") {
          btn.disabled = true;
        }
      });
    }
  }

  function renderTheater() {
    if ($("trainingTabBar")) {
      renderTrainingWorkspace();
      return;
    }
    const body = $("theaterBody");
    const titleEl = $("outputNodeTitle");
    const actionsEl = $("theaterActions");
    if (!body || !titleEl || !actionsEl) return;

    const stationId = getTheaterStationId();
    const stageEl = $("pipelineStage");
    const prevStation = stageEl?.dataset.station || null;
    if (stageEl) stageEl.dataset.station = stationId;
    if (prevStation && prevStation !== stationId) {
      const sc = $("stepWorkspaceScroll");
      if (sc) sc.scrollTop = 0;
      if (stationId !== "labels" && state.labelPlaying) stopLabelPlayback();
    }

    const info = computeStepStatus(stationId);
    const meta = getStepMeta(stationId);
    const stepNum = Math.max(1, STEP_ORDER.indexOf(stationId) + 1);

    setText($("stageStepKicker"), `STEP ${stepNum} OF ${STEP_ORDER.length} · ${groupLabelForStep(stationId).toUpperCase()}`);
    setText(titleEl, meta.title);
    setText($("stageStepSub"), meta.purpose);
    setText($("wsStepStatusText"), info.statusText);

    const pillEl = $("outputNodePill");
    if (pillEl) {
      const pSig = `${info.badgeCls}|${info.badgeText}|${info.isWorking}`;
      if (pillEl.dataset.sig !== pSig) {
        pillEl.dataset.sig = pSig;
        pillEl.className = info.badgeCls;
        pillEl.innerHTML = info.isWorking ? `<span class="mini-spinner" aria-hidden="true"></span>${escapeHtml(info.badgeText)}` : escapeHtml(info.badgeText);
      }
    }

    const statusDot = $("wsStepStatusDot");
    if (statusDot) {
      const dotCls = info.isWorking ? "warn" : info.isError ? "error" : info.done ? "ok" : "";
      statusDot.classList.toggle("hidden", !dotCls);
      if (dotCls) statusDot.className = `status-dot ${dotCls}`;
    }

    const jumpWrap = $("wsPrereqJump");
    if (jumpWrap) {
      const prereqId = info.prereqStepId && !info.done && stationId !== "bundle" ? info.prereqStepId : "";
      if (jumpWrap.dataset.sig !== prereqId) {
        jumpWrap.dataset.sig = prereqId;
        jumpWrap.innerHTML = prereqId
          ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="${prereqId}">Go to Step ${STEP_ORDER.indexOf(prereqId) + 1} · ${escapeHtml(SPINE_SHORT_TITLES[prereqId])} →</button>`
          : "";
      }
    }

    renderHandoffPanel(stationId);
    renderStepFeedbackBanner();
    renderTheaterActions(stationId, info, actionsEl);
    syncStepJobStrip();
    renderTakeoverPanel(stationId);
    renderStepBody(stationId, info);

    if (stationId === "labels") {
      renderStep6Extras();
      syncStep6ManualView();
      renderLabelBrowser();
    }

    syncWorkspaceDynamic(stationId);
  }

  // ---------- Workspace actions, two-step confirms, forms & delegation ----------
  async function copyTextToClipboard(text, okMessage) {
    const str = String(text || "");
    if (!str.trim()) return false;
    try {
      if (navigator.clipboard && window.isSecureContext) {
        await navigator.clipboard.writeText(str);
      } else {
        const ta = document.createElement("textarea");
        ta.value = str;
        ta.style.position = "fixed";
        ta.style.opacity = "0";
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      showToast(okMessage || "Copied to clipboard.", "ok");
      return true;
    } catch (err) {
      showToast(`Could not copy automatically — select the text and copy manually. (${err.message})`, "error");
      return false;
    }
  }

  function confirmTwoStep(key, btn, confirmLabel, fn) {
    if (state.confirmActionKey !== key) {
      state.confirmActionKey = key;
      btn.dataset.origLabel = btn.textContent;
      btn.textContent = confirmLabel;
      btn.classList.add("is-confirming");
      if (state.confirmActionTimer) clearTimeout(state.confirmActionTimer);
      state.confirmActionTimer = setTimeout(() => {
        state.confirmActionKey = null;
        if (btn && document.body.contains(btn)) {
          btn.textContent = btn.dataset.origLabel || "Confirm";
          btn.classList.remove("is-confirming");
        }
      }, 4500);
      return;
    }
    if (state.confirmActionTimer) clearTimeout(state.confirmActionTimer);
    state.confirmActionKey = null;
    btn.classList.remove("is-confirming");
    btn.textContent = btn.dataset.origLabel || btn.textContent;
    fn();
  }

  async function runStep8Verify(customDir) {
    const stepDir = customDir !== undefined ? customDir : ($("wsBundleCustomDir")?.value.trim() || "");
    state.bundleVerifyBusy = true;
    state.bundleVerifyError = null;
    renderTheaterActions(getTheaterStationId(), computeStepStatus(getTheaterStationId()), $("theaterActions"));
    renderBundleReportMount();
    try {
      const q = stepDir ? `?dir=${encodeURIComponent(stepDir)}` : "";
      const r = await api(`/api/bundle/verify${q}`);
      state.bundleVerifyResult = r;
      state.bundleVerifyError = null;
      showToast("Bundle verified: SHA-256 and ONNX smoke pass OK.", "ok");
      fetchAgentLog();
    } catch (err) {
      state.bundleVerifyResult = null;
      state.bundleVerifyError = `Bundle verification failed: ${err.message}`;
    } finally {
      state.bundleVerifyBusy = false;
      if (getTheaterStationId() === "bundle") {
        renderTheaterActions("bundle", computeStepStatus("bundle"), $("theaterActions"));
        renderBundleReportMount();
      }
      const headBtn = document.querySelector('#theaterActions [data-ws-action="verify-bundle"]');
      if (headBtn) headBtn.disabled = false;
      document.querySelectorAll('.ws-section [data-ws-action="verify-bundle"]').forEach((b) => {
        b.disabled = false;
        b.textContent = "Verify Files";
      });
    }
  }

  async function runStep8Load(customDir) {
    const dir = customDir !== undefined ? customDir : ($("wsBundleCustomDir")?.value.trim() || "");
    state.bundleLoadBusy = true;
    try {
      const r = await api("/api/bundle/load", {
        method: "POST",
        body: JSON.stringify(dir ? { dir } : {}),
      });
      showToast(`Bundle loaded (${r.bundle_version || "ready"}) — Testing is now using this ONNX model.`, "ok");
      setStepFeedback("bundle", `Bundle loaded and live in Testing (${r.bundle_version || "version ready"}).`, "ok");
      await Promise.all([refreshHealth(), fetchPipelineStatus()]);
      fetchAgentLog();
    } catch (err) {
      setStepFeedback("bundle", `Could not load bundle: ${err.message}`, "error");
    } finally {
      state.bundleLoadBusy = false;
      if (getTheaterStationId() === "bundle") renderTheater();
    }
  }

  async function runCalibrationFromDrawer() {
    const btn = $("btnRunCalibration");
    const apply = Boolean($("calibrationApplyChk")?.checked);
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Running…";
    }
    try {
      const report = await api("/api/label-tasks/calibrate", {
        method: "POST",
        body: JSON.stringify({ apply }),
      });
      state.calibrationReport = report;
      state.calibrationError = null;
      renderCalibration();
      showToast(apply ? "Calibration complete and applied to rubrics." : "Calibration evaluated (rubrics unchanged).", "ok");
      if (apply) {
        fetchRubrics();
        refreshRepBrowserData();
      }
      fetchAgentLog();
    } catch (err) {
      showToast(`Calibration failed: ${err.message}`, "error");
      state.calibrationError = err.message;
      renderCalibration();
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Run Calibration";
      }
    }
  }

  function focusImportForm() {
    state.step2ImportOpen = true;
    state.selectedStationId = "videos";
    state.followLiveStage = false;
    renderTheater();
    requestAnimationFrame(() => {
      const panel = $("wsStep2ImportPanel");
      panel?.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
      const firstInput = state.step2ImportMode === "path" ? $("wsImpPath") : $("wsUploadFile");
      firstInput?.focus({ preventScroll: true });
    });
  }

  async function handleWorkspaceAction(el, e) {
    const action = el.dataset.wsAction || "";
    const stationId = getTheaterStationId();

    switch (action) {
      case "goto-step": {
        const target = el.dataset.step;
        if (target) selectPipelineStep(target, { followLive: false });
        break;
      }
      case "toggle-takeover": {
        setStepTakeover(stationId, !isStepTakenOver(stationId));
        break;
      }
      case "enable-takeover-focus": {
        setStepTakeover(stationId, true);
        requestAnimationFrame(() => {
          const id = el.dataset.focus;
          if (id) $(id)?.focus();
        });
        break;
      }
      case "dismiss-feedback": {
        setStepFeedback(stationId, "");
        break;
      }
      case "toggle-handoff": {
        state.agentHandoffOpen = !state.agentHandoffOpen;
        renderTheater();
        break;
      }
      case "copy-handoff-prompt": {
        await copyTextToClipboard(getStepMeta(stationId).prompt, "Agent prompt copied — paste it into your AI chat.");
        break;
      }
      case "copy-step-prompt":
      case "copy-label-prompt": {
        await copyTextToClipboard(getStepMeta(stationId === "labels" ? "labels" : stationId).prompt, "Agent labeling prompt copied.");
        break;
      }
      case "copy-handoff-cli": {
        const meta = getStepMeta(stationId);
        const cmd = state.pipelineStatus?.next_action?.step_id === stationId && state.pipelineStatus?.next_action?.command
          ? state.pipelineStatus.next_action.command
          : meta.cli;
        const msg = state.environment?.motions_cli_on_path
          ? "CLI command copied."
          : "CLI command copied (requires standalone motions CLI).";
        await copyTextToClipboard(cmd, msg);
        break;
      }
      case "open-agent-tools": {
        if (!state.showTechDetails) {
          state.showTechDetails = true;
          applyTechDetailsToggle();
        }
        break;
      }
      case "open-activity": {
        if (el.dataset.logs === "1") state.activityShowLogs = true;
        renderJobDock();
        setActivityDrawerOpen(true);
        break;
      }
      case "cancel-job": {
        const jobId = el.dataset.jobId || (getRunningJobForStep(stationId)?.job_id) || "";
        if (!jobId) break;
        el.disabled = true;
        try {
          await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST", body: "{}" });
          showToast("Cancel requested for job.", "info");
        } catch (err) {
          showToast(`Could not cancel job: ${err.message}`, "error");
        } finally {
          if (document.body.contains(el)) el.disabled = false;
        }
        break;
      }
      case "open-settings": {
        setActiveTab("settings");
        selectSettingsTab(el.dataset.pref || "pref-env");
        break;
      }
      case "use-model": {
        const mid = el.dataset.modelId;
        if (mid) await activateSeeingModel(mid);
        break;
      }
      case "download-model": {
        const mid = el.dataset.modelId;
        if (mid) await downloadSeeingModel(mid, { skipLockCheck: true });
        break;
      }
      case "focus-import": {
        focusImportForm();
        break;
      }
      case "close-step2-import": {
        state.step2ImportOpen = false;
        renderTheater();
        break;
      }
      case "step2-import-mode": {
        state.step2ImportMode = el.dataset.mode === "path" ? "path" : "upload";
        renderTheater();
        break;
      }
      case "extract-all": {
        const videos = state.index?.videos || [];
        const withDots = videos.filter((v) => v.dot_table_path).length;
        const remaining = videos.length - withDots;
        const chk = $("wsExtractSkipExisting");
        const skipExisting = chk ? chk.checked : remaining > 0;
        try {
          await triggerExtractDots(null, { skipExisting });
        } catch (err) {
          setStepFeedback("dots", `Could not start extraction: ${err.message}`, "error");
          showToast(err.message, "error");
        }
        break;
      }
      case "extract-one": {
        const vid = el.dataset.videoId;
        if (!vid) break;
        try {
          // Extracting one specific clip always builds its dot table (replaces stale table).
          await triggerExtractDots([vid], { skipExisting: false });
        } catch (err) {
          setStepFeedback("dots", `Could not extract dots for ${vid}: ${err.message}`, "error");
          showToast(err.message, "error");
        }
        break;
      }
      case "auto-split": {
        const tr = $("wsSplitTrainRatio")?.value ?? state.settings?.split_train_ratio;
        const vr = $("wsSplitValRatio")?.value ?? state.settings?.split_val_ratio;
        const seed = $("wsSplitSeed")?.value ?? state.settings?.split_seed;
        if (Number(tr) + Number(vr) > 1.0001) {
          setStepFeedback("splits", "Train share + Val share must be at most 1.0 (the remainder goes to Test).", "error");
          break;
        }
        await triggerAutoSplit({ trainRatio: tr, valRatio: vr, seed });
        break;
      }
      case "lock-splits": {
        confirmTwoStep("lock-splits", el, "Click again to lock test permanently", async () => {
          await triggerLockSplits();
        });
        break;
      }
      case "delete-video": {
        const vid = el.dataset.videoId;
        if (!vid || (!isStepTakenOver("videos") && !state.trDatasetEditMode)) break;
        confirmTwoStep(`delvid:${vid}`, el, "Confirm delete?", async () => {
          try {
            await api(`/api/videos/${encodeURIComponent(vid)}`, { method: "DELETE" });
            showToast("Video removed from training dataset.", "ok");
            await refreshIndex();
            fetchPipelineStatus();
            fetchAgentLog();
          } catch (err) {
            setStepFeedback("videos", `Could not delete clip: ${err.message}`, "error");
          }
        });
        break;
      }
      case "generate-reps": {
        const scope = $("wsRepVideoScope")?.value || "";
        const kf = $("wsRepKeyframes")?.value || "9";
        const ow = Boolean($("wsRepOverwrite")?.checked);
        await triggerGenerateReps({ videoId: scope || null, keyframes: kf, overwrite: ow });
        break;
      }
      case "filter-rep-gallery": {
        state.repGalleryFilter = el.dataset.filter || "all";
        renderTheater();
        break;
      }
      case "open-rep": {
        const rid = el.dataset.repId;
        if (!rid) break;
        state.theaterRepId = rid;
        state.selectedRepKey = `rep:${rid}`;
        state.labelStatusFilter = "all";
        state.labelFollowLive = false;
        state.followLiveStage = false;
        state.selectedStationId = "labels";
        renderFlowBoard();
        renderTheater();
        break;
      }
      case "review-disputed": {
        state.labelStatusFilter = "disputed";
        state.labelFollowLive = false;
        state.selectedRepKey = null;
        renderFlowBoard();
        renderTheater();
        requestAnimationFrame(() => {
          $("repDetailContent")?.scrollIntoView({ block: "nearest", behavior: prefersReducedMotion() ? "auto" : "smooth" });
        });
        break;
      }
      case "filter-all-labels": {
        state.labelStatusFilter = "all";
        renderLabelBrowser();
        break;
      }
      case "toggle-autolabel": {
        state.step6AutolabelOpen = !state.step6AutolabelOpen;
        renderTheater();
        break;
      }
      case "open-calibration": {
        setCalibrationDrawerOpen(true);
        renderTheater();
        break;
      }
      case "open-manual-labeler": {
        setStepTakeover("labels", true);
        state.step6ManualClipOpen = true;
        state.followLiveStage = false;
        state.selectedStationId = "labels";
        syncStep6ManualView();
        renderFlowBoard();
        renderTheater();
        break;
      }
      case "toggle-manual-labeler": {
        if (!isStepTakenOver("labels")) setStepTakeover("labels", true);
        state.step6ManualClipOpen = !state.step6ManualClipOpen;
        syncStep6ManualView();
        renderTheater();
        break;
      }
      case "train-model": {
        const ep = $("wsTrainEpochs")?.value || state.settings?.default_train_epochs || 12;
        const force = Boolean($("wsTrainForcePromote")?.checked);
        await triggerTrainModel({ epochs: ep, forcePromote: force });
        break;
      }
      case "refresh-benchmark": {
        await Promise.all([refreshBenchmark(), refreshRuns()]);
        showToast("Benchmark scores and run history refreshed.", "ok");
        break;
      }
      case "promote-run": {
        const rid = el.dataset.runId;
        if (rid) await promoteTrainingRun(rid);
        break;
      }
      case "delete-run": {
        const rid = el.dataset.runId;
        if (!rid || (!isStepTakenOver("trained") && !state.trModelsEditMode)) break;
        confirmTwoStep(`delrun:${rid}`, el, "Confirm delete?", async () => {
          try {
            await api(`/api/runs/${encodeURIComponent(rid)}`, { method: "DELETE" });
            showToast(`Deleted run snapshot ${rid}.`, "ok");
            await refreshRuns();
            fetchPipelineStatus();
          } catch (err) {
            setStepFeedback("trained", `Could not delete run: ${err.message}`, "error");
          }
        });
        break;
      }
      case "verify-bundle":
        await runStep8Verify();
        break;
      case "load-bundle":
        await runStep8Load();
        break;
      case "goto-tr-tab": {
        const tab = el.dataset.trTabTarget || "overview";
        const panel = el.dataset.trPanelTarget;
        setTrainingSubTab(tab, panel !== undefined ? { panel: panel || null } : {});
        break;
      }
      case "toggle-ds-panel": {
        const p = el.dataset.panel || null;
        state.trDatasetPanel = state.trDatasetPanel === p ? null : p;
        renderTrainingWorkspace();
        break;
      }
      case "close-ds-panel": {
        state.trDatasetPanel = null;
        renderTrainingWorkspace();
        break;
      }
      case "toggle-ds-edit": {
        state.trDatasetEditMode = !state.trDatasetEditMode;
        renderTrainingWorkspace();
        break;
      }
      case "run-smart-prep": {
        const videos = state.index?.videos || [];
        const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
        const sh = state.pipelineStatus?.split_health;
        const recs = sh?.summary?.recordings_per_split || {};
        const splitOk = Boolean(sh?.ok) && Number(recs.train || 0) > 0 && Number(recs.test || 0) > 0;
        if (withDots < videos.length) {
          await triggerExtractDots(null, { skipExisting: true });
        } else if (!splitOk) {
          await triggerAutoSplit({ trainRatio: state.settings?.split_train_ratio, valRatio: state.settings?.split_val_ratio, seed: state.settings?.split_seed });
        } else {
          await triggerGenerateReps({ videoId: null, keyframes: 9, overwrite: false });
        }
        break;
      }
      case "toggle-review-handoff": {
        state.trReviewHandoffOpen = !state.trReviewHandoffOpen;
        renderTrainingWorkspace();
        break;
      }
      case "toggle-models-options": {
        state.trModelsOptionsOpen = !state.trModelsOptionsOpen;
        renderTrainingWorkspace();
        break;
      }
      case "toggle-models-edit": {
        state.trModelsEditMode = !state.trModelsEditMode;
        renderTrainingWorkspace();
        break;
      }
      case "open-testing": {
        if (!state.bundleLoaded) break;
        const eng = $("testEngine");
        if (eng) eng.value = "onnx";
        const tag = $("activeEngineTag");
        if (tag) tag.textContent = engineTagLabel("onnx");
        syncBundleUI();
        setActiveTab("testing");
        break;
      }
      default:
        break;
    }
  }

  async function handleWorkspaceSubmit(form) {
    const id = form.id;
    if (id === "wsSplitOptionsForm") {
      const tr = $("wsSplitTrainRatio")?.value ?? state.settings?.split_train_ratio;
      const vr = $("wsSplitValRatio")?.value ?? state.settings?.split_val_ratio;
      const seed = $("wsSplitSeed")?.value ?? state.settings?.split_seed;
      if (Number(tr) + Number(vr) > 1.0001) {
        setStepFeedback("splits", "Train share + Val share must be at most 1.0 (the remainder goes to Test).", "error");
        return;
      }
      await triggerAutoSplit({ trainRatio: tr, valRatio: vr, seed });
      return;
    }
    if (id === "wsRepOptionsForm") {
      const scope = $("wsRepVideoScope")?.value || "";
      const kf = $("wsRepKeyframes")?.value || "9";
      const ow = Boolean($("wsRepOverwrite")?.checked);
      await triggerGenerateReps({ videoId: scope || null, keyframes: kf, overwrite: ow });
      return;
    }
    if (id === "wsTrainOptionsForm") {
      const ep = $("wsTrainEpochs")?.value || state.settings?.default_train_epochs || 12;
      const force = Boolean($("wsTrainForcePromote")?.checked);
      await triggerTrainModel({ epochs: ep, forcePromote: force });
      return;
    }
    if (id === "wsVideoUploadForm" || id === "wsVideoPathForm") {
      if (state.importSubmitting) return;
      const person = $("wsImpPerson")?.value.trim() || "";
      const exercise = $("wsImpExercise")?.value || "squat";
      const cam = $("wsImpCamera")?.value || "";
      const licence = $("wsImpLicence")?.value.trim() || "";
      const dataset = $("wsImpDataset")?.value.trim() || "";
      const commOk = Boolean($("wsImpComm")?.checked);
      if (!person) {
        setStepFeedback("videos", "Enter a Person ID (for example person_01) before importing.", "error");
        $("wsImpPerson")?.focus();
        return;
      }

      state.importSubmitting = true;
      const btn = $("wsImportSubmitBtn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = id === "wsVideoUploadForm" ? "Uploading…" : "Importing…";
      }
      try {
        if (id === "wsVideoUploadForm") {
          const file = $("wsUploadFile")?.files?.[0];
          if (!file) throw new Error("Choose a video file first");
          await uploadLocalVideoFile(file, person, exercise, {
            camera_view: cam || undefined,
            licence: licence || undefined,
            dataset: dataset || undefined,
            commercial_ok: licence ? commOk : undefined,
          });
        } else {
          const path = $("wsImpPath")?.value.trim() || "";
          if (!path) throw new Error("Enter a local video path");
          const body = {
            path,
            person_id: person,
            exercise_id: exercise,
            is_reference: false,
          };
          if (cam) body.camera_view = cam;
          if (licence) {
            body.licence = licence;
            body.commercial_ok = commOk;
          }
          if (dataset) body.dataset = dataset;
          await api("/api/videos/import", { method: "POST", body: JSON.stringify(body) });
        }
        state.lastImportPerson = person;
        state.lastImportExercise = exercise;
        state.lastImportLicence = licence;
        state.step2ImportOpen = false;
        setStepFeedback("videos", `Imported clip for ${person} (${formatExercise(exercise)}). Import more clips or move on to Step 3 · Body Dots.`, "ok");
        await refreshIndex();
        fetchPipelineStatus();
        fetchAgentLog();
      } catch (err) {
        const msg = `${err.message}${id === "wsVideoPathForm" ? " — check that the file path exists and ffmpeg can read it." : ""}`;
        setStepFeedback("videos", msg, "error");
      } finally {
        state.importSubmitting = false;
        if (btn && document.body.contains(btn)) {
          btn.disabled = false;
          btn.textContent = id === "wsVideoUploadForm" ? "Upload Video" : "Import Video Path";
        }
      }
      return;
    }

    if (id === "wsRegisterModelForm") {
      const model_id = $("reg_ws_model_id")?.value.trim() || "";
      const name = $("reg_ws_name")?.value.trim() || "";
      const local_path = $("reg_ws_path")?.value.trim() || "";
      const skeleton_id = $("reg_ws_skel")?.value || "coco17";
      const licence = $("reg_ws_licence")?.value.trim() || "";
      const commercial_ok = Boolean($("reg_ws_comm")?.checked);
      try {
        await api("/api/models/register", {
          method: "POST",
          body: JSON.stringify({ model_id, name, local_path, skeleton_id, licence, commercial_ok }),
        });
        setStepFeedback("seeing_model", `Registered ${name || model_id} with a verified SHA-256 checksum. Use it above or switch in the list.`, "ok");
        await refreshIndex();
        fetchPipelineStatus();
      } catch (err) {
        setStepFeedback("seeing_model", `Registration failed: ${err.message}`, "error");
      }
      return;
    }

    if (id === "wsAutolabelForm") {
      const provider = $("wsAlProvider")?.value || "gemini";
      const model = $("wsAlModel")?.value.trim() || "";
      const api_key_env = $("wsAlKeyEnv")?.value.trim() || "";
      const max_tasks = Math.max(1, Number($("wsAlMaxTasks")?.value || 50));
      const exercise_id = $("wsAlExercise")?.value || "";
      if (!model || !api_key_env) {
        setStepFeedback("labels", "Model name and API key environment variable are both required for batch auto-label.", "error");
        return;
      }
      try {
        const body = { provider, model, api_key_env, max_tasks };
        if (exercise_id) body.exercise_id = exercise_id;
        const res = await api("/api/jobs/autolabel", { method: "POST", body: JSON.stringify(body) });
        watchJob(res.job_id, "autolabel", "labels");
        state.step6AutolabelOpen = false;
        setStepFeedback("labels", `Batch auto-label started (${provider}, model ${model}). Watch live votes stream into the queue below.`, "info");
        fetchPipelineStatus();
        fetchAgentLog();
      } catch (err) {
        setStepFeedback("labels", `Could not start batch auto-label: ${err.message}`, "error");
      }
    }
  }

  async function handleVideoFieldChange(input) {
    const vid = input.dataset.videoId;
    const field = input.dataset.videoField;
    if (!vid || !field) return;
    let value;
    if (input.type === "checkbox") value = Boolean(input.checked);
    else value = String(input.value || "").trim();
    if (field === "person_id" && !value) {
      showToast("Person ID cannot be empty.", "error");
      await refreshIndex();
      return;
    }
    try {
      await api(`/api/videos/${encodeURIComponent(vid)}`, {
        method: "PATCH",
        body: JSON.stringify({ [field]: value }),
      });
      showToast("Clip details saved.", "ok");
      await refreshIndex();
      fetchPipelineStatus();
    } catch (err) {
      const targetStep = getTheaterStationId() === "splits" ? "splits" : "videos";
      setStepFeedback(targetStep, `Could not update clip: ${err.message}`, "error");
      await refreshIndex();
    }
  }

  let workspaceDelegationBound = false;
  function setupWorkspaceDelegation() {
    if (workspaceDelegationBound) return;
    const root = $("panel-training");
    if (!root) return;
    workspaceDelegationBound = true;

    root.addEventListener("click", (e) => {
      const tabBtn = e.target.closest("#trainingTabBar [data-tr-tab]");
      if (tabBtn && root.contains(tabBtn)) {
        e.preventDefault();
        setTrainingSubTab(tabBtn.dataset.trTab);
        return;
      }
      const stageCard = e.target.closest("[data-tr-stage-tab]");
      if (stageCard && root.contains(stageCard)) {
        e.preventDefault();
        setTrainingSubTab(stageCard.dataset.trStageTab, { panel: stageCard.dataset.trStagePanel || null });
        return;
      }
      const presetBtn = e.target.closest("#trPromptPresets [data-tr-preset]");
      if (presetBtn && root.contains(presetBtn)) {
        e.preventDefault();
        state.trPromptPreset = presetBtn.dataset.trPreset;
        renderTrainingWorkspace();
        return;
      }
      if (e.target.closest("#btnTrCopyPrompt")) {
        e.preventDefault();
        copyTextToClipboard($("trPromptText")?.textContent || buildFullPipelinePrompt(), "Agent prompt copied — paste it into your AI chat.");
        return;
      }
      if (e.target.closest("#btnTrToggleChecks")) {
        e.preventDefault();
        state.trChecksExpanded = !state.trChecksExpanded;
        renderTrainingWorkspace();
        return;
      }
      if (e.target.closest("#trAgentStatusBtn")) {
        e.preventDefault();
        if (!state.showTechDetails) {
          state.showTechDetails = true;
          applyTechDetailsToggle();
        }
        return;
      }
      const actionEl = e.target.closest("[data-ws-action]");
      if (actionEl && root.contains(actionEl)) {
        e.preventDefault();
        handleWorkspaceAction(actionEl, e);
        return;
      }
      if (e.target.closest("input, select, textarea, button, a, label")) return;
      const rowEl = e.target.closest("[data-ws-select-video]");
      if (rowEl && root.contains(rowEl)) {
        const vid = rowEl.dataset.wsSelectVideo;
        const kind = rowEl.dataset.wsSelectKind;
        if (!vid) return;
        if (kind === "dots") {
          state.selectedDotsVideoId = vid;
        } else {
          state.selectedStageVideoId = vid;
        }
        renderTheater();
      }
    });

    root.addEventListener("submit", (e) => {
      if (e.target && e.target.id) {
        e.preventDefault();
        handleWorkspaceSubmit(e.target);
      }
    });

    root.addEventListener("change", (e) => {
      const el = e.target;
      if (!el) return;
      if (el.dataset && el.dataset.videoField) {
        handleVideoFieldChange(el);
        return;
      }
      if (el.id === "trDsExFilter") {
        state.trDatasetExerciseFilter = el.value || "all";
        renderTrainingWorkspace();
        return;
      }
      if (el.id === "trDsSpFilter") {
        state.trDatasetSplitFilter = el.value || "all";
        renderTrainingWorkspace();
        return;
      }
      if (el.id === "wsTakeoverModelSelect") {
        activateSeeingModel(el.value);
      } else if (el.id === "wsDotsOverlayChk") {
        updateDotsPreviewOverlay();
      } else if (el.id === "wsAlProvider") {
        const modelInput = $("wsAlModel");
        if (modelInput) {
          if (el.value === "gemini") {
            modelInput.value = "gemini-2.5-flash";
            modelInput.placeholder = "gemini-2.5-flash";
          } else {
            modelInput.value = "";
            modelInput.placeholder = "gpt-4o-mini (or your endpoint's model)";
          }
        }
      }
    });

    // Catch broken image loads in capture phase without noisy broken-image icons.
    root.addEventListener("error", (e) => {
      if (e.target && e.target.tagName === "IMG") {
        e.target.style.opacity = "0";
      }
    }, true);

    root.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target && e.target.tagName === "INPUT" && (e.target.type === "number" || e.target.type === "text")) {
        const optForm = e.target.closest("form#wsSplitOptionsForm, form#wsRepOptionsForm, form#wsTrainOptionsForm");
        if (optForm) {
          e.preventDefault();
          handleWorkspaceSubmit(optForm);
          return;
        }
      }
      if ((e.key === "Enter" || e.key === " ") && e.target && e.target.dataset && e.target.dataset.wsSelectKind === "dots") {
        e.preventDefault();
        state.selectedDotsVideoId = e.target.dataset.wsSelectVideo;
        renderTheater();
      }
    });
  }

  setupWorkspaceDelegation();

  $("pipelineSpine")?.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const btns = [...document.querySelectorAll("#pipelineSpine .spine-btn")];
    const idx = btns.indexOf(document.activeElement);
    if (idx === -1) return;
    e.preventDefault();
    const nextIdx = (idx + (e.key === "ArrowDown" ? 1 : -1) + btns.length) % btns.length;
    btns[nextIdx].focus();
    btns[nextIdx].click();
  });

  $("wsTakeoverPill")?.addEventListener("click", () => {
    state.stepTakeover = {};
    applyTrainingManualLock();
  });
  $("btnCopyPipelinePrompt")?.addEventListener("click", () => {
    copyTextToClipboard(buildFullPipelinePrompt(), "Full pipeline prompt copied — paste into your AI agent.");
  });
  $("btnConnectAgentSettings")?.addEventListener("click", () => {
    setActiveTab("settings");
    selectSettingsTab("pref-env");
  });
  $("btnCopyNextCommand")?.addEventListener("click", () => {
    const cmd = $("pipelineNextCommand")?.textContent || "";
    copyTextToClipboard(cmd, "Next CLI command copied.");
  });
  async function loadAgentGuideTopic() {
    const pre = $("agentGuidePre");
    const topic = $("agentGuideTopicSelect")?.value || "overview";
    if (!pre) return;
    pre.textContent = "Loading guide…";
    try {
      const data = await api(`/api/guide/${encodeURIComponent(topic)}`);
      pre.textContent = data?.markdown || "No guide content returned.";
    } catch (err) {
      pre.textContent = `Could not load guide: ${err.message}`;
    }
  }
  $("agentGuideDetails")?.addEventListener("toggle", (e) => {
    if (e.target.open) loadAgentGuideTopic();
  });
  $("agentGuideTopicSelect")?.addEventListener("change", () => {
    if ($("agentGuideDetails")?.open) loadAgentGuideTopic();
  });
  $("btnCopyAgentGuide")?.addEventListener("click", () => {
    const text = $("agentGuidePre")?.textContent || "";
    copyTextToClipboard(text, "Manual text copied.");
  });
  $("btnRunCalibration")?.addEventListener("click", runCalibrationFromDrawer);

  // Update label prompt button label handling: guide band uses data-ws-action="copy-label-prompt" (handled above).

  // ---------- Real-Time Activity Stream, Job Auto-Attach & In-Place Indicators ----------
  const STEP_WORKING_TTL_MS = 8000;
  const REP_FLASH_TTL_MS = 2200;
  const JUST_DONE_TTL_MS = 1100;

  const AGENT_STEP_TO_MANUAL_STEP = {
    seeing_model: 1,
    videos: 2,
    dots: 3,
    splits: 4,
    reps: 4,
    labels: 4,
    trained: 5,
    bundle: 5,
  };

  function jobKindToStepId(kind) {
    switch (kind) {
      case "download_model": return "seeing_model";
      case "extract_dots": return "dots";
      case "reps": return "reps";
      case "autolabel": return "labels";
      case "train_benchmark": return "trained";
      default: return null;
    }
  }

  function isTerminalJobStatus(status) {
    return status === "succeeded" || status === "failed" || status === "cancelled";
  }

  function getRunningJobs() {
    return Object.values(state.activeJobs).filter((j) => j && !isTerminalJobStatus(j.status));
  }

  function hasRunningJob() {
    return getRunningJobs().length > 0;
  }

  function getRunningJobForStep(stepId) {
    return getRunningJobs().find((j) => j.step_id === stepId) || null;
  }

  function pruneLiveExpiries() {
    const now = Date.now();
    let changed = false;
    for (const [stepId, rec] of Object.entries(state.recentStepActivity)) {
      if (!rec || rec.expires_at_ms <= now) {
        delete state.recentStepActivity[stepId];
        changed = true;
      }
    }
    for (const [stepId, exp] of Object.entries(state.justDoneSteps)) {
      if (exp <= now) {
        delete state.justDoneSteps[stepId];
        changed = true;
      }
    }
    for (const [repId, exp] of Object.entries(state.recentlyUpdatedReps)) {
      if (exp <= now) {
        delete state.recentlyUpdatedReps[repId];
        changed = true;
      }
    }
    return changed;
  }

  function scheduleLiveExpirySweep() {
    if (state.liveExpiryTimer) {
      clearTimeout(state.liveExpiryTimer);
      state.liveExpiryTimer = null;
    }
    const now = Date.now();
    let nextAt = Infinity;
    for (const rec of Object.values(state.recentStepActivity)) {
      if (rec && rec.expires_at_ms > now && rec.expires_at_ms < nextAt) nextAt = rec.expires_at_ms;
    }
    for (const exp of Object.values(state.justDoneSteps)) {
      if (exp > now && exp < nextAt) nextAt = exp;
    }
    for (const exp of Object.values(state.recentlyUpdatedReps)) {
      if (exp > now && exp < nextAt) nextAt = exp;
    }
    if (Number.isFinite(nextAt)) {
      state.liveExpiryTimer = setTimeout(() => {
        state.liveExpiryTimer = null;
        if (pruneLiveExpiries()) {
          renderPipelineStatus();
          syncLiveIndicators();
          updateRepBrowserLiveStates();
        }
        scheduleLiveExpirySweep();
      }, Math.max(80, nextAt - now + 30));
    }
  }

  function scheduleRefresh(key, fn, delayMs = 250) {
    if (state.refreshDebounceTimers[key]) clearTimeout(state.refreshDebounceTimers[key]);
    state.refreshDebounceTimers[key] = setTimeout(() => {
      delete state.refreshDebounceTimers[key];
      fn();
    }, delayMs);
  }

  function syncAgentFeedConnectionPill(statusText, dotClass) {
    const dot = $("agentFeedLiveDot");
    const txt = $("agentFeedLiveText");
    if (dot) dot.className = `status-dot ${dotClass}`;
    if (txt) txt.textContent = statusText;
  }

  function syncLiveIndicators() {
    pruneLiveExpiries();
    const runningJobs = getRunningJobs();
    const activeStepIds = new Set();
    for (const j of runningJobs) {
      if (j.step_id) activeStepIds.add(j.step_id);
    }
    for (const stepId of Object.keys(state.recentStepActivity)) {
      activeStepIds.add(stepId);
    }
    const activeLeaseCount = Object.keys(state.activeLeasesByRep).length;
    const labelingActive = activeStepIds.has("labels") || activeLeaseCount > 0;
    const trainingActive = activeStepIds.size > 0 || labelingActive;

    const trainDot = $("sidebarTrainingLiveDot");
    if (trainDot) trainDot.classList.toggle("hidden", !trainingActive);
    const labelDot = $("sidebarLabelLiveDot");
    if (labelDot) labelDot.classList.toggle("hidden", !labelingActive);

    const activeManualSteps = new Set();
    for (const sid of activeStepIds) {
      const n = AGENT_STEP_TO_MANUAL_STEP[sid];
      if (n) activeManualSteps.add(n);
    }
    for (let n = 1; n <= 5; n++) {
      const item = document.querySelector(`.stepper-item[data-jump-step="${n}"]`);
      if (item) item.classList.toggle("is-working", activeManualSteps.has(n));
    }

    const leasedStat = $("qsLeasedStat");
    if (leasedStat) leasedStat.classList.toggle("is-active", activeLeaseCount > 0);
  }

  function renderJobDock() {
    const panel = $("dockJobLogPanel");
    const badge = $("jobStatusBadge");
    const bar = $("jobProgress");
    const logEl = $("jobLogs");
    const cancelBtn = $("btnCancelJob");
    const logsBtn = $("btnActivityToggleLogs");
    const sumEl = $("jobSummaryLine");
    const job = state.watchedJobId ? state.activeJobs[state.watchedJobId] : null;
    if (!job) {
      if (panel) panel.classList.add("is-idle");
      if (cancelBtn) cancelBtn.classList.add("hidden");
      if (logsBtn) logsBtn.classList.add("hidden");
      if (logEl) logEl.classList.add("hidden");
      if (sumEl) sumEl.textContent = "No background job running.";
      return;
    }

    const isRunning = !isTerminalJobStatus(job.status);
    const isFailed = job.status === "failed";
    const hasLogs = Array.isArray(job.logs) && job.logs.length > 0;
    if (panel) panel.classList.toggle("is-idle", !isRunning && !isFailed);

    if (sumEl) {
      const pct = Math.round(Math.max(0, Math.min(1, Number(job.progress) || 0)) * 100);
      const label = (job.kind || "job").replaceAll("_", " ");
      if (isRunning) {
        sumEl.textContent = `${label} — ${pct}%`;
      } else if (job.status === "succeeded") {
        sumEl.textContent = `Last job finished: ${label}.`;
      } else if (job.status === "cancelled") {
        sumEl.textContent = `Last job cancelled: ${label}.`;
      } else {
        sumEl.textContent = `Last job failed: ${label}. Click Logs to inspect details.`;
      }
    }
    if (badge) {
      if (isRunning) {
        badge.className = "badge working";
        badge.innerHTML = `<span class="mini-spinner" aria-hidden="true"></span>${job.status === "queued" ? "Queued" : "Running"}`;
      } else if (job.status === "succeeded") {
        badge.className = "badge ok";
        badge.textContent = "Succeeded";
      } else if (job.status === "cancelled") {
        badge.className = "badge neutral";
        badge.textContent = "Cancelled";
      } else {
        badge.className = "badge error";
        badge.textContent = "Failed";
      }
    }
    if (bar) {
      const pct = isRunning ? Math.max(0.05, Math.min(1, Number(job.progress) || 0)) : Number(job.progress) || 1;
      bar.style.transform = `scaleX(${Math.max(0, Math.min(1, pct))})`;
    }
    if (logsBtn) {
      logsBtn.classList.toggle("hidden", !hasLogs);
      logsBtn.setAttribute("aria-pressed", String(state.activityShowLogs));
      logsBtn.textContent = state.activityShowLogs ? "Hide Logs" : "Logs";
    }
    if (logEl) {
      logEl.classList.toggle("hidden", !(hasLogs && state.activityShowLogs));
      const text = hasLogs ? `${job.logs.join("\n")}\n` : "";
      const wasAtBottom = logEl.scrollHeight - logEl.scrollTop - logEl.clientHeight < 48;
      if (text) {
        logEl.textContent = text;
        if (wasAtBottom || isRunning) logEl.scrollTop = logEl.scrollHeight;
      }
    }
    if (cancelBtn) {
      if (isRunning) {
        cancelBtn.classList.remove("hidden");
        const canCancel = Boolean(job.startedByUi || (job.step_id && isStepTakenOver(job.step_id)) || state.activeTab === "training");
        cancelBtn.disabled = !canCancel;
        cancelBtn.title = canCancel
          ? `Cancel running job ${job.job_id}`
          : MANAGED_LOCK_TOOLTIP;
      } else {
        cancelBtn.classList.add("hidden");
      }
    }
  }

  function applyJobSnapshot(jobsList) {
    const prevUiFlags = {};
    for (const [id, j] of Object.entries(state.activeJobs)) {
      if (j?.startedByUi) prevUiFlags[id] = true;
    }
    state.activeJobs = {};
    for (const j of Array.isArray(jobsList) ? jobsList : []) {
      if (!j?.job_id) continue;
      state.activeJobs[j.job_id] = {
        job_id: j.job_id,
        kind: j.kind || "",
        step_id: j.step_id || jobKindToStepId(j.kind),
        status: j.status || "queued",
        progress: Number(j.progress) || 0,
        logs: Array.isArray(j.logs) ? j.logs.slice(-200) : [],
        error: j.error || null,
        created_at_ms: j.created_at_ms || 0,
        startedByUi: Boolean(prevUiFlags[j.job_id]),
      };
    }
    const running = getRunningJobs().sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0));
    if (running.length > 0) {
      state.watchedJobId = running[0].job_id;
    } else if (!state.watchedJobId || !state.activeJobs[state.watchedJobId]) {
      const all = Object.values(state.activeJobs).sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0));
      state.watchedJobId = all[0]?.job_id || null;
    }
    setJobButtonsDisabled(running.length > 0);
    renderJobDock();
    renderPipelineStatus();
  }

  function applyJobEvent(msg) {
    const evt = msg?.event;
    if (!evt?.job_id) return;
    const prev = state.activeJobs[evt.job_id];
    const wasRunning = prev ? !isTerminalJobStatus(prev.status) : true;
    const kind = msg.kind || prev?.kind || "";
    const stepId = msg.step_id || prev?.step_id || jobKindToStepId(kind);
    const logs = prev?.logs ? prev.logs.slice(-199) : [];
    if (evt.line) logs.push(evt.line);

    state.activeJobs[evt.job_id] = {
      job_id: evt.job_id,
      kind,
      step_id: stepId,
      status: evt.status || "running",
      progress: Number(evt.progress) || 0,
      logs,
      error: prev?.error || null,
      created_at_ms: prev?.created_at_ms || evt.timestamp_ms || Date.now(),
      startedByUi: Boolean(prev?.startedByUi),
    };

    const isNowTerminal = isTerminalJobStatus(evt.status);
    if (!isNowTerminal) {
      state.watchedJobId = evt.job_id;
    } else if (!state.watchedJobId) {
      state.watchedJobId = evt.job_id;
    }

    setJobButtonsDisabled(hasRunningJob());
    renderJobDock();
    renderPipelineStatus();
    syncLiveIndicators();

    if (kind === "update_install" || state.activeUpdateJobId === evt.job_id) {
      renderUpdateProgress(evt.progress, evt.line || "Updating…", !isNowTerminal);
      if (isNowTerminal && wasRunning) {
        state.activeUpdateJobId = null;
        api(`/api/jobs/${encodeURIComponent(evt.job_id)}`)
          .then((job) => {
            if (job.status === "succeeded") {
              const step = job.stats?.next_step || "Update finished.";
              showInlineBanner("updateActionBanner", step, "ok");
              showToast(step, "ok");
            } else {
              const msg = job.error || "Update failed.";
              showInlineBanner("updateActionBanner", `Update failed: ${msg}`, "error");
              showToast(`Update failed: ${msg}`, "error");
            }
            loadUpdateStatus(false);
          })
          .catch(() => {});
      }
    }

    if (isNowTerminal && wasRunning) {
      const ok = evt.status === "succeeded";
      const label = kind ? kind.replaceAll("_", " ") : "Background job";
      showToast(
        ok
          ? `${label} completed.`
          : evt.status === "cancelled"
            ? `${label} cancelled.`
            : `${label} failed — check Job Log.`,
        ok ? "ok" : evt.status === "cancelled" ? "info" : "error"
      );
      if (kind === "extract_dots") {
        state.dotsPreview = { videoId: null, table: null, summary: null };
      }
      if (kind === "extract_dots" || kind === "reps") {
        delete state.stepFeedback[kind === "extract_dots" ? "dots" : "reps"];
        renderStepFeedbackBanner();
      } else if (kind === "train_benchmark" && ok) {
        setStepFeedback("trained", "Training run finished — compare benchmark scores and run history below.", "ok");
      } else if (!ok && (kind === "extract_dots" || kind === "reps" || kind === "train_benchmark" || kind === "autolabel")) {
        const stepForKind = jobKindToStepId(kind);
        const lastLog = (state.activeJobs[evt.job_id]?.logs || []).slice(-1)[0] || "Job failed — open Activity for full logs.";
        if (stepForKind) setStepFeedback(stepForKind, `${label} failed: ${lastLog}`, "error");
      }
      scheduleRefresh("index", refreshIndex, 150);
      scheduleRefresh("pipeline", fetchPipelineStatus, 180);
      scheduleRefresh("health", refreshHealth, 250);
      if (kind === "train_benchmark") {
        scheduleRefresh("benchmark", refreshBenchmark, 250);
        scheduleRefresh("runs", refreshRuns, 260);
      }
      if (kind === "reps" || kind === "autolabel") {
        scheduleRefresh("labelSummary", refreshLabelQueueSummary, 200);
        scheduleRefresh("labelBrowser", refreshRepBrowserData, 260);
      }
      if (state.testingAutoPlayAfterJob && state.testingAutoPlayAfterJob.jobId === evt.job_id) {
        const pending = state.testingAutoPlayAfterJob;
        state.testingAutoPlayAfterJob = null;
        if (ok) {
          refreshIndex().then(() => {
            const sel = $("sourceSelect");
            if (sel && pending.sourceValue) sel.value = pending.sourceValue;
            syncTestingExerciseForSelectedVideo();
            if (state.activeTab === "testing") {
              if ($("testEngine").value === "onnx" && !state.bundleLoaded) {
                $("stageLoading")?.classList.add("hidden");
                $("stageIdle")?.classList.remove("hidden");
                showInlineBanner(
                  "stageError",
                  "Body dots are ready! Click Try Angle Rules Now to test this clip immediately, or train an ONNX model in Training.",
                  "info"
                );
              } else {
                startTestingSession();
              }
            }
          });
        } else {
          $("stageLoading")?.classList.add("hidden");
          $("stageIdle")?.classList.remove("hidden");
          showInlineBanner("stageError", "Body-dot extraction failed. Check Activity › Logs for details.", "error");
        }
      }
    }
  }

  function applyLeasesSnapshot(leasesList) {
    const next = {};
    for (const l of Array.isArray(leasesList) ? leasesList : []) {
      if (l?.rep_id) next[l.rep_id] = l;
    }
    state.activeLeasesByRep = next;
    const firstLease = Object.values(next)[0];
    if (firstLease && state.followLiveStage) {
      state.theaterRepId = firstLease.rep_id;
    }
    if (firstLease && state.labelFollowLive) {
      state.selectedRepKey = `rep:${firstLease.rep_id}`;
    }
    if (firstLease && !findRepCard(firstLease.rep_id)) {
      scheduleRefresh("labelSummary", refreshLabelQueueSummary, 80);
      scheduleRefresh("labelBrowser", refreshRepBrowserData, 80);
    }
    const qsLeased = $("qsLeased");
    if (qsLeased) qsLeased.textContent = String(Object.keys(next).length);
    syncLiveIndicators();
    updateRepBrowserLiveStates();
    renderHeroStatus();
    renderFlowBoard();
    renderTheater();
    renderLabelingHero();
    if (firstLease && state.labelFollowLive && state.activeTab === "training") {
      renderLabelBrowser();
    }
  }

  function applyLiveActivity(entry) {
    if (!entry) return;
    const now = Date.now();
    // Keep newest 50 entries; avoid duplicate line if fetchAgentLog already returned the exact same record.
    const dup = state.agentLogEntries.some(
      (e) =>
        e &&
        e.ts_ms === entry.ts_ms &&
        e.actor === entry.actor &&
        e.method === entry.method &&
        e.path === entry.path
    );
    if (!dup) {
      state.agentLogEntries.push(entry);
      if (state.agentLogEntries.length > 50) {
        state.agentLogEntries = state.agentLogEntries.slice(-50);
      }
      renderAgentLog(true);
      const updated = $("agentLogUpdated");
      if (updated) updated.textContent = formatClockTime(now);
    }

    if (entry.step_id) {
      const act = entry.actor || "agent";
      // Move this actor's live focus cleanly to its latest step instead of duplicating pills.
      for (const [sid, rec] of Object.entries(state.recentStepActivity)) {
        if (sid !== entry.step_id && rec?.actor === act) {
          delete state.recentStepActivity[sid];
        }
      }
      state.recentStepActivity[entry.step_id] = {
        ts_ms: entry.ts_ms || now,
        expires_at_ms: now + STEP_WORKING_TTL_MS,
        summary: entry.summary || `${entry.method} ${entry.path}`,
        actor: act,
      };
      renderPipelineStatus();
    }
    if (entry.rep_id) {
      state.recentlyUpdatedReps[entry.rep_id] = now + REP_FLASH_TTL_MS;
      if (state.followLiveStage) state.theaterRepId = entry.rep_id;
      updateRepBrowserLiveStates();
    }
    syncLiveIndicators();
    scheduleLiveExpirySweep();

    if (!entry.is_read) {
      scheduleRefresh("pipeline", fetchPipelineStatus, 250);
      if (entry.step_id === "seeing_model" || entry.step_id === "videos" || entry.step_id === "splits" || entry.step_id === "bundle") {
        scheduleRefresh("index", refreshIndex, 300);
      }
      if (entry.step_id === "bundle" || entry.step_id === "trained") {
        scheduleRefresh("health", refreshHealth, 300);
        scheduleRefresh("runs", refreshRuns, 320);
        scheduleRefresh("benchmark", refreshBenchmark, 340);
      }
      if (entry.step_id === "labels" || entry.step_id === "reps") {
        scheduleRefresh("labelSummary", refreshLabelQueueSummary, 250);
        scheduleRefresh("labelBrowser", () => {
          const active = document.activeElement;
          const typingInDetail = Boolean(active && active.closest && active.closest("#repDetailContent"));
          if (!typingInDetail && !state.resolvingLabel) {
            refreshRepBrowserData();
          }
        }, 320);
        if (entry.path?.includes("calibrate") || entry.path?.includes("gold")) {
          scheduleRefresh("calibration", refreshCalibration, 350);
        }
      }
    }
  }

  function updateRepBrowserLiveStates() {
    pruneLiveExpiries();
    const listEl = $("repBrowserList");
    if (!listEl) return;
    listEl.querySelectorAll(".rep-film-card[data-rep-id], .rep-browser-item[data-rep-id]").forEach((btn) => {
      const repId = btn.dataset.repId;
      const lease = repId ? state.activeLeasesByRep[repId] : null;
      const flashing = repId ? Boolean(state.recentlyUpdatedReps[repId]) : false;
      btn.classList.toggle("is-leased", Boolean(lease));
      btn.classList.toggle("is-just-updated", flashing);
      const existingTag = btn.querySelector(".rep-review-tag");
      if (lease) {
        const label = lease.model ? `Agent reviewing · ${lease.model}` : "Agent reviewing";
        if (existingTag) {
          existingTag.title = `${lease.actor || "agent"} (${lease.model || "reviewer"})`;
          const textNode = existingTag.querySelector(".rep-review-tag-text");
          if (textNode) textNode.textContent = label;
        } else {
          const tag = document.createElement("div");
          tag.className = "rep-review-tag";
          tag.title = `${lease.actor || "agent"} (${lease.model || "reviewer"})`;
          tag.innerHTML = `<span class="status-dot" aria-hidden="true"></span><span class="rep-review-tag-text">${escapeHtml(label)}</span>`;
          btn.appendChild(tag);
        }
      } else if (existingTag) {
        existingTag.remove();
      }
    });
  }

  function connectActivitySocket() {
    if (state.activityReconnectTimer) {
      clearTimeout(state.activityReconnectTimer);
      state.activityReconnectTimer = null;
    }
    if (state.wsActivity && (state.wsActivity.readyState === WebSocket.OPEN || state.wsActivity.readyState === WebSocket.CONNECTING)) {
      return;
    }
    const proto = location.protocol === "https:" ? "wss" : "ws";
    const ws = new WebSocket(`${proto}://${location.host}/ws/activity`);
    state.wsActivity = ws;
    syncAgentFeedConnectionPill("Connecting...", "connecting");

    ws.onopen = () => {
      state.activityConnected = true;
      state.activityReconnectDelayMs = 500;
      syncAgentFeedConnectionPill("Live", "ok live-pulse");
    };
    ws.onmessage = (evt) => {
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch {
        return;
      }
      if (msg.type === "snapshot") {
        applyJobSnapshot(msg.jobs);
        applyLeasesSnapshot(msg.leases);
      } else if (msg.type === "activity") {
        applyLiveActivity(msg.entry);
      } else if (msg.type === "leases") {
        applyLeasesSnapshot(msg.leases);
      } else if (msg.type === "job") {
        applyJobEvent(msg);
      }
    };
    ws.onerror = () => {
      syncAgentFeedConnectionPill("Reconnecting...", "warn live-pulse");
    };
    ws.onclose = () => {
      state.activityConnected = false;
      state.wsActivity = null;
      syncAgentFeedConnectionPill("Reconnecting (4s poll)", "warn");
      const delay = state.activityReconnectDelayMs;
      state.activityReconnectDelayMs = Math.min(4000, delay * 2);
      state.activityReconnectTimer = setTimeout(connectActivitySocket, delay);
    };
  }

  const btnCancelJob = $("btnCancelJob");
  if (btnCancelJob) {
    btnCancelJob.addEventListener("click", async () => {
      const jobId = state.watchedJobId;
      const job = jobId ? state.activeJobs[jobId] : null;
      if (!jobId || !job || isTerminalJobStatus(job.status)) return;
      if (!state.trainingManualOverride && !job.startedByUi) {
        showToast(MANAGED_LOCK_TOOLTIP, "info");
        return;
      }
      btnCancelJob.disabled = true;
      try {
        await api(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, { method: "POST" });
      } catch (err) {
        showToast(`Could not cancel job: ${err.message}`, "error");
        btnCancelJob.disabled = false;
      }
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
      if (exp) exp.textContent = "Start the local motions server (`motions serve` or `motions ui`) to see live pipeline readiness.";
      updateWorkflowState();
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  function renderPipelineStatus() {
    const st = state.pipelineStatus;
    const steps = Array.isArray(st?.steps) ? st.steps : [];
    const doneCount = steps.filter((s) => s.done).length;
    const now = Date.now();
    let recordedTransition = false;
    for (const step of steps) {
      if (!step?.id) continue;
      if (state.prevPipelineDone[step.id] === false && step.done) {
        state.justDoneSteps[step.id] = now + JUST_DONE_TTL_MS;
        recordedTransition = true;
      }
      state.prevPipelineDone[step.id] = Boolean(step.done);
    }
    if (recordedTransition) scheduleLiveExpirySweep();
    pruneLiveExpiries();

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
      const runningJob = getRunningJobForStep(step.id);
      const recent = state.recentStepActivity[step.id] || null;
      const isWorking = Boolean(runningJob || recent);
      const isJustDone = !isWorking && done && Boolean(state.justDoneSteps[step.id]);

      const pillText = isWorking ? "Working" : done ? "Done" : blocked ? "Blocked" : "Pending";
      const pillCls = isWorking ? "badge working" : done ? "badge ok" : blocked ? "badge warn" : "badge neutral";

      const row = document.createElement("div");
      row.className = `pipeline-step-row${isWorking ? " is-working" : ""}${isJustDone ? " is-just-done" : ""}`;
      row.setAttribute("role", "listitem");
      row.dataset.stepId = step.id || "";

      const statusWrap = document.createElement("div");
      statusWrap.className = "pipeline-step-status";
      const pill = document.createElement("span");
      pill.className = pillCls;
      if (isWorking) {
        pill.innerHTML = `<span class="mini-spinner" aria-hidden="true"></span>${pillText}`;
      } else {
        pill.textContent = pillText;
      }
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
      if (runningJob) {
        const track = document.createElement("div");
        track.className = "step-progress-track";
        const fill = document.createElement("div");
        fill.className = "step-progress-fill";
        const pct = Math.max(0.05, Math.min(1, Number(runningJob.progress) || 0));
        fill.style.transform = `scaleX(${pct})`;
        track.appendChild(fill);
        copy.appendChild(track);

        const lastLine = Array.isArray(runningJob.logs) && runningJob.logs.length > 0
          ? runningJob.logs[runningJob.logs.length - 1]
          : `Running ${runningJob.kind || "job"}...`;
        const liveEl = document.createElement("p");
        liveEl.className = "pipeline-step-live-line";
        liveEl.textContent = lastLine;
        copy.appendChild(liveEl);
      } else if (recent) {
        const liveEl = document.createElement("p");
        liveEl.className = "pipeline-step-live-line";
        liveEl.textContent = `${recent.actor}: ${recent.summary}`;
        copy.appendChild(liveEl);
      }
      if (blocked && !isWorking) {
        const br = document.createElement("p");
        br.className = "pipeline-step-blocked";
        br.textContent = step.blocked_reason;
        copy.appendChild(br);
      }

      row.appendChild(statusWrap);
      row.appendChild(copy);
      list.appendChild(row);
    }
    syncLiveIndicators();
    renderHeroStatus();
    renderFlowBoard();
    renderTheater();
    renderLabelingHero();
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

  function isJobActivityEntry(entry) {
    const p = String(entry?.path || "");
    const s = String(entry?.summary || "").toLowerCase();
    return p.includes("/jobs") || p.includes("/download") || s.includes("job") || s.includes("extract") || s.includes("train");
  }

  function renderAgentLog(animateNewest = false) {
    const list = $("agentFeedList");
    if (!list) return;
    const allEntries = state.agentLogEntries.slice().reverse();
    const jobEntries = allEntries.filter(isJobActivityEntry);
    const errEntries = allEntries.filter((e) => Number(e?.status) >= 400);

    const countEl = $("agentLogCount");
    if (countEl) countEl.textContent = String(allEntries.length);
    if ($("actFilterAll")) $("actFilterAll").textContent = String(allEntries.length);
    if ($("actFilterJobs")) $("actFilterJobs").textContent = String(jobEntries.length);
    if ($("actFilterErrors")) $("actFilterErrors").textContent = String(errEntries.length);

    const entries = state.activityFilter === "jobs"
      ? jobEntries
      : state.activityFilter === "errors"
        ? errEntries
        : allEntries;

    if (entries.length === 0) {
      const emptyMsg = state.activityFilter === "errors"
        ? "No failed actions recorded."
        : state.activityFilter === "jobs"
          ? "No job actions recorded yet."
          : "No agent actions recorded yet. CLI, MCP, and local actions appear here live.";
      list.innerHTML = `<p class="empty-inline agent-feed-empty">${emptyMsg}</p>`;
      return;
    }

    list.innerHTML = "";
    entries.forEach((entry, idx) => {
      const hasStep = Boolean(entry.step_id && SPINE_SHORT_TITLES[entry.step_id]);
      const item = document.createElement("div");
      item.className = `agent-feed-item${animateNewest && idx === 0 ? " is-new" : ""}${hasStep ? " is-clickable" : ""}`;
      if (hasStep) {
        item.tabIndex = 0;
        item.setAttribute("role", "button");
        item.title = `Jump to ${SPINE_SHORT_TITLES[entry.step_id]}`;
        const jump = () => {
          state.followLiveStage = false;
          state.selectedStationId = entry.step_id;
          renderFlowBoard();
          renderTheater();
          setActivityDrawerOpen(false);
        };
        item.addEventListener("click", jump);
        item.addEventListener("keydown", (e) => {
          if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            jump();
          }
        });
      }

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
      if (state.activityShowPaths) {
        stBadge.className = code >= 200 && code < 300 ? "badge ok" : code >= 400 ? "badge error" : "badge warn";
        stBadge.textContent = code ? String(code) : "--";
      } else {
        stBadge.className = code >= 200 && code < 300 ? "badge ok" : code >= 400 ? "badge error" : "badge neutral";
        stBadge.textContent = code >= 400 ? "Failed" : entry.is_read ? "Checked" : "Done";
      }

      top.appendChild(left);
      top.appendChild(stBadge);

      const q = entry.query ? `?${entry.query}` : "";
      const fullPath = `${entry.path || ""}${q}`;
      item.appendChild(top);

      if (entry.summary) {
        const sumDiv = document.createElement("div");
        sumDiv.className = "feed-item-summary";
        sumDiv.textContent = String(entry.summary);
        item.appendChild(sumDiv);
      }

      if (hasStep) {
        const metaRow = document.createElement("div");
        metaRow.className = "feed-item-meta-row";
        const stepSpan = document.createElement("span");
        stepSpan.className = "feed-step-link";
        stepSpan.textContent = `${SPINE_SHORT_TITLES[entry.step_id]} →`;
        metaRow.appendChild(stepSpan);
        item.appendChild(metaRow);
      }

      const reqDiv = document.createElement("div");
      reqDiv.className = "feed-item-req";
      const methodSpan = document.createElement("span");
      methodSpan.className = "feed-method";
      methodSpan.textContent = String(entry.method || "POST");
      const pathSpan = document.createElement("span");
      pathSpan.textContent = fullPath;
      reqDiv.title = fullPath;
      reqDiv.appendChild(methodSpan);
      reqDiv.appendChild(pathSpan);

      item.appendChild(reqDiv);
      list.appendChild(item);
    });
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
      pill.textContent = "Idle";
      pill.className = "session-pill";
    }
  }

  function applyLabelManualLock() {
    const unlocked = Boolean(state.labelManualOverride);
    const btn = $("btnLabelManualOverride");
    if (btn) {
      btn.setAttribute("aria-pressed", String(unlocked));
      btn.title = unlocked ? "Return Labeling to read-only monitor" : "Unlock manual label controls";
    }
    const badge = $("labelingModeBadge");
    if (badge) {
      badge.className = unlocked ? "badge warn" : "badge accent hidden";
      badge.textContent = unlocked ? "Manual Mode" : "Read-only";
    }
    if (!unlocked) {
      state.step6ManualClipOpen = false;
      if (state.labelPlaying) stopLabelPlayback();
    }
    syncStep6ManualView();
    syncLabelingPill();
    syncLabelControls();
    renderLabels(state.index?.labels || []);
    renderRepDetail();
    renderLabelingHero();
  }

  function renderLabelingHero() {
    const badge = $("labelHeroBadge");
    const headline = $("labelHeroHeadline");
    const subline = $("labelHeroSubline");
    const actorEl = $("labelHeroActor");
    const pctEl = $("labelQueuePct");
    const barEl = $("labelQueueProgress");
    const metaEl = $("labelQueueProgressMeta");
    if (!badge || !headline || !subline) return;

    const sum = state.labelQueueSummary || {};
    const total = Number(sum.total || 0);
    const done = Number(sum.accepted || 0) + Number(sum.gold || 0);
    const disputed = Number(sum.disputed || 0);
    const proposed = Number(sum.proposed || 0);
    const pending = Number(sum.pending || 0);
    const leases = Object.values(state.activeLeasesByRep);
    const pct = total > 0 ? Math.min(1, done / total) : 0;

    if (pctEl) pctEl.textContent = `${Math.round(pct * 100)}%`;
    if (barEl) barEl.style.transform = `scaleX(${pct})`;
    if (metaEl) metaEl.textContent = `${done} of ${total} accepted or gold`;
    const kpiReady = $("step6ReadyKpi");
    if (kpiReady) kpiReady.textContent = String(done);
    const kpiDisputed = $("step6DisputedKpi");
    if (kpiDisputed) kpiDisputed.textContent = String(disputed);
    const kpiLeased = $("step6LeasedKpi");
    if (kpiLeased) kpiLeased.textContent = String(leases.length);

    const autoJob = getRunningJobForStep("labels");
    if (autoJob) {
      const jPct = Math.round(Math.max(0, Math.min(1, Number(autoJob.progress) || 0)) * 100);
      badge.className = "badge working";
      badge.innerHTML = `<span class="mini-spinner" aria-hidden="true"></span>Working`;
      headline.textContent = `Auto-labeling reps — ${jPct}%`;
      subline.textContent = (autoJob.logs && autoJob.logs[autoJob.logs.length - 1]) || "Streaming votes into the label queue.";
      if (actorEl) {
        actorEl.textContent = "Agent job";
        actorEl.classList.remove("hidden");
      }
      return;
    }

    if (leases.length > 0) {
      const first = leases[0];
      badge.className = "badge working";
      badge.innerHTML = `<span class="mini-spinner" aria-hidden="true"></span>Reviewing`;
      headline.textContent = leases.length === 1
        ? `Agent reviewing rep ${first.rep_id}`
        : `Agents reviewing ${leases.length} reps`;
      subline.textContent = `${first.model || "Reviewer"} is checking this task card live.`;
      if (actorEl) {
        actorEl.textContent = first.actor || "agent";
        actorEl.classList.remove("hidden");
      }
      return;
    }

    if (actorEl) actorEl.classList.add("hidden");

    if (total === 0) {
      badge.className = "badge neutral";
      badge.textContent = "Waiting";
      headline.textContent = "No rep task cards in queue yet";
      subline.textContent = "Cards appear here automatically after your agent extracts dots and proposes reps.";
      return;
    }
    if (disputed > 0) {
      badge.className = "badge warn";
      badge.textContent = "Needs review";
      headline.textContent = `${disputed} disputed label${disputed === 1 ? "" : "s"} waiting for resolution`;
      subline.textContent = "Click Disputed below to inspect disagreements side by side.";
      return;
    }
    if (done >= total) {
      badge.className = "badge ok";
      badge.textContent = "Complete";
      headline.textContent = `All ${total} reps labeled and ready for training`;
      subline.textContent = "Check calibration against expert gold below before trusting automated faults.";
      return;
    }
    badge.className = "badge neutral";
    badge.textContent = "Idle";
    headline.textContent = `${done} of ${total} reps finished`;
    subline.textContent = `${pending} pending · ${proposed} awaiting extra consensus votes.`;
    syncLabelBrowserCounts();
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
      if (Array.isArray(s.active_leases)) {
        applyLeasesSnapshot(s.active_leases);
      }
      renderLabelingHero();
      syncLabelBrowserCounts();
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
    if (state.activeTab === "training") {
      renderHeroStatus();
      renderFlowBoard();
      renderTheater();
    }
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

  function getBrowserItemsForFilter(all, f) {
    if (f === "all") return all;
    if (f === "leased") {
      return all.filter((it) => it.repId && Boolean(state.activeLeasesByRep[it.repId]));
    }
    if (f === "pending") {
      return all.filter(
        (it) => !it.label && !(it.repId && Boolean(state.activeLeasesByRep[it.repId]))
      );
    }
    return all.filter((it) => it.label && (it.label.status || "accepted") === f);
  }

  function getFilteredBrowserItems() {
    return getBrowserItemsForFilter(buildLabelBrowserItems(), state.labelStatusFilter);
  }

  function syncLabelBrowserCounts() {
    const items = buildLabelBrowserItems();
    const counts = {
      qsTotal: getBrowserItemsForFilter(items, "all").length,
      qsPending: getBrowserItemsForFilter(items, "pending").length,
      qsLeased: getBrowserItemsForFilter(items, "leased").length,
      qsProposed: getBrowserItemsForFilter(items, "proposed").length,
      qsAccepted: getBrowserItemsForFilter(items, "accepted").length,
      qsDisputed: getBrowserItemsForFilter(items, "disputed").length,
      qsGold: getBrowserItemsForFilter(items, "gold").length,
    };
    for (const [id, val] of Object.entries(counts)) {
      const el = $(id);
      if (el) el.textContent = String(val);
    }
    const acceptedN = counts.qsAccepted;
    const goldN = counts.qsGold;
    const ready = acceptedN + goldN;
    const total = items.length;
    const pct = total > 0 ? Math.min(1, ready / total) : 0;
    if ($("labelQueuePct")) $("labelQueuePct").textContent = `${Math.round(pct * 100)}%`;
    if ($("labelQueueProgress")) $("labelQueueProgress").style.transform = `scaleX(${pct})`;
    if ($("step6ReadyKpi")) $("step6ReadyKpi").textContent = String(ready);
    if ($("step6DisputedKpi")) $("step6DisputedKpi").textContent = String(counts.qsDisputed);
    if ($("step6LeasedKpi")) $("step6LeasedKpi").textContent = String(counts.qsLeased);
  }

  function syncLabelFilterButtons() {
    document.querySelectorAll("#labelStatusFilters [data-label-filter]").forEach((btn) => {
      const active = btn.dataset.labelFilter === state.labelStatusFilter;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    document.querySelectorAll("#queueSummaryStrip [data-queue-filter]").forEach((btn) => {
      const active = btn.dataset.queueFilter === state.labelStatusFilter;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    const followBtn = $("btnLabelFollowLive");
    if (followBtn) {
      followBtn.setAttribute("aria-pressed", String(state.labelFollowLive));
      followBtn.classList.toggle("is-following", state.labelFollowLive);
      followBtn.textContent = state.labelFollowLive ? "Following live" : "Follow live";
    }
  }

  function renderLabelBrowser() {
    const listEl = $("repBrowserList");
    if (!listEl) return;

    syncLabelFilterButtons();

    const filtered = getFilteredBrowserItems();
    const anyData = (state.repCards || []).length > 0 || (state.labelMonitorLabels || []).length > 0;
    const step6Stage = $("step6LabelingStage");
    if (step6Stage) step6Stage.classList.toggle("is-empty", !anyData);
    const countEl = $("browserCount");
    if (countEl) {
      countEl.textContent = String(filtered.length);
      countEl.title = `${filtered.length} shown`;
    }

    if (!filtered.some((it) => it.key === state.selectedRepKey)) {
      state.selectedRepKey = filtered[0]?.key || null;
    }

    const listSig = filtered.map((it) => {
      const lease = it.repId ? state.activeLeasesByRep[it.repId] : null;
      const isFlashing = it.repId ? Boolean(state.recentlyUpdatedReps[it.repId]) : false;
      return [it.key, it.status, lease ? (lease.model || lease.actor || "1") : "", isFlashing ? "1" : "0"].join(":");
    }).join("|");

    if (listEl.dataset.sig !== listSig) {
      listEl.dataset.sig = listSig;
      if (filtered.length === 0) {
        listEl.innerHTML = anyData
          ? `<p class="empty-inline browser-empty">No reps match this filter.</p>`
          : `<p class="empty-inline browser-empty">No rep cards yet.</p>`;
      } else {
        listEl.innerHTML = "";
        for (const item of filtered) {
          const lease = item.repId ? state.activeLeasesByRep[item.repId] : null;
          const isFlashing = item.repId ? Boolean(state.recentlyUpdatedReps[item.repId]) : false;
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = `rep-film-card${lease ? " is-leased" : ""}${isFlashing ? " is-just-updated" : ""}`;
          btn.dataset.itemKey = item.key;
          if (item.repId) btn.dataset.repId = item.repId;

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
          const thumbHtml = item.repId
            ? `<img src="/api/label-tasks/${encodeURIComponent(item.repId)}/files/grid.png?format=jpeg" alt="" loading="lazy" />`
            : `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" aria-hidden="true"><rect x="3" y="5" width="18" height="14" rx="2" stroke="currentColor" stroke-width="1.5"/></svg>`;
          const leaseTagHtml = lease
            ? `<div class="rep-review-tag" title="${escapeHtml(`${lease.actor || "agent"} (${lease.model || "reviewer"})`)}"><span class="status-dot" aria-hidden="true"></span><span class="rep-review-tag-text">${escapeHtml(lease.model ? `Reviewing · ${lease.model}` : "Agent reviewing")}</span></div>`
            : "";

          btn.innerHTML = `
            <div class="rep-film-thumb">${thumbHtml}</div>
            <div class="rep-film-info">
              <div class="rep-item-top">
                <span class="rep-item-title">${escapeHtml(title)}</span>
                <span class="${stInfo.cls}">${stInfo.text}</span>
              </div>
              <div class="rep-item-meta">${(Number(startMs) / 1000).toFixed(1)}s–${(Number(endMs) / 1000).toFixed(1)}s${split ? ` · ${escapeHtml(split)}` : ""}</div>
              ${leaseTagHtml}
            </div>
          `;
          btn.addEventListener("click", () => {
            state.selectedRepKey = item.key;
            state.labelFollowLive = false;
            renderLabelBrowser();
          });
          listEl.appendChild(btn);
        }
      }
    }

    listEl.querySelectorAll(".rep-film-card").forEach((b) => {
      const active = b.dataset.itemKey === state.selectedRepKey;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    });

    renderRepDetail();
    syncLabelBrowserCounts();
  }

  function renderRepDetail() {
    const container = $("repDetailContent");
    if (!container) return;

    const item = getFilteredBrowserItems().find((it) => it.key === state.selectedRepKey) || null;
    if (!item) {
      const hasAny = (state.repCards || []).length > 0 || (state.labelMonitorLabels || []).length > 0;
      const sig = `empty:${hasAny ? "filtered" : "none"}:${state.labelStatusFilter}`;
      if (container.dataset.sig !== sig) {
        container.dataset.sig = sig;
        if (hasAny) {
          container.innerHTML = `
            <div class="ws-prereq-band">
              <div class="ws-prereq-copy">
                <div>
                  <h3>No reps match this filter</h3>
                  <p>Other reps exist outside the selected status filter. Switch back to All to browse the full queue.</p>
                </div>
              </div>
              <div class="ws-prereq-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="filter-all-labels">Show All Reps</button>
              </div>
            </div>
          `;
        } else {
          container.innerHTML = `
            <div class="ws-prereq-band">
              <div class="ws-prereq-copy">
                <div>
                  <h3>Rep evidence cards appear here first</h3>
                  <p>Each rep card brings keyframe grids, joint-angle curves, code-checked faults, and live agent votes into one review screen. Build cards in Step 5 to get started.</p>
                </div>
              </div>
              <div class="ws-prereq-actions">
                <button type="button" class="btn btn-primary btn-sm" data-ws-action="goto-step" data-step="reps">Open Step 5 · Rep Cards</button>
              </div>
            </div>
          `;
        }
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

    const detailSig = [
      item.key, item.status, label?.label_id || "", label?.status || "", label?.quality || "", label?.notes || "",
      subs.length, subs[subs.length - 1]?.submitted_at_ms || 0, JSON.stringify(label?.fault_verdicts || []),
      label?.rubric_version || "", state.labelManualOverride ? "m" : "r", state.resolvingLabel ? "b" : "u",
      card?.rubric?.faults?.length || 0, state.repCards.length,
    ].join("|");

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

    // Disputed labels are always open to human verdicts (ADR-013); takeover unlocks overriding other labels.
    const canResolve = Boolean(label && (item.status === "disputed" || state.labelManualOverride));
    if (canResolve) {
      const isDispute = item.status === "disputed";
      const btnLabel = isDispute ? "Settle Dispute" : "Save Human Verdict";
      html += `
        <div class="resolve-panel" aria-label="Resolve label with human verdict">
          <div class="resolve-head">
            <h3>${isDispute ? "Settle Agent Disagreement" : "Human Override"}</h3>
            <span class="badge ${isDispute ? "accent" : "ok"}">${isDispute ? "Human decision" : "Takeover unlocked"}</span>
          </div>
          <p class="resolve-hint field-help">${isDispute
            ? "Agents disagree on this rep. Set the final verdict below — all agent votes are preserved for calibration."
            : "Set your own final verdict for this label. Previous agent votes are kept for calibration."}</p>
          <div class="resolve-grid">
            <div class="field">
              <label for="resolveOverall">Final form verdict</label>
              <select id="resolveOverall">
                <option value="good" ${label.quality === "good" ? "selected" : ""}>Good</option>
                <option value="needs_work" ${label.quality !== "good" ? "selected" : ""}>Needs Work</option>
              </select>
            </div>
            <div class="field">
              <label for="resolveStatus">New label status</label>
              <select id="resolveStatus">
                <option value="accepted" selected>Accepted (used for training)</option>
                <option value="gold">Gold (expert-verified)</option>
              </select>
            </div>
            <div class="field field-full">
              <label for="resolveNotes">Human decision note (optional)</label>
              <input type="text" id="resolveNotes" placeholder="Why this decision is made" />
            </div>
          </div>
          <div class="action-row">
            <button type="button" id="btnResolveLabel" class="btn btn-primary btn-sm" ${!state.resolvingLabel ? "" : "disabled"}>${btnLabel}</button>
          </div>
          <div id="resolveError" class="inline-banner error hidden" role="alert"></div>
        </div>
      `;
    }

    if (container.dataset.sig !== detailSig) {
      container.dataset.sig = detailSig;
      container.innerHTML = html;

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
        resolveBtn.addEventListener("click", () => resolveSelectedLabel(label, canResolve));
      }
    }
  }

  async function resolveSelectedLabel(label, canResolve = false) {
    if (!canResolve || state.resolvingLabel || !label) return;
    const overall = $("resolveOverall")?.value || "good";
    const status = $("resolveStatus")?.value || "accepted";
    const notes = $("resolveNotes")?.value.trim() || "";
    const btn = $("btnResolveLabel");
    const origText = btn?.textContent || "Save Verdict";
    showInlineBanner("resolveError", "");
    state.resolvingLabel = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Saving…";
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
    } finally {
      state.resolvingLabel = false;
      if (btn && document.body.contains(btn)) {
        btn.disabled = false;
        btn.textContent = origText;
      }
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
          <div class="calibration-cmd-row tech-only-block"><code class="next-action-command mono">motions label calibrate</code></div>
          <p class="field-help calibration-subnote">Gold labels currently in project: ${goldCount}. Runs automatically when your agent calibrates; turn on Technical details to see the command.</p>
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
      if (el.closest("[data-always-enabled='true']")) {
        el.disabled = false;
      } else if (el.id === "activeModelSelect") {
        el.disabled = !unlocked || modelsCount === 0;
      } else {
        el.disabled = !unlocked;
      }
    });

    panel.querySelectorAll("button").forEach((btn) => {
      if (
        btn.id === "btnSettingsManualEdit" ||
        btn.id === "btnCopyMcpConfig" ||
        btn.classList.contains("settings-nav-item") ||
        btn.closest("[data-always-enabled='true']")
      ) {
        return;
      }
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
  $("btnTrainingManualOverride")?.addEventListener("click", () => {
    state.stepTakeover = {};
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

  $("btnLabelManualOverride")?.addEventListener("click", () => {
    state.labelManualOverride = !state.labelManualOverride;
    applyLabelManualLock();
  });

  $("btnRefreshLabelMonitor")?.addEventListener("click", async () => {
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

  document.querySelectorAll("#queueSummaryStrip [data-queue-filter]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.labelStatusFilter = btn.dataset.queueFilter || "all";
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
      const keyMap = { "1": "testing", "2": "training", "3": "settings", "4": "settings" };
      const codeMap = { Digit1: "testing", Digit2: "training", Digit3: "settings", Digit4: "settings" };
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
        if (state.playing && state.activeDotTable) toggleTestingPause();
        else $("btnTogglePlay")?.click();
      }
    } else if (state.activeTab === "training" && (state.trainingSubTab === "review" || getTheaterStationId() === "labels") && state.step6ManualClipOpen && state.labelManualOverride) {
      if (e.key === " " || e.code === "Space") {
        e.preventDefault();
        $("btnLabelTogglePlay")?.click();
      } else if (e.key === "[") {
        e.preventDefault();
        $("btnMarkStart")?.click();
      } else if (e.key === "]") {
        e.preventDefault();
        $("btnMarkEnd")?.click();
      }
    }
  });

  // ==================== BOOT ====================
  selectSettingsTab("pref-env");
  syncTestingTransportControls();
  applyTrainingManualLock();
  applyTechDetailsToggle();
  applyLabelManualLock();
  applySettingsLock();

  const initialTab = normalizeTabFromHash(location.hash) || "testing";
  setActiveTab(initialTab, false);
  refreshHealth();
  refreshIndex();
  refreshBenchmark();
  refreshRuns();
  loadSettings();
  fetchPipelineStatus();
  fetchAgentLog();
  fetchRubrics();
  refreshLabelQueueSummary();
  refreshRepBrowserData();
  connectActivitySocket();

  // Fallback polling runs only while the live /ws/activity socket is disconnected.
  setInterval(() => {
    if (state.activityConnected) return;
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
