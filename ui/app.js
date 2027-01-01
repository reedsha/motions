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
    labelSpeed: 1,
    labelLoop: false,
    labelShowSkeleton: true,
    labelRubricVerdicts: {},
    labelRubricExercise: null,
    labelSavedLabels: [],
    markStartSet: false,
    markEndSet: false,
    benchmarkRows: [],
    benchmarkSelectedModel: null,
    trainingRuns: [],
    activeRunId: null,
    promotingRunId: null,
    testBudget: null,
    methods: [],
    methodPreview: { open: false, name: "", loading: false, detail: null, error: "" },
    step7Method: "builtin",
    step7MethodConfig: "",
    step7MethodConfigError: "",
    step7MethodOpen: false,
    step7Device: "auto",
    accelerator: null,
    acceleratorFix: null,
    lastSetupBody: null,
    pythonSetupRunning: false,
    lastTrainGpuWarning: "",
    step7AckTestReuse: false,
    benchmarkSelectedPerTag: null,
    step7Budget: "1",
    step7BenchSourceId: null,
    step7BenchByRunId: {},
    step7OpenRunId: null,
    step7GuideOpen: false,
    step7StageTab: "benchmark",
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
    updateRestartPending: false,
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
    stickyControlsManual: null,
    splitOverviewManual: null,
    theaterMediaTab: "grid",
    theaterRepId: null,
    labelFollowLive: true,
    rubrics: [],
    exercises: [],
    rubricErrors: [],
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
    stepTakeoverDrawerOpen: false,
    environment: {},
    configuredApiKeyEnvs: [],
    stepFeedback: {},
    bundleVerifyResult: null,
    bundleVerifyError: null,
    bundleVerifyBusy: false,
    bundleLoadBusy: false,
    trainingSubTab: "overview",
    sidebarTrainingExpanded: true,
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
    dotsSummariesByVideo: {},
    clipInspector: { open: false, mode: "video", videoId: null },
    autoSeekedForVideoId: null,
    step2ExerciseFilter: "all",
    step2SplitFilter: "all",
    step2TagFilter: "",
    step5CompareReference: false,
    labelTagBusy: false,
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
    step5VideoScope: "",
    step5IntervalDraft: { video_id: "", start_ms: "", end_ms: "" },
    step5IntervalResult: null,
    step5IntervalError: null,
    step5SignalPreset: "knee_bend",
    step5SignalResult: null,
    step5SignalError: null,
    profileModal: { open: false, exerciseId: null, savedJson: "" },
    // ADR-038 (Wave 3C): connected Training session + locally-selected Experiment line.
    // `selectedLineId` is browser-local only — never a global server selection.
    trainingSessions: [],
    connectedSession: null,
    sessionCatalogError: "",
    selectedLineId: "line_0001",
    experimentLines: [],
    experimentLinesError: "",
    lineContextById: {},
    lineSearchQuery: "",
    sessionPopoverOpen: false,
    linePopoverOpen: null,
    lineDrawerOpen: false,
    lineDrawerLineId: null,
    lineDrawerError: "",
    lineConfirmDeleteKey: null,
    step7DraftByLine: {},
    step7RunLineFilter: "all",
    step7GuardrailError: null,
    adrNewSessionOpen: false,
    adrNewSessionTitle: "",
    adrSessionRenameId: null,
    adrSwitchingSessionId: null,
    adrPurgeSessionId: null,
    adrPurgeReport: null,
    adrPurgeConfirmInput: "",
    adrPurgeBusy: false,
    adrPurgeError: "",
    adrGcOpen: false,
    adrGcSessionId: null,
    adrGcReport: null,
    adrGcBusy: false,
    adrGcError: "",
    adrNewLineOpen: false,
    adrNewLineDraft: { title: "", goal: "", baseRunIds: [], dataMode: "follow_session", rationale: "" },
    adrLineManageId: null,
  };

  const STARTER_EXERCISES = ["squat", "glute_bridge", "bird_dog"];
  const SIGNAL_PRESETS = {
    knee_bend: { label: "Knee bend", spec: { kind: "builtin", name: "mean_knee_deg" } },
    hip_angle: { label: "Hip angle", spec: { kind: "builtin", name: "mean_hip_deg" } },
    torso_tilt: { label: "Torso tilt", spec: { kind: "torso_tilt" } },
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

  const SIDEBAR_TRAINING_STEPS_KEY = "motions-sidebar-training-steps";

  function readStoredSidebarTrainingExpanded() {
    try {
      return localStorage.getItem(SIDEBAR_TRAINING_STEPS_KEY) !== "false";
    } catch {
      return true;
    }
  }

  function applySidebarTrainingExpanded(expanded, persist = false) {
    const on = Boolean(expanded);
    state.sidebarTrainingExpanded = on;
    const list = $("sidebarTrainingSteps");
    if (list) list.classList.toggle("hidden", !on);
    const btn = $("btnToggleTrainingSteps");
    if (btn) {
      btn.setAttribute("aria-expanded", String(on));
      btn.title = on ? "Hide 8 training steps" : "Show all 8 training steps";
      btn.setAttribute("aria-label", on ? "Collapse 8 training steps" : "Expand 8 training steps");
    }
    if (persist) {
      try {
        localStorage.setItem(SIDEBAR_TRAINING_STEPS_KEY, String(on));
      } catch {
        // Ignore storage failures.
      }
    }
  }

  applySidebarTrainingExpanded(readStoredSidebarTrainingExpanded(), false);
  $("btnToggleTrainingSteps")?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    applySidebarTrainingExpanded(!state.sidebarTrainingExpanded, true);
  });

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
    if (target === "training" && state.activeTab === "training" && updateHash && !goStep6 && state.trainingSubTab !== "overview") {
      setTrainingSubTab("overview");
      return;
    }
    if (state.activeTab === "testing" && target !== "testing" && state.playing) stopPlayback();
    if (state.activeTab === "training" && target !== "training") {
      if (state.labelPlaying) stopLabelPlayback();
      if (state.clipInspector?.open) setClipInspectorOpen(false);
    }
    state.activeTab = target;
    const hashStep = normalizeTrainingStepFromHash(location.hash);
    if (goStep6) {
      state.followLiveStage = false;
      state.selectedStationId = "labels";
      state.trainingSubTab = "step";
    } else if (target === "training" && hashStep && updateHash === false) {
      state.followLiveStage = false;
      if (hashStep === "overview") {
        state.trainingSubTab = "overview";
      } else if (hashStep === "dataset") {
        const dsIds = ["seeing_model", "videos", "dots", "splits", "reps"];
        const steps = getStepsForRender();
        state.selectedStationId = dsIds.find((id) => !steps.find((s) => s.id === id)?.done) || "videos";
        state.trainingSubTab = "step";
      } else if (hashStep === "models") {
        const runs = state.trainingRuns || [];
        state.selectedStationId = runs.length > 0 && !state.bundleLoaded ? "bundle" : "trained";
        state.trainingSubTab = "step";
      } else {
        state.selectedStationId = hashStep;
        state.trainingSubTab = "step";
      }
    } else if (target === "training" && updateHash) {
      state.trainingSubTab = "overview";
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
      const hashTarget = target === "training" && state.trainingSubTab === "step" && state.selectedStationId
        ? `#training/${state.selectedStationId}`
        : `#${target}`;
      if (location.hash !== hashTarget) history.replaceState(null, "", hashTarget);
    }
    renderSidebarTrainingSteps();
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

  // ==================== ADR-038: SESSIONS, LINES & STATE HELPERS ====================
  const ADR_LINE_STORAGE_KEY = "motions-selected-line-id";
  const ADR_MAIN_LINE_ID = "line_0001";

  function readStoredSelectedLineId() {
    try {
      const v = localStorage.getItem(ADR_LINE_STORAGE_KEY);
      return v && v.trim() ? v.trim() : null;
    } catch {
      return null;
    }
  }

  function persistSelectedLineId(lineId) {
    try {
      if (lineId) localStorage.setItem(ADR_LINE_STORAGE_KEY, lineId);
      else localStorage.removeItem(ADR_LINE_STORAGE_KEY);
    } catch {
      // Ignore storage failures (private mode or disabled storage).
    }
  }

  {
    const storedLine = readStoredSelectedLineId();
    if (storedLine) state.selectedLineId = storedLine;
  }

  function adrConnectedSessionId() {
    const s = state.connectedSession || null;
    if (s && typeof s === "object") {
      const id = String(s.session_id || s.id || "").trim();
      if (id) return id;
    }
    const fromSessions = (state.trainingSessions || []).find((x) => x && x.is_connected);
    if (fromSessions) return String(fromSessions.session_id || fromSessions.id || "").trim();
    const fromRuns = (state.trainingRuns || []).find((r) => r && r.session_id);
    if (fromRuns) return String(fromRuns.session_id);
    const fromHealth = state.environment?.session_id || state.bundleInfo?.session_id || "";
    if (fromHealth) return String(fromHealth);
    return "session_0001";
  }

  function adrConnectedSessionTitle() {
    const s = state.connectedSession || null;
    if (s && typeof s === "object" && (s.title || s.name)) return String(s.title || s.name);
    const fromSessions = (state.trainingSessions || []).find((x) => x && x.is_connected);
    if (fromSessions && (fromSessions.title || fromSessions.name)) return String(fromSessions.title || fromSessions.name);
    return "Main Training session";
  }

  function adrSessionContextUri(sessionId) {
    return `motions://training-sessions/${encodeURIComponent(sessionId || adrConnectedSessionId())}/context`;
  }

  function adrLineContextUri(sessionId, lineId) {
    return `motions://training-sessions/${encodeURIComponent(sessionId || adrConnectedSessionId())}/lines/${encodeURIComponent(lineId || adrSelectedLineId())}/context`;
  }

  function adrSelectedLineId() {
    return String(state.selectedLineId || ADR_MAIN_LINE_ID);
  }

  function adrLineById(lineId) {
    const id = lineId || adrSelectedLineId();
    return (state.experimentLines || []).find((l) => l && String(l.line_id || l.id || "") === String(id)) || null;
  }

  function adrSelectedLine() {
    return adrLineById(adrSelectedLineId());
  }

  function adrLineTitle(lineOrId) {
    if (lineOrId && typeof lineOrId === "object") return String(lineOrId.title || lineOrId.name || lineOrId.line_id || "Main");
    const line = adrLineById(lineOrId);
    if (line) return String(line.title || line.name || line.line_id || "Main");
    return String(lineOrId || "Main");
  }

  function adrRunLineId(run) {
    if (!run || typeof run !== "object") return ADR_MAIN_LINE_ID;
    const v = run.line_id || run.experiment_line_id || "";
    return v ? String(v) : ADR_MAIN_LINE_ID;
  }

  function adrRunsInLine(lineId) {
    const id = lineId || adrSelectedLineId();
    return (state.trainingRuns || []).filter((r) => adrRunLineId(r) === String(id));
  }

  function adrLineRunCount(lineId) {
    const line = adrLineById(lineId);
    if (line && (line.run_count != null || line.runs_count != null || line.completed_runs != null)) {
      return Number(line.run_count ?? line.runs_count ?? line.completed_runs ?? 0) || 0;
    }
    return adrRunsInLine(lineId).length;
  }

  function adrStep7Draft(lineId) {
    const key = String(lineId || adrSelectedLineId());
    if (!state.step7DraftByLine || typeof state.step7DraftByLine !== "object") state.step7DraftByLine = {};
    if (!state.step7DraftByLine[key]) {
      state.step7DraftByLine[key] = {
        strategy: "from_scratch",
        epochs: "",
        device: "",
        forcePromote: false,
        acknowledgeTestReuse: false,
        parentRunId: "",
        parentRunIds: [],
        combineStrategy: "distill",
        rationale: "",
        method: "",
        methodConfig: "",
      };
    }
    return state.step7DraftByLine[key];
  }

  function adrSaveStep7DraftFromDom() {
    const draft = adrStep7Draft();
    const ep = $("wsTrainEpochs");
    if (ep && document.body.contains(ep)) draft.epochs = ep.value;
    const dev = $("wsTrainDevice");
    if (dev && document.body.contains(dev)) draft.device = dev.value;
    const force = $("wsTrainForcePromote");
    if (force && document.body.contains(force)) draft.forcePromote = Boolean(force.checked);
    const ack = $("ws7AckTestReuse");
    if (ack && document.body.contains(ack)) draft.acknowledgeTestReuse = Boolean(ack.checked);
    const parent = $("ws7ParentRun");
    if (parent && document.body.contains(parent)) draft.parentRunId = parent.value || "";
    const combineSel = $("ws7CombineStrategy");
    if (combineSel && document.body.contains(combineSel)) draft.combineStrategy = combineSel.value || "distill";
    const rat = $("ws7Rationale");
    if (rat && document.body.contains(rat)) draft.rationale = rat.value || "";
    else {
      const rat2 = $("ws7Rationale2");
      if (rat2 && document.body.contains(rat2)) draft.rationale = rat2.value || "";
    }
    const methodSel = $("ws7TrainMethod");
    if (methodSel && document.body.contains(methodSel)) draft.method = methodSel.value || "builtin";
    const methodCfg = $("ws7MethodConfig");
    if (methodCfg && document.body.contains(methodCfg)) draft.methodConfig = methodCfg.value || "";
    const checked = document.querySelectorAll("#wsTrainOptionsForm input[name='ws7ParentRuns']:checked");
    if (checked.length || document.querySelector("#ws7CombineFields")) {
      draft.parentRunIds = [...checked].map((el) => el.value).filter(Boolean);
    }
    return draft;
  }

  // Shared by the Train/Combine button and Enter in #wsTrainOptionsForm so both
  // paths send the same method, config, device and acknowledgement fields.
  function adrStep7TrainCommon() {
    adrSaveStep7DraftFromDom();
    const draft = adrStep7Draft();
    const errorEl = $("ws7MethodConfigError");
    const rawConfig = ($("ws7MethodConfig")?.value || state.step7MethodConfig || "").trim();
    let config = null;
    state.step7MethodConfigError = "";
    if (rawConfig) {
      try {
        config = JSON.parse(rawConfig);
        if (!config || typeof config !== "object" || Array.isArray(config)) {
          throw new Error("Config must be a JSON object.");
        }
      } catch (err) {
        state.step7MethodConfigError = `Invalid config JSON: ${err.message}`;
        if (errorEl) {
          errorEl.textContent = state.step7MethodConfigError;
          errorEl.classList.remove("hidden");
        }
        setStepFeedback("trained", state.step7MethodConfigError, "error");
        return null;
      }
    }
    if (errorEl) {
      errorEl.textContent = "";
      errorEl.classList.add("hidden");
    }
    return {
      strategy: draft.strategy || "from_scratch",
      epochs: $("wsTrainEpochs")?.value || draft.epochs || state.settings?.default_train_epochs || 12,
      forcePromote: Boolean($("wsTrainForcePromote")?.checked),
      method: $("ws7TrainMethod")?.value || state.step7Method || "builtin",
      config,
      device: $("wsTrainDevice")?.value || state.step7Device || "auto",
      acknowledgeTestReuse: Boolean($("ws7AckTestReuse")?.checked || state.step7AckTestReuse),
      lineId: adrSelectedLineId(),
      rationale: $("ws7Rationale")?.value || $("ws7Rationale2")?.value || draft.rationale || "",
    };
  }

  const ADR_HANDOFF_CONTEXT_MAX_CHARS = 1400;

  function adrHandoffText(value, maxChars = 180) {
    const text = String(value ?? "").replace(/\s+/g, " ").trim();
    if (!text) return "";
    const limit = Math.max(1, Number(maxChars) || 180);
    return text.length > limit ? `${text.slice(0, limit - 1).trimEnd()}…` : text;
  }

  function adrHandoffBool(value) {
    return value == null ? "unknown" : (value ? "yes" : "no");
  }

  function adrHandoffFacts(contextKey, status) {
    if (!status && ["splits", "labels", "label", "trained", "train", "bundle", "pipeline"].includes(contextKey)) return "";
    const videos = state.index?.videos || [];
    const people = new Set(videos.map((v) => v?.person_id).filter(Boolean)).size;
    const withDots = videos.filter((v) => Boolean(v?.dot_table_path)).length;
    const cards = state.repCards || [];
    const labels = status?.label_counts || {};
    const run = status?.run || {};
    const budget = status?.test_budget || {};
    const env = state.environment || {};
    const activeModel = state.index?.active_pose_model_id || "none";
    const acceptedTrain = Number(labels.accepted_train || 0);
    const acceptedTest = Number(labels.accepted_test || 0);
    const testBudget = `${Number(budget.used || 0)}/${Number(budget.limit || 0)}`;
    switch (contextKey) {
      case "setup":
        return `ffmpeg ${adrHandoffBool(env.ffmpeg_available)}; Python ${adrHandoffBool(env.python_training_ready)}; seeing model ${activeModel}; videos ${videos.length}; bundle ${adrHandoffBool(state.bundleLoaded)}`;
      case "seeing_model":
        return `active seeing model ${activeModel}; installed models ${(state.index?.models || []).length}`;
      case "videos":
      case "import":
        return `videos ${videos.length}; unique people ${people}; active seeing model ${activeModel}`;
      case "dots":
      case "prep":
        return `videos ${videos.length}; with dots ${withDots}; rep cards ${cards.length}; split health ${adrHandoffBool(status?.split_health?.ok)}`;
      case "splits": {
        const recs = status?.split_health?.summary?.recordings_per_split || {};
        return `split health ${adrHandoffBool(status?.split_health?.ok)}; clips train/val/test ${Number(recs.train || 0)}/${Number(recs.val || 0)}/${Number(recs.test || 0)}; test locked ${adrHandoffBool(status?.test_split_locked)}`;
      }
      case "reps":
        return `videos with dots ${withDots}; rep cards ${cards.length}`;
      case "labels":
      case "label":
        return `labels total/proposed/accepted/disputed/gold ${Number(labels.total || 0)}/${Number(labels.proposed || 0)}/${Number(labels.accepted || 0)}/${Number(labels.disputed || 0)}/${Number(labels.gold || 0)}; accepted train/test ${acceptedTrain}/${acceptedTest}`;
      case "trained":
      case "train":
        return `accepted train/test ${acceptedTrain}/${acceptedTest}; test locked ${adrHandoffBool(status?.test_split_locked)}; test budget ${testBudget}; completed runs ${Number(run.completed_runs || 0)}`;
      case "bundle":
        return `bundle loaded ${adrHandoffBool(state.bundleLoaded)}; active run ${run.active_run_id || state.activeRunId || "none"}; completed runs ${Number(run.completed_runs || 0)}`;
      case "pipeline":
        return `accepted train/test ${acceptedTrain}/${acceptedTest}; completed runs ${Number(run.completed_runs || 0)}; test budget ${testBudget}`;
      default:
        return "";
    }
  }

  function adrHandoffContextLines(contextKey = "", lineIdOverride = "") {
    const sessionId = adrConnectedSessionId();
    const sessionTitle = adrConnectedSessionTitle();
    const lineId = String(lineIdOverride || adrSelectedLineId());
    const line = adrLineById(lineId);
    const lineTitle = line ? adrLineTitle(line) : (lineId === ADR_MAIN_LINE_ID ? "Main" : lineId);
    const status = state.pipelineStatus || null;
    const statusMatches = status
      && String(status.session_id || sessionId) === String(sessionId)
      && String(status.line_id || lineId) === String(lineId);
    const safeSessionId = adrHandoffText(sessionId, 80);
    const safeLineId = adrHandoffText(lineId, 80);
    const essential = [
      `Context: session "${adrHandoffText(sessionTitle, 80)}" (${safeSessionId}) · line "${adrHandoffText(lineTitle, 80)}" (${safeLineId}).`,
      `Scope: training_sessions_get(session_id="${safeSessionId}"); experiment_lines_get(line_id="${safeLineId}"); pass line_id to line-scoped tools.`,
    ];
    const next = statusMatches ? status?.next_action : null;
    if (next) {
      const nextArgs = adrHandoffText(JSON.stringify(next.mcp_args ?? {}), 120);
      essential.push(`Pipeline next: ${adrHandoffText(next.explanation, 160)} [${adrHandoffText(next.step_id, 40)}]. Tool: \`${adrHandoffText(next.mcp_tool, 80)}\` args \`${nextArgs}\`; CLI: \`${adrHandoffText(next.command, 120)}\`.`);
    } else {
      essential.push(`Pipeline: call \`pipeline_status(line_id="${safeLineId}")\` for a fresh scoped snapshot.`);
    }
    essential.push(`Details on demand: ${adrSessionContextUri(sessionId)} · ${adrLineContextUri(sessionId, lineId)}. Use this snapshot; refresh only stale/missing facts and fetch only task-specific details—never dump all runs/reports.`);

    const optional = [];
    const facts = adrHandoffFacts(contextKey, statusMatches ? status : null);
    if (facts) optional.push(`Snapshot: ${adrHandoffText(facts, 260)}.`);
    if (contextKey === "line") {
      optional.push(`Snapshot: line status ${adrHandoffText(line?.status || "unknown", 40)}; runs ${adrLineRunCount(lineId)}.`);
    }
    const brief = line?.working_brief?.summary || line?.working_brief_summary || line?.summary || "";
    const lineNext = line?.working_brief?.next_action || line?.next_action || "";
    const briefParts = [
      brief ? `brief: ${adrHandoffText(brief, 150)}` : "",
      lineNext ? `next: ${adrHandoffText(lineNext, 150)}` : "",
    ].filter(Boolean);
    if (briefParts.length) optional.push(`Line ${adrHandoffText(briefParts.join("; "), 280)}.`);

    let block = essential.join("\n");
    for (const candidate of optional) {
      if (`${block}\n${candidate}`.length <= ADR_HANDOFF_CONTEXT_MAX_CHARS) block += `\n${candidate}`;
    }
    return block.length > ADR_HANDOFF_CONTEXT_MAX_CHARS
      ? `${block.slice(0, ADR_HANDOFF_CONTEXT_MAX_CHARS - 1).trimEnd()}…`
      : block;
  }

  function adrWithHandoffContext(text, contextKey = "", lineIdOverride = "") {
    const base = String(text || "");
    const block = adrHandoffContextLines(contextKey, lineIdOverride);
    if (base.includes("Details on demand: motions://training-sessions/")) return base;
    return `${block}\n\n${base}`;
  }

  function adrNormalizeSessions(payload) {
    if (Array.isArray(payload)) return payload;
    if (payload && Array.isArray(payload.sessions)) return payload.sessions;
    if (payload && payload.training_session) return [payload.training_session];
    if (payload && payload.connected_session_id) return [{ session_id: payload.connected_session_id, title: payload.connected_session_title || "Main Training session", is_connected: true }];
    return [];
  }

  function adrNormalizeLines(payload) {
    if (Array.isArray(payload)) return payload;
    if (payload && Array.isArray(payload.lines)) return payload.lines;
    if (payload && payload.experiment_line) return [payload.experiment_line];
    return [];
  }

  function adrApplyConnectedSession(session) {
    if (!session || typeof session !== "object") return;
    state.connectedSession = session;
    const id = adrConnectedSessionId();
    const titleEl = $("adrSessionButtonTitle");
    if (titleEl) titleEl.textContent = adrConnectedSessionTitle();
    const pill = $("testingSessionPill");
    if (pill) {
      pill.textContent = `Session: ${adrConnectedSessionTitle()}`;
      pill.title = `Connected Training session ${id} — this Testing view uses this session's champion model.`;
    }
  }

  async function adrFetchSessions() {
    try {
      const data = await api("/api/training-sessions");
      const list = adrNormalizeSessions(data);
      state.trainingSessions = list;
      state.sessionCatalogError = "";
      const connected = list.find((s) => s && s.is_connected) || (data && data.connected_session ? data.connected_session : null) || state.connectedSession || list[0] || null;
      if (connected) adrApplyConnectedSession(connected);
      return list;
    } catch (err) {
      state.sessionCatalogError = err?.message || "Could not load training sessions.";
      return state.trainingSessions || [];
    }
  }

  async function adrFetchLines() {
    try {
      const data = await api("/api/experiment-lines");
      const list = adrNormalizeLines(data);
      state.experimentLines = list;
      state.experimentLinesError = "";
      const ids = new Set(list.map((l) => String(l.line_id || l.id || "")));
      if (state.selectedLineId && list.length && !ids.has(String(state.selectedLineId))) {
        const main = list.find((l) => String(l.line_id || "") === ADR_MAIN_LINE_ID) || list[0];
        if (main) {
          state.selectedLineId = String(main.line_id || main.id || ADR_MAIN_LINE_ID);
          persistSelectedLineId(state.selectedLineId);
        }
      } else if (!state.selectedLineId && list.length) {
        const main = list.find((l) => String(l.line_id || "") === ADR_MAIN_LINE_ID) || list[0];
        if (main) state.selectedLineId = String(main.line_id || main.id || ADR_MAIN_LINE_ID);
      }
      return list;
    } catch (err) {
      state.experimentLinesError = err?.message || "Could not load experiment lines.";
      if (!Array.isArray(state.experimentLines)) state.experimentLines = [];
      return state.experimentLines;
    }
  }

  async function adrFetchLineContext(lineId) {
    const id = String(lineId || adrSelectedLineId());
    try {
      const data = await api(`/api/experiment-lines/${encodeURIComponent(id)}/context`);
      if (data && typeof data === "object") state.lineContextById[id] = data;
      return data;
    } catch {
      return null;
    }
  }

  function adrClosePopovers() {
    state.sessionPopoverOpen = false;
    state.linePopoverOpen = null;
    if (!state.adrPurgeBusy) adrResetPurgeUi();
    if (!state.adrGcBusy) {
      adrResetGcUi();
      state.adrGcOpen = false;
    }
    ["adrSessionPopover", "adrLinePopoverOverview", "adrLinePopoverStep"].forEach((pid) => {
      const el = $(pid);
      if (el) el.classList.add("hidden");
    });
    const sb = $("adrSessionButton");
    if (sb) sb.setAttribute("aria-expanded", "false");
    ["adrLineButtonOverview", "adrLineButtonStep"].forEach((bid) => {
      const b = $(bid);
      if (b) b.setAttribute("aria-expanded", "false");
    });
  }

  function adrRenderSessionButton() {
    const titleEl = $("adrSessionButtonTitle");
    if (titleEl) titleEl.textContent = adrConnectedSessionTitle();
    const pill = $("testingSessionPill");
    if (pill) {
      pill.textContent = `Session: ${adrConnectedSessionTitle()}`;
      pill.title = `Connected Training session ${adrConnectedSessionId()} — this Testing view uses this session's champion model.`;
    }
  }

  function adrLineStatusBadge(status) {
    const s = String(status || "active").toLowerCase();
    const label = s.charAt(0).toUpperCase() + s.slice(1);
    const cls = s === "active" ? "adr-badge is-accent" : s === "completed" ? "adr-badge is-pass" : "adr-badge";
    return `<span class="${cls}">${escapeHtml(label)}</span>`;
  }

  function adrLineOutcomeBadge(outcome) {
    if (!outcome) return "";
    const o = String(outcome).toLowerCase();
    const label = o.charAt(0).toUpperCase() + o.slice(1);
    return `<span class="adr-badge">${escapeHtml(label)}</span>`;
  }

  function adrLineStateClass(status) {
    const s = String(status || "active").toLowerCase();
    if (s === "active") return "is-active";
    if (s === "completed") return "is-complete";
    if (s === "paused") return "is-paused";
    if (s === "archived") return "is-archived";
    return "";
  }

  function adrLineButtonsHtml() {
    const line = adrSelectedLine();
    const title = line ? adrLineTitle(line) : (adrSelectedLineId() === ADR_MAIN_LINE_ID ? "Main" : adrSelectedLineId());
    const status = String(line?.status || "").toLowerCase();
    const statusLabel = status ? status.charAt(0).toUpperCase() + status.slice(1) : "";
    const statusHtml = statusLabel
      ? `<span class="adr-line-btn-dot ${adrLineStateClass(status)}" title="${escapeHtml(statusLabel)}" aria-hidden="true"></span><span class="sr-only">Line status: ${escapeHtml(statusLabel)}</span>`
      : "";
    return `<span class="adr-line-btn-caption">Line</span><strong class="adr-line-btn-title">${escapeHtml(title)}</strong>${statusHtml}<svg class="adr-line-btn-caret" viewBox="0 0 16 16" width="11" height="11" fill="none" aria-hidden="true"><path d="m4.5 6.25 3.5 3.5 3.5-3.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
  }

  function adrSyncLineButtons() {
    const html = adrLineButtonsHtml();
    ["adrLineButtonOverview", "adrLineButtonStep"].forEach((id) => {
      const btn = $(id);
      if (btn && btn.dataset.sig !== html) {
        btn.dataset.sig = html;
        btn.innerHTML = html;
      }
    });
  }

  function adrFilteredLines() {
    const lines = [...(state.experimentLines || [])];
    const q = String(state.lineSearchQuery || "").trim().toLowerCase();
    if (!q) return lines;
    return lines.filter((l) => {
      const hay = `${l.line_id || ""} ${l.title || ""} ${l.goal || ""} ${l.status || ""} ${l.outcome || ""}`.toLowerCase();
      return hay.includes(q);
    });
  }

  function adrSessionMetaHtml(s) {
    const parts = [];
    const rawStep = String(s.current_step || s.currentStep || "");
    if (rawStep) {
      const idx = STEP_ORDER.indexOf(rawStep);
      parts.push(idx >= 0 ? `Step ${idx + 1} · ${SPINE_SHORT_TITLES[rawStep] || rawStep}` : `Step ${rawStep.replaceAll("_", " ")}`);
    } else if (s.is_empty) {
      parts.push("Empty · Step 1");
    }
    const runs = s.completed_runs ?? s.runs_count ?? s.run_count;
    if (runs != null) parts.push(`${Number(runs) || 0} run${Number(runs) === 1 ? "" : "s"}`);
    return parts.join(" · ");
  }

  function adrPositionSessionPopover() {
    const pop = $("adrSessionPopover");
    const btn = $("adrSessionButton");
    if (!pop || !btn || pop.classList.contains("hidden")) return;
    const rect = btn.getBoundingClientRect();
    const margin = 8;
    const width = Math.min(360, Math.max(280, window.innerWidth - margin * 2));
    let left = rect.left;
    if (left + width > window.innerWidth - margin) left = window.innerWidth - margin - width;
    left = Math.max(margin, left);
    const top = rect.bottom + 6;
    pop.style.position = "fixed";
    pop.style.left = `${left}px`;
    pop.style.top = `${top}px`;
    pop.style.right = "auto";
    pop.style.width = `${width}px`;
    pop.style.maxHeight = `${Math.max(180, Math.min(560, window.innerHeight - top - margin))}px`;
  }

  function adrRenderSessionPopover() {
    const pop = $("adrSessionPopover");
    if (!pop) return;
    adrReconcileSessionStorageUi();
    const sessions = state.trainingSessions || [];
    const connectedId = adrConnectedSessionId();
    const rows = sessions.length
      ? sessions.map((s) => {
          const sid = String(s.session_id || s.id || "");
          const title = String(s.title || s.name || sid || "Training session");
          const isCurrent = sid === connectedId || Boolean(s.is_connected);
          const activeJobs = Number(s.active_jobs ?? 0) || 0;
          const archived = String(s.status || "").toLowerCase() === "archived";
          const purgeOpen = state.adrPurgeSessionId === sid && archived && !isCurrent;
          const meta = adrSessionMetaHtml(s);
          const switching = state.adrSwitchingSessionId === sid;
          const pills = [
            archived ? `<span class="adr-pill">Archived</span>` : "",
            isCurrent ? `<span class="adr-pill is-accent">Connected</span>` : "",
            switching ? `<span class="adr-pill is-working"><span class="mini-spinner" aria-hidden="true"></span>Opening…</span>` : "",
            activeJobs > 0 ? `<span class="adr-pill is-working"><span class="mini-spinner" aria-hidden="true"></span>${activeJobs} job${activeJobs === 1 ? "" : "s"}</span>` : "",
          ].filter(Boolean).join("");
          const renameForm = state.adrSessionRenameId === sid ? `
            <form class="adr-inline-edit" data-adr-session-rename-form="${escapeHtml(sid)}">
              <label class="sr-only" for="adrSessionRenameTitle">Session title</label>
              <input type="text" id="adrSessionRenameTitle" value="${escapeHtml(title)}" maxlength="120" required />
              <button type="submit" class="btn btn-primary btn-sm">Save</button>
              <button type="button" class="btn btn-secondary btn-sm" data-adr-session-rename="${escapeHtml(sid)}">Cancel</button>
            </form>` : "";
          return `
            <div class="adr-card${isCurrent ? " is-current" : ""}${archived ? " is-archived" : ""}${switching ? " is-switching" : ""}${purgeOpen ? " is-purge-open" : ""}">
              <button type="button" class="adr-card-main" role="menuitem" data-adr-session-select="${escapeHtml(sid)}" aria-current="${isCurrent ? "true" : "false"}" ${switching ? "disabled" : ""}>
                <span class="adr-card-title-row">
                  <strong class="adr-card-title">${escapeHtml(title)}</strong>
                  <span class="adr-card-pills">${pills}</span>
                </span>
                <span class="adr-card-meta">
                  <span class="mono">${escapeHtml(sid)}</span>${meta ? `<span class="adr-meta-sep">·</span><span>${escapeHtml(meta)}</span>` : ""}
                </span>
              </button>
              <div class="adr-card-foot">
                <span class="adr-card-actions">
                  <button type="button" class="adr-link-btn" data-adr-session-rename="${escapeHtml(sid)}" ${switching ? "disabled" : ""}>Rename</button>
                  <button type="button" class="adr-link-btn" data-adr-session-archive="${escapeHtml(sid)}" data-adr-session-status="${archived ? "active" : "archived"}" ${switching ? "disabled" : ""}>${archived ? "Restore" : "Archive"}</button>
                  ${archived && !isCurrent ? `<button type="button" class="adr-link-btn" data-adr-purge-action="dry_run" data-session-id="${escapeHtml(sid)}" data-mode="dry_run" title="Permanently purge this archived session" ${switching || state.adrPurgeBusy ? "disabled" : ""}>Purge…</button>` : ""}
                </span>
              </div>
              ${renameForm}
              ${purgeOpen ? adrPurgePanelHtml(sid, title) : ""}
            </div>`;
        }).join("")
      : `<p class="adr-empty">No training sessions loaded yet. Connected: <strong>${escapeHtml(adrConnectedSessionTitle())}</strong> <span class="mono">${escapeHtml(connectedId)}</span>.</p>`;
    pop.innerHTML = `
      <div class="adr-pop-head">
        <div class="adr-pop-head-text">
          <div class="adr-pop-title">Training sessions</div>
          <div class="adr-pop-sub">Independent Steps 1–8 workspaces</div>
        </div>
        <span class="adr-count">${sessions.length}</span>
      </div>
      ${state.sessionCatalogError ? `<div class="adr-pop-alert" role="status">${escapeHtml(state.sessionCatalogError)}</div>` : ""}
      <div class="adr-pop-list">${rows}</div>
      <div class="adr-pop-foot">
        ${state.adrNewSessionOpen ? `
          <form class="adr-form" id="adrNewSessionForm">
            <div class="adr-form-title">New empty session</div>
            <label class="adr-field-label" for="adrNewSessionTitle">Session title</label>
            <input type="text" id="adrNewSessionTitle" placeholder="e.g. Pilates reformer pilot" maxlength="120" required value="${escapeHtml(state.adrNewSessionTitle || "")}" />
            <div class="adr-btn-row">
              <button type="submit" class="btn btn-primary btn-sm">Create session</button>
              <button type="button" class="btn btn-secondary btn-sm" data-adr-toggle-new-session aria-expanded="true">Cancel</button>
            </div>
          </form>` : `<button type="button" class="btn btn-secondary btn-sm adr-block-btn" data-adr-toggle-new-session aria-expanded="false">+ New empty session</button>`}
        <p class="adr-pop-hint">Click a session to switch this tab to its own engine. Other sessions keep running; active jobs are never interrupted.</p>
        <p class="adr-pop-hint">Same dataset, new model idea? Fork an <strong>Experiment line</strong> instead.</p>
        <div class="adr-storage-foot">
          <button type="button" class="adr-link-btn" data-adr-gc-action="toggle" data-session-id="${escapeHtml(connectedId)}" data-mode="toggle" aria-expanded="${state.adrGcOpen ? "true" : "false"}">Storage maintenance…</button>
          ${state.adrGcOpen ? adrGcPanelHtml() : ""}
        </div>
      </div>`;
    adrPositionSessionPopover();
  }

  function adrRenderLinePopover(popId) {
    const pop = $(popId);
    if (!pop) return;
    const lines = adrFilteredLines();
    const all = state.experimentLines || [];
    const searchHtml = all.length > 4
      ? `<div class="adr-search">
          <label class="sr-only" for="adrLineSearch">Search lines</label>
          <input type="text" id="adrLineSearch" placeholder="Search lines…" value="${escapeHtml(state.lineSearchQuery || "")}" />
        </div>`
      : "";
    const rows = lines.length
      ? lines.map((l) => {
          const lid = String(l.line_id || l.id || "");
          const isCurrent = lid === adrSelectedLineId();
          const count = adrLineRunCount(lid);
          const base = Array.isArray(l.base_run_ids) && l.base_run_ids.length ? `Forked from ${l.base_run_ids.map((r) => { const n = parseRunNumber(r); return n ? `Run ${n}` : String(r); }).join(" + ")}` : "From-scratch history";
          const goal = String(l.goal || "").trim();
          return `
            <div class="adr-card${isCurrent ? " is-current" : ""}">
              <button type="button" class="adr-card-main" role="menuitem" data-adr-line-select="${escapeHtml(lid)}" aria-current="${isCurrent ? "true" : "false"}">
                <span class="adr-card-title-row">
                  <strong class="adr-card-title">${isCurrent ? `<span class="adr-current-check" aria-hidden="true">✓</span>` : ""}${escapeHtml(l.title || lid)}</strong>
                  <span class="adr-card-pills">${adrLineStatusBadge(l.status)}${adrLineOutcomeBadge(l.outcome)}</span>
                </span>
                <span class="adr-card-meta">${count} run${count === 1 ? "" : "s"}<span class="adr-meta-sep">·</span>${escapeHtml(base)}</span>
                ${goal ? `<span class="adr-card-goal">${escapeHtml(goal)}</span>` : ""}
              </button>
            </div>`;
        }).join("")
      : `<p class="adr-empty">No experiment lines match${state.experimentLinesError ? ` — ${escapeHtml(state.experimentLinesError)}` : ""}.</p>`;
    const draft = state.adrNewLineDraft || { title: "", goal: "", baseRunIds: [], dataMode: "follow_session", rationale: "" };
    const runChecks = (state.trainingRuns || []).map((r) => {
      const checked = (draft.baseRunIds || []).includes(r.run_id) ? " checked" : "";
      const n = parseRunNumber(r.run_id);
      const score = r.metrics?.combined_score ?? r.val_combined_score ?? r.last_val_metrics?.combined_score;
      return `<label class="adr-run-option"><input type="checkbox" name="adrNewLineBase" value="${escapeHtml(r.run_id)}"${checked} /><span class="adr-run-option-text"><strong>Run ${n ?? ""}</strong><small>${escapeHtml(String(r.selected_model || r.run_id || ""))}${score != null ? ` · val ${Number(score).toFixed(2)}` : ""}</small></span></label>`;
    }).join("");
    pop.innerHTML = `
      <div class="adr-pop-head">
        <div class="adr-pop-head-text">
          <div class="adr-pop-title">Experiment lines</div>
          <div class="adr-pop-sub">Shared Steps 1–6 · one test lock</div>
        </div>
        <span class="adr-count">${all.length}</span>
      </div>
      ${searchHtml}
      <div class="adr-pop-list">${rows}</div>
      <div class="adr-pop-foot">
        ${state.adrNewLineOpen ? `
          <form class="adr-form adr-line-form" id="adrNewLineForm">
            <div class="adr-form-title">New experiment line</div>
            <label class="adr-field-label" for="adrNewLineTitle">Title</label>
            <input type="text" id="adrNewLineTitle" placeholder="e.g. Combine early teachers" maxlength="120" required value="${escapeHtml(draft.title || "")}" />
            <label class="adr-field-label" for="adrNewLineGoal">Goal <span class="adr-optional">optional</span></label>
            <input type="text" id="adrNewLineGoal" placeholder="What should this line prove?" value="${escapeHtml(draft.goal || "")}" />
            <div class="adr-field-label">Base runs <span class="adr-optional">optional fork parents</span></div>
            <div class="adr-run-options">${runChecks || `<p class="adr-pop-hint">No runs yet — fork later from Run history.</p>`}</div>
            <label class="adr-field-label" for="adrNewLineDataMode">Data mode</label>
            <select id="adrNewLineDataMode">
              <option value="follow_session"${draft.dataMode !== "pinned" ? " selected" : ""}>Follow session (report drift)</option>
              <option value="pinned"${draft.dataMode === "pinned" ? " selected" : ""}>Pinned (freeze current data)</option>
            </select>
            <label class="adr-field-label" for="adrNewLineRationale">Rationale <span class="adr-optional">optional</span></label>
            <input type="text" id="adrNewLineRationale" placeholder="Why fork this line?" value="${escapeHtml(draft.rationale || "")}" />
            <div class="adr-btn-row">
              <button type="submit" class="btn btn-primary btn-sm">Create line</button>
              <button type="button" class="btn btn-secondary btn-sm" data-adr-toggle-new-line aria-expanded="true">Cancel</button>
            </div>
          </form>` : `
          <div class="adr-btn-row">
            <button type="button" class="btn btn-primary btn-sm" data-adr-toggle-new-line aria-expanded="false">+ New line</button>
            <button type="button" class="btn btn-secondary btn-sm" data-adr-manage-line="${escapeHtml(adrSelectedLineId())}">Manage line…</button>
          </div>`}
        <p class="adr-pop-hint">Line selection is local to this browser and never resets the test lock or budget.</p>
      </div>`;
    const searchInput = pop.querySelector("#adrLineSearch");
    if (searchInput) {
      searchInput.addEventListener("input", () => {
        state.lineSearchQuery = searchInput.value || "";
        const activeId = document.activeElement === searchInput ? "adrLineSearch" : null;
        const selStart = searchInput.selectionStart;
        adrRenderLinePopover(popId);
        if (activeId) {
          const next = $(activeId);
          if (next) { next.focus(); try { next.setSelectionRange(selStart, selStart); } catch {} }
        }
      });
    }
  }

  function adrOpenPopover(kind) {
    adrClosePopovers();
    if (kind === "session") {
      const pop = $("adrSessionPopover");
      const btn = $("adrSessionButton");
      if (!pop) return;
      if (!state.adrPurgeBusy) adrResetPurgeUi();
      if (!state.adrGcBusy) {
        adrResetGcUi();
        state.adrGcOpen = false;
      }
      adrRenderSessionPopover();
      pop.classList.remove("hidden");
      state.sessionPopoverOpen = true;
      if (btn) btn.setAttribute("aria-expanded", "true");
      adrPositionSessionPopover();
      adrFetchSessions().then(() => { if (state.sessionPopoverOpen) adrRenderSessionPopover(); });
      return;
    }
    const isOverview = kind === "line-overview";
    const popId = isOverview ? "adrLinePopoverOverview" : "adrLinePopoverStep";
    const btnId = isOverview ? "adrLineButtonOverview" : "adrLineButtonStep";
    const pop = $(popId);
    const btn = $(btnId);
    if (!pop) return;
    adrRenderLinePopover(popId);
    pop.classList.remove("hidden");
    state.linePopoverOpen = kind;
    if (btn) btn.setAttribute("aria-expanded", "true");
    adrFetchLines().then(() => {
      if (state.linePopoverOpen === kind) adrRenderLinePopover(popId);
      adrSyncLineButtons();
    });
  }

  function adrTogglePopover(kind) {
    const isOpen = kind === "session" ? state.sessionPopoverOpen : state.linePopoverOpen === kind;
    if (isOpen) adrClosePopovers();
    else adrOpenPopover(kind);
  }

  function adrSelectLine(lineId, opts = {}) {
    if (!lineId) return;
    adrSaveStep7DraftFromDom();
    state.selectedLineId = String(lineId);
    persistSelectedLineId(state.selectedLineId);
    state.step7GuardrailError = null;
    adrClosePopovers();
    adrSyncLineButtons();
    fetchPipelineStatus();
    if (!opts.keepDraft) {
      // Drafts are per-line; switching lines must not wipe the other line's typed values.
      const draft = adrStep7Draft(state.selectedLineId);
      if (draft.strategy && draft.strategy !== "from_scratch") {
        // keep strategy per-line; DOM re-render restores it
      }
    }
    if (state.activeTab === "training") renderTheater();
  }

  function adrLineDriftHtml(line) {
    if (!line) return `<p class="adr-empty-card">No line selected.</p>`;
    const mode = String(line.data_mode || "follow_session");
    const snap = line.pinned_snapshot || null;
    const drift = line.drift_summary || line.drift || null;
    const currentVids = (state.index?.videos || []).length;
    const currentLabels = (state.index?.labels || []).length;
    if (mode !== "pinned") {
      return `
        <div class="adr-drift-mode">
          <span class="adr-pill is-accent">Follows session</span>
          <span class="adr-drift-copy">New videos and labels added to the session automatically contribute to this line.</span>
        </div>
        <div class="adr-stat-grid">
          <div class="adr-stat"><span>Session videos</span><strong class="mono">${currentVids}</strong></div>
          <div class="adr-stat"><span>Session labels</span><strong class="mono">${currentLabels}</strong></div>
        </div>`;
    }
    const incomplete = Boolean(drift?.incomplete || snap?.incomplete);
    const warnings = Array.isArray(drift?.warnings) ? drift.warnings : [];
    const addedV = Array.isArray(drift?.added_video_ids) ? drift.added_video_ids.length : 0;
    const removedV = Array.isArray(drift?.removed_video_ids) ? drift.removed_video_ids.length : 0;
    const addedL = Array.isArray(drift?.added_label_ids) ? drift.added_label_ids.length : 0;
    const removedL = Array.isArray(drift?.removed_label_ids) ? drift.removed_label_ids.length : 0;
    const pinnedVids = Array.isArray(snap?.video_ids) ? snap.video_ids.length : 0;
    const pinnedLabels = Array.isArray(snap?.label_ids) ? snap.label_ids.length : 0;
    const testLockChanged = Boolean(drift?.test_lock_changed);
    const poseChanged = Boolean(drift?.pose_model_changed);
    const hasMissing = incomplete || removedV > 0 || removedL > 0;
    const warningsHtml = warnings.length
      ? `<ul class="adr-drift-warnings">${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`
      : "";
    const warnHtml = hasMissing || testLockChanged || poseChanged
      ? `<div class="adr-drift-warn" role="status">
          <strong>${hasMissing ? "Incomplete pinned inputs" : "Pinned context changed"}</strong>
          <span class="adr-drift-warn-copy">${hasMissing
            ? "Some frozen videos or labels are missing from the session, so this line is not fully reproducible."
            : "The test lock or seeing model differs from the frozen snapshot."}</span>
          ${warningsHtml}
        </div>`
      : `<div class="adr-drift-ok"><span class="adr-pill is-pass">In sync</span><span>Matches the pinned snapshot — no missing inputs or lock/model changes.</span></div>`;
    return `
      <div class="adr-drift-mode">
        <span class="adr-pill">Pinned snapshot</span>
        <span class="adr-drift-copy">Contributing inputs were frozen at creation: <strong class="mono">${pinnedVids}</strong> videos · <strong class="mono">${pinnedLabels}</strong> labels. Session now has <strong class="mono">${currentVids}</strong> videos · <strong class="mono">${currentLabels}</strong> labels.</span>
      </div>
      <div class="adr-stat-grid">
        <div class="adr-stat"><span>Added videos</span><strong class="mono">+${addedV}</strong></div>
        <div class="adr-stat"><span>Removed videos</span><strong class="mono">${removedV}</strong></div>
        <div class="adr-stat"><span>Added labels</span><strong class="mono">+${addedL}</strong></div>
        <div class="adr-stat"><span>Removed labels</span><strong class="mono">${removedL}</strong></div>
      </div>
      ${warnHtml}`;
  }

  function adrRenderLineDrawer() {
    const body = $("experimentLineDrawerBody");
    const drawer = $("experimentLineDrawer");
    if (!body || !drawer) return;
    const lineId = state.lineDrawerLineId || adrSelectedLineId();
    const line = adrLineById(lineId);
    const badge = $("adrLineDrawerBadge");
    if (badge) badge.textContent = line ? adrLineTitle(line) : lineId;
    if (state.lineDrawerError && !line) {
      body.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(state.lineDrawerError)}</div><p class="adr-empty-card">Experiment lines are optional — the Main line always exists. Try Refresh in the line menu.</p>`;
      return;
    }
    if (!line) {
      body.innerHTML = `<p class="empty-inline padded-empty">Loading experiment line…</p>`;
      return;
    }
    const brief = line.working_brief || {};
    const briefSummary = String(brief.summary || line.working_brief_summary || "");
    const briefNext = String(brief.next_action || line.next_action || "");
    const decisions = Array.isArray(line.decisions) ? line.decisions : [];
    const lineRuns = adrRunsInLine(lineId);
    const isMain = String(lineId) === ADR_MAIN_LINE_ID;
    const runCount = adrLineRunCount(lineId);
    const canDelete = !isMain && runCount === 0;
    const sessionId = adrConnectedSessionId();
    const title = String(line.title || lineId);
    const contextUri = adrLineContextUri(sessionId, lineId);
    const baseRuns = Array.isArray(line.base_run_ids) ? line.base_run_ids : [];
    const baseRunsHtml = baseRuns.length
      ? baseRuns.map((r) => `<span class="adr-pill mono">${escapeHtml(r)}</span>`).join("")
      : `<span class="adr-muted">None</span>`;
    const runRows = lineRuns.length
      ? lineRuns.map((r) => {
          const n = parseRunNumber(r.run_id);
          const score = Number(r.metrics?.combined_score ?? 0).toFixed(3);
          const status = String(r.status || "archived");
          const statusCls = status === "promoted" ? " is-pass" : "";
          return `<div class="adr-run-row">
            <div class="adr-run-main">
              <strong>Run ${n ?? "—"}</strong>
              <span class="mono adr-muted">${escapeHtml(r.run_id)}</span>
            </div>
            <div class="adr-run-meta">
              <span class="adr-pill${statusCls}">${escapeHtml(status)}</span>
              <span class="adr-run-model">${escapeHtml(String(r.selected_model || "—"))}</span>
              <span class="mono adr-run-score">test ${score}</span>
            </div>
          </div>`;
        }).join("")
      : `<p class="adr-empty-card">No runs in this line yet. Train while this line is selected to record one.</p>`;
    const decisionsHtml = decisions.length
      ? decisions.map((d) => {
          const meta = [];
          if (d.decision_id) meta.push(`<span class="mono">${escapeHtml(d.decision_id)}</span>`);
          if (d.actor) meta.push(`<span>${escapeHtml(d.actor)}</span>`);
          if (d.created_at_ms) meta.push(`<span>${escapeHtml(formatRunStamp(d.created_at_ms))}</span>`);
          const ev = Array.isArray(d.evidence_run_ids) && d.evidence_run_ids.length
            ? `<span class="adr-decision-evidence">Evidence: ${escapeHtml(d.evidence_run_ids.join(", "))}</span>`
            : "";
          return `<div class="adr-decision-card">
            <p class="adr-decision-rationale">${escapeHtml(d.rationale || "")}</p>
            <div class="adr-decision-meta">${meta.join("")}${ev}</div>
          </div>`;
        }).join("")
      : `<p class="adr-empty-card">No decisions recorded yet.</p>`;
    const lifecycleNote = isMain
      ? "The Main line cannot be deleted or removed from the session."
      : runCount > 0
        ? `This line has ${runCount} run${runCount === 1 ? "" : "s"} and can be archived instead of deleted.`
        : "This empty line can be deleted permanently. Session data and runs are untouched.";
    body.innerHTML = `
      <div class="adr-line-drawer">
        <section class="adr-drawer-hero">
          <div class="adr-drawer-hero-top">
            <div class="adr-drawer-hero-title">
              <h3>${escapeHtml(title)}</h3>
              <span class="mono adr-drawer-hero-id">${escapeHtml(lineId)}</span>
            </div>
            <div class="adr-drawer-hero-pills">${adrLineStatusBadge(line.status)}${adrLineOutcomeBadge(line.outcome)}</div>
          </div>
          <div class="adr-drawer-hero-meta">
            <span class="adr-hero-meta-item"><span class="adr-hero-meta-label">Session</span><strong>${escapeHtml(adrConnectedSessionTitle())}</strong></span>
            <span class="adr-hero-meta-item"><span class="adr-hero-meta-label">Base runs</span><span class="adr-hero-meta-values">${baseRunsHtml}</span></span>
          </div>
          <div class="adr-drawer-context-row">
            <code class="adr-drawer-context-uri mono" title="${escapeHtml(contextUri)}">${escapeHtml(contextUri)}</code>
            <button type="button" class="btn btn-secondary btn-sm" data-adr-copy-line-handoff="${escapeHtml(lineId)}">Copy agent handoff</button>
          </div>
        </section>

        <form class="adr-drawer-card" id="adrLineEditForm">
          <div class="adr-drawer-card-head">
            <h3>Goal &amp; working brief</h3>
            <span class="adr-drawer-card-hint">Shared with AI agents</span>
          </div>
          <div class="adr-field">
            <label class="adr-field-label" for="adrLineGoal">Goal</label>
            <textarea id="adrLineGoal" rows="2" spellcheck="false" placeholder="What should this line prove?">${escapeHtml(String(line.goal || ""))}</textarea>
          </div>
          <div class="adr-form-grid-2">
            <div class="adr-field">
              <label class="adr-field-label" for="adrLineStatus">Status</label>
              <select id="adrLineStatus">
                ${["active", "paused", "completed", "archived"].map((s) => `<option value="${s}"${String(line.status || "active") === s ? " selected" : ""}>${s.charAt(0).toUpperCase() + s.slice(1)}</option>`).join("")}
              </select>
            </div>
            <div class="adr-field">
              <label class="adr-field-label" for="adrLineOutcome">Outcome</label>
              <select id="adrLineOutcome">
                <option value=""${!line.outcome ? " selected" : ""}>— None —</option>
                ${["promoted", "rejected", "inconclusive", "superseded"].map((o) => `<option value="${o}"${String(line.outcome || "") === o ? " selected" : ""}>${o.charAt(0).toUpperCase() + o.slice(1)}</option>`).join("")}
              </select>
            </div>
          </div>
          <div class="adr-field">
            <label class="adr-field-label" for="adrLineBriefSummary">Working brief summary</label>
            <textarea id="adrLineBriefSummary" rows="2" spellcheck="false">${escapeHtml(briefSummary)}</textarea>
          </div>
          <div class="adr-field">
            <label class="adr-field-label" for="adrLineBriefNext">Next action</label>
            <textarea id="adrLineBriefNext" rows="2" spellcheck="false">${escapeHtml(briefNext)}</textarea>
          </div>
          <div class="adr-drawer-actions">
            <button type="submit" class="btn btn-primary btn-sm">Save line</button>
            <span class="adr-drawer-actions-note">Changes are recorded in Activity.</span>
          </div>
        </form>

        <section class="adr-drawer-card">
          <div class="adr-drawer-card-head">
            <h3>Data drift</h3>
            <span class="adr-drawer-card-hint">Read-only</span>
          </div>
          ${adrLineDriftHtml(line)}
        </section>

        <section class="adr-drawer-card">
          <div class="adr-drawer-card-head">
            <h3>Runs in this line</h3>
            <span class="adr-count">${lineRuns.length}</span>
          </div>
          <div class="adr-run-list">${runRows}</div>
        </section>

        <section class="adr-drawer-card">
          <div class="adr-drawer-card-head">
            <h3>Decisions</h3>
            <span class="adr-drawer-card-hint">Append-only</span>
          </div>
          <div class="adr-decision-list">${decisionsHtml}</div>
          <form class="adr-decision-add" id="adrLineDecisionForm">
            <label class="sr-only" for="adrLineDecisionRationale">Add a decision</label>
            <textarea id="adrLineDecisionRationale" rows="2" spellcheck="false" placeholder="What was decided, and on what evidence?" required></textarea>
            <div class="adr-drawer-actions">
              <button type="submit" class="btn btn-secondary btn-sm">Record decision</button>
            </div>
          </form>
        </section>

        <section class="adr-drawer-card adr-drawer-card-danger">
          <div class="adr-drawer-card-head">
            <h3>Lifecycle</h3>
          </div>
          <div class="adr-drawer-lifecycle">
            <p class="adr-drawer-lifecycle-note">${escapeHtml(lifecycleNote)}</p>
            <div class="adr-drawer-actions">
              ${String(line.status || "") !== "archived"
                ? `<button type="button" class="btn btn-secondary btn-sm" data-adr-line-archive="${escapeHtml(lineId)}">Archive line</button>`
                : `<button type="button" class="btn btn-secondary btn-sm" data-adr-line-restore="${escapeHtml(lineId)}">Restore line</button>`}
              ${canDelete ? `<button type="button" class="btn btn-secondary btn-sm adr-danger-btn" id="adrLineDeleteBtn" data-adr-line-delete="${escapeHtml(lineId)}">Delete line</button>` : ""}
            </div>
          </div>
        </section>
      </div>`;
  }

  function adrSetLineDrawerOpen(open, lineId) {
    const next = Boolean(open);
    state.lineDrawerOpen = next;
    if (lineId) state.lineDrawerLineId = String(lineId);
    const drawer = $("experimentLineDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", next);
      drawer.setAttribute("aria-hidden", String(!next));
    }
    if (next) {
      if (state.activityDrawerOpen) setActivityDrawerOpen(false);
      if (state.showTechDetails) {
        state.showTechDetails = false;
        $("panel-training")?.classList.remove("show-tech-details");
        $("techDetailsPanel")?.classList.remove("is-open");
        $("techDetailsPanel")?.setAttribute("aria-hidden", "true");
        $("btnToggleTechDetails")?.setAttribute("aria-pressed", "false");
        $("btnToggleTechDetails")?.classList.remove("is-following");
      }
      if (state.calibrationDrawerOpen) setCalibrationDrawerOpen(false);
      if (state.clipInspector?.open) setClipInspectorOpen(false);
      closeHandoffAndTakeoverDrawers();
      state.lineDrawerError = "";
      adrRenderLineDrawer();
      adrFetchLineContext(state.lineDrawerLineId).then(() => {
        if (state.lineDrawerOpen) adrRenderLineDrawer();
      });
      adrFetchLines().then(() => {
        if (state.lineDrawerOpen) adrRenderLineDrawer();
      });
    }
    syncStudioBackdrop();
  }

  async function adrApi(path, opts = {}) {
    return api(path, opts);
  }

  async function adrCreateSession(title) {
    const res = await adrApi("/api/training-sessions", { method: "POST", body: JSON.stringify({ title: String(title || "").trim() }) });
    const record = res?.session || res?.training_session || res;
    const message = `Created session “${String(record?.title || title || "")}”. Click it to switch.`;
    state.adrNewSessionResult = null;
    state.adrNewSessionOpen = false;
    state.adrNewSessionTitle = "";
    await adrFetchSessions();
    adrRenderSessionPopover();
    showToast(message, "ok");
    return res;
  }

  async function adrPatchSession(sessionId, patch) {
    const res = await adrApi(`/api/training-sessions/${encodeURIComponent(sessionId)}`, { method: "PATCH", body: JSON.stringify(patch) });
    await adrFetchSessions();
    adrRenderSessionPopover();
    return res;
  }

  // ADR-047 follow-up: guarded session purge + catalog storage maintenance in the session popover.
  function adrStoragePatchValidationError(patch) {
    if (!patch || typeof patch !== "object" || Array.isArray(patch)) {
      return "Storage action payload must be an object.";
    }
    const keys = Object.keys(patch);
    const allowed = new Set(["purge", "purge_confirm", "maintenance", "title", "status", "notes"]);
    const unknown = keys.filter((key) => !allowed.has(key));
    if (unknown.length) return `Unsupported session update field(s): ${unknown.join(", ")}.`;
    const storageKeys = keys.filter((key) => key === "purge" || key === "purge_confirm" || key === "maintenance");
    const editKeys = keys.filter((key) => key === "title" || key === "status" || key === "notes");
    if (!storageKeys.length) return "Missing purge or maintenance storage action.";
    if (editKeys.length) return "Storage actions cannot be mixed with title, status, or notes.";
    if (keys.includes("purge") && keys.includes("maintenance")) {
      return "Choose either a session purge or catalog storage maintenance, not both.";
    }
    if (keys.includes("purge") && !["dry_run", "apply"].includes(patch.purge)) {
      return "Purge mode must be dry_run or apply.";
    }
    if (keys.includes("maintenance") && !["dry_run", "apply"].includes(patch.maintenance)) {
      return "Maintenance mode must be dry_run or apply.";
    }
    if (keys.includes("purge_confirm") && patch.purge !== "apply") {
      return "purge_confirm is only allowed with purge \"apply\".";
    }
    if (patch.purge === "apply" && (typeof patch.purge_confirm !== "string" || !patch.purge_confirm.trim())) {
      return "Enter the exact session id to confirm purge apply.";
    }
    return "";
  }

  async function adrPatchSessionStorage(sessionId, patch) {
    const invalid = adrStoragePatchValidationError(patch);
    if (invalid) throw new Error(invalid);
    const sid = String(sessionId || "").trim();
    if (!sid) throw new Error("Missing training session id.");
    return adrApi(`/api/training-sessions/${encodeURIComponent(sid)}`, { method: "PATCH", body: JSON.stringify(patch) });
  }

  function adrStorageReportFrom(payload, key) {
    if (!payload || typeof payload !== "object") return null;
    for (const node of [payload, payload.data, payload.report]) {
      if (!node || typeof node !== "object") continue;
      const report = node[key];
      if (report && typeof report === "object" && !Array.isArray(report)) return report;
    }
    return null;
  }

  function adrStorageErrorText(err, fallback = "Request failed.") {
    const body = err && typeof err.data === "object" && err.data ? err.data : {};
    const rawError = body.error ?? body.message ?? err?.message ?? fallback;
    let message = typeof rawError === "string"
      ? rawError
      : rawError && typeof rawError === "object"
        ? JSON.stringify(rawError)
        : String(rawError || fallback);
    const code = String(body.reason_code || body.details?.reason_code || "");
    if (code && !message.includes(code)) message = `${message} (${code})`;
    return message;
  }

  function adrStorageBlockers(report) {
    return report && Array.isArray(report.blockers) ? report.blockers : [];
  }

  function adrStorageBlockersHtml(blockers) {
    const list = Array.isArray(blockers) ? blockers : [];
    if (!list.length) return "";
    return `<ul class="adr-storage-list">${list.map((blocker) => {
      if (typeof blocker === "string") return `<li>${escapeHtml(blocker)}</li>`;
      const kind = String(blocker?.kind || "").trim();
      const message = String(blocker?.message || "").trim();
      const path = String(blocker?.path || "").trim();
      const sid = String(blocker?.session_id || "").trim();
      const detail = path || sid;
      return `<li>${kind ? `<strong class="mono">${escapeHtml(kind)}</strong> — ` : ""}${escapeHtml(message || kind || "Blocked.")}${detail ? ` <span class="mono">(${escapeHtml(detail)})</span>` : ""}</li>`;
    }).join("")}</ul>`;
  }

  function adrStorageReasonLabel(reason) {
    const labels = {
      hardlink_nlink_gt_1: "hardlinked files (nlink > 1)",
      modified_at_or_after_advisory_start: "modified while scanning",
      mtime_unavailable: "modification time unavailable",
      symlink_refused: "symlinks refused",
      unsafe_mark_name: "unexpected store names ignored",
      unsafe_non_utf8_name: "non-UTF-8 names ignored",
      metadata_error: "unreadable metadata",
      not_regular_file: "non-regular files ignored",
    };
    const key = String(reason || "other");
    return labels[key] || key.replaceAll("_", " ");
  }

  function adrStorageReasonSummary(entries) {
    const counts = new Map();
    (Array.isArray(entries) ? entries : []).forEach((entry) => {
      const reason = String(entry?.reason || "other");
      counts.set(reason, (counts.get(reason) || 0) + 1);
    });
    if (!counts.size) return "";
    return [...counts.entries()]
      .map(([reason, count]) => `${count} ${adrStorageReasonLabel(reason)}`)
      .join(", ");
  }

  function adrPurgeApplyReady(sessionId, report, confirmText) {
    const sid = String(sessionId || "");
    if (!sid || !report || typeof report !== "object") return false;
    const reportSid = String(report.session_id || "");
    if (reportSid && reportSid !== sid) return false;
    if (report.dry_run === false || report.purged === true || report.applied === true) return false;
    if (adrStorageBlockers(report).length > 0) return false;
    if (Array.isArray(report.errors) && report.errors.length > 0) return false;
    return String(confirmText ?? "").trim() === sid;
  }

  function adrGcApplyReady(sessionId, report, connectedId, errorText) {
    const sid = String(sessionId || "");
    if (!sid || sid !== String(connectedId || "")) return false;
    if (String(errorText || "").trim()) return false;
    if (!report || typeof report !== "object") return false;
    if (report.dry_run !== true || report.applied === true || report.purged === true) return false;
    if (adrStorageBlockers(report).length > 0) return false;
    if (Array.isArray(report.errors) && report.errors.length > 0) return false;
    if (report.reason_code) return false;
    return true;
  }

  function adrResetPurgeUi() {
    state.adrPurgeSessionId = null;
    state.adrPurgeReport = null;
    state.adrPurgeConfirmInput = "";
    state.adrPurgeError = "";
  }

  function adrResetGcUi() {
    state.adrGcSessionId = null;
    state.adrGcReport = null;
    state.adrGcError = "";
  }

  function adrReconcileSessionStorageUi() {
    const sessions = state.trainingSessions || [];
    const connectedId = adrConnectedSessionId();
    if (state.adrPurgeSessionId) {
      const sid = state.adrPurgeSessionId;
      const row = sessions.find((s) => String(s.session_id || s.id || "") === sid);
      const isCurrent = sid === connectedId || Boolean(row?.is_connected);
      const archived = String(row?.status || "").toLowerCase() === "archived";
      if (!row || !archived || isCurrent) adrResetPurgeUi();
    }
    if (state.adrPurgeSessionId && state.adrPurgeReport) {
      const reportSid = String(state.adrPurgeReport.session_id || "");
      if (reportSid && reportSid !== state.adrPurgeSessionId) {
        state.adrPurgeReport = null;
        state.adrPurgeConfirmInput = "";
        state.adrPurgeError = "";
      }
    }
    if (state.adrGcSessionId && state.adrGcSessionId !== connectedId) adrResetGcUi();
  }

  function adrPurgePanelHtml(sid, fallbackTitle) {
    const report = state.adrPurgeSessionId === sid && state.adrPurgeReport && typeof state.adrPurgeReport === "object"
      ? state.adrPurgeReport
      : null;
    const busy = Boolean(state.adrPurgeBusy);
    const error = state.adrPurgeSessionId === sid ? String(state.adrPurgeError || "") : "";
    const title = String(report?.title || fallbackTitle || sid || "Training session");
    const reportSid = String(report?.session_id || sid || "");
    const blockers = adrStorageBlockers(report);
    const errors = report && Array.isArray(report.errors) ? report.errors : [];
    const ready = adrPurgeApplyReady(sid, report, state.adrPurgeConfirmInput);
    const locked = Boolean(report && report.test_split_locked);
    const recordOnly = Boolean(report && (report.record_only === true || report.target_dir_exists === false));
    const dataDir = report ? String(report.data_dir || "") : "";
    const confirmDisabled = busy || !report || blockers.length > 0 || errors.length > 0;
    return `
      <div class="adr-storage-panel" data-adr-purge-panel="${escapeHtml(sid)}">
        <div class="adr-storage-title">
          <span>Purge archived session</span>
          <button type="button" class="adr-link-btn" data-adr-purge-action="cancel" data-session-id="${escapeHtml(sid)}" data-mode="cancel" ${busy ? "disabled" : ""}>Close</button>
        </div>
        <p class="adr-storage-fact"><strong>${escapeHtml(title)}</strong> <span class="mono">${escapeHtml(reportSid)}</span></p>
        ${busy && !report ? `<p class="adr-storage-hint">Running a dry run — checking the archived workspace…</p>` : ""}
        ${!busy && !report && !error ? `<p class="adr-storage-hint">Run a dry run to preview what will be removed.</p>` : ""}
        ${report ? `
          ${locked
            ? `<p class="adr-storage-warn">Test split is locked. The locked test budget applies within this session; the whole archived workspace is being removed.</p>`
            : `<p class="adr-storage-hint">Test split is not locked.</p>`}
          ${recordOnly
            ? `<p class="adr-storage-fact">Only the catalog record remains; no session folder was found on disk.</p>`
            : `<p class="adr-storage-fact">Removes this session's folder and catalog record. Shared global media and caches are not removed here.</p>`}
          ${dataDir ? `<p class="adr-storage-hint">Folder: <span class="mono">${escapeHtml(dataDir)}</span></p>` : ""}
          ${blockers.length ? `<p class="adr-storage-warn">Purge blocked — resolve these before applying:</p>${adrStorageBlockersHtml(blockers)}` : ""}
          ${errors.length ? `<div class="adr-pop-alert" role="alert">${escapeHtml(errors.map(String).join(" "))}</div>` : ""}
        ` : ""}
        ${error ? `<div class="adr-pop-alert" role="alert">${escapeHtml(error)}</div>` : ""}
        <form class="adr-storage-form" data-adr-purge-apply-form="${escapeHtml(sid)}">
          <label class="adr-field-label" for="adr-purge-confirm-input">Type <span class="mono">${escapeHtml(reportSid)}</span> to confirm permanent removal</label>
          <input type="text" id="adr-purge-confirm-input" data-adr-purge-confirm-input="${escapeHtml(sid)}" value="${escapeHtml(state.adrPurgeConfirmInput || "")}" autocomplete="off" spellcheck="false" ${confirmDisabled ? "disabled" : ""} />
          <div class="adr-storage-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-adr-purge-action="dry_run" data-session-id="${escapeHtml(sid)}" data-mode="dry_run" ${busy ? "disabled" : ""}>Dry run</button>
            <button type="submit" class="btn btn-sm adr-danger-btn" data-adr-purge-action="apply" data-session-id="${escapeHtml(sid)}" data-mode="apply" ${ready && !busy ? "" : "disabled"}>Purge archived session</button>
          </div>
        </form>
      </div>`;
  }

  function adrGcPanelHtml() {
    const sid = adrConnectedSessionId();
    const report = state.adrGcSessionId === sid && state.adrGcReport && typeof state.adrGcReport === "object"
      ? state.adrGcReport
      : null;
    const busy = Boolean(state.adrGcBusy);
    const error = state.adrGcSessionId === sid ? String(state.adrGcError || "") : "";
    const blockers = adrStorageBlockers(report);
    const canApply = adrGcApplyReady(state.adrGcSessionId, report, sid, error);
    let details = "";
    if (report) {
      const candidates = Array.isArray(report.candidates) ? report.candidates : [];
      const skipped = Array.isArray(report.skipped) ? report.skipped : [];
      const ignored = Array.isArray(report.ignored_entries) ? report.ignored_entries : [];
      const orphans = Array.isArray(report.orphan_session_dirs) ? report.orphan_session_dirs : [];
      const swept = Array.isArray(report.swept) ? report.swept : [];
      const warnings = Array.isArray(report.warnings) ? report.warnings : [];
      const errors = Array.isArray(report.errors) ? report.errors : [];
      const skippedSummary = adrStorageReasonSummary(skipped);
      const ignoredSummary = adrStorageReasonSummary(ignored);
      const applied = report.applied === true;
      details = `
        ${applied
          ? `<p class="adr-storage-fact"><strong>Cleanup complete</strong> — swept ${swept.length} unreferenced file${swept.length === 1 ? "" : "s"}. Candidates scanned: ${candidates.length}.</p>`
          : report.dry_run === true
            ? `<p class="adr-storage-fact">Would clean <strong>${candidates.length}</strong> unreferenced file${candidates.length === 1 ? "" : "s"}.</p>`
            : `<p class="adr-storage-fact">Cleanup was not applied.</p>`}
        ${report.reason_code ? `<p class="adr-storage-warn">Reason: <span class="mono">${escapeHtml(report.reason_code)}</span></p>` : ""}
        ${blockers.length ? `<p class="adr-storage-warn">Blocked — resolve these before applying cleanup:</p>${adrStorageBlockersHtml(blockers)}` : ""}
        <p class="adr-storage-hint">Skipped safely: ${skipped.length}${skippedSummary ? ` (${escapeHtml(skippedSummary)})` : ""}.</p>
        <p class="adr-storage-hint">Ignored entries: ${ignored.length}${ignoredSummary ? ` (${escapeHtml(ignoredSummary)})` : ""}.</p>
        <p class="adr-storage-hint">Orphan session directories: ${orphans.length} (reported only; not auto-deleted).</p>
        ${warnings.length ? `<ul class="adr-storage-list">${warnings.map((warning) => `<li>${escapeHtml(warning)}</li>`).join("")}</ul>` : ""}
        ${errors.length ? `<div class="adr-pop-alert" role="alert">${escapeHtml(errors.map(String).join(" "))}</div>` : ""}
        ${report.dry_run === true && !blockers.length && !errors.length && !report.reason_code ? `<p class="adr-storage-hint">Clean dry run ready — Apply cleanup is enabled.</p>` : ""}`;
    }
    return `
      <div class="adr-storage-panel" id="adr-storage-maint-panel">
        <p class="adr-storage-hint">Cleans only unreferenced global media and dot-cache files after running jobs settle. Models are not swept; session folders are not deleted.</p>
        <div class="adr-storage-actions">
          <button type="button" class="btn btn-secondary btn-sm" data-adr-gc-action="dry_run" data-session-id="${escapeHtml(sid)}" data-mode="dry_run" ${busy ? "disabled" : ""}>Dry run</button>
          <button type="button" class="btn btn-sm adr-danger-btn" data-adr-gc-action="apply" data-session-id="${escapeHtml(sid)}" data-mode="apply" title="Run a clean dry run first" ${canApply && !busy ? "" : "disabled"}>Apply cleanup</button>
        </div>
        ${busy ? `<p class="adr-storage-hint">Working on catalog storage…</p>` : ""}
        ${error ? `<div class="adr-pop-alert" role="alert">${escapeHtml(error)}</div>` : ""}
        ${details || (!busy && !error ? `<p class="adr-storage-hint">Run Dry run to preview unreferenced files before cleaning.</p>` : "")}
      </div>`;
  }

  function adrHandlePurgeConfirmInput(el) {
    if (!el) return;
    const sid = String(el.dataset?.adrPurgeConfirmInput || "");
    if (!sid || sid !== state.adrPurgeSessionId) return;
    state.adrPurgeConfirmInput = el.value || "";
    adrSyncPurgeApplyButton();
  }

  function adrSyncPurgeApplyButton() {
    const pop = $("adrSessionPopover");
    if (!pop) return;
    const sid = String(state.adrPurgeSessionId || "");
    const ready = !state.adrPurgeBusy && adrPurgeApplyReady(sid, state.adrPurgeReport, state.adrPurgeConfirmInput);
    pop.querySelectorAll('[data-adr-purge-action="apply"]').forEach((btn) => {
      if (String(btn.dataset.sessionId || "") === sid) btn.disabled = !ready;
    });
  }

  function adrSyncPurgeConfirmFromDom(sid) {
    const pop = $("adrSessionPopover");
    if (!pop) return;
    const inputEl = pop.querySelector("[data-adr-purge-confirm-input]");
    if (inputEl && String(inputEl.dataset.adrPurgeConfirmInput || "") === String(sid || "")) {
      state.adrPurgeConfirmInput = inputEl.value || "";
    }
  }

  async function adrStartPurgeDryRun(sessionId) {
    const sid = String(sessionId || "").trim();
    if (!sid || state.adrPurgeBusy) return;
    const row = (state.trainingSessions || []).find((s) => String(s.session_id || s.id || "") === sid);
    const isCurrent = sid === adrConnectedSessionId() || Boolean(row?.is_connected);
    if (!row || String(row?.status || "").toLowerCase() !== "archived" || isCurrent) {
      showToast("Only archived, non-connected sessions can be purged.", "error");
      return;
    }
    if (state.adrPurgeSessionId !== sid) {
      adrResetPurgeUi();
      state.adrPurgeSessionId = sid;
    } else {
      state.adrPurgeReport = null;
      state.adrPurgeConfirmInput = "";
    }
    state.adrPurgeError = "";
    state.adrPurgeBusy = true;
    if (state.sessionPopoverOpen) adrRenderSessionPopover();
    try {
      const res = await adrPatchSessionStorage(sid, { purge: "dry_run" });
      if (state.adrPurgeSessionId !== sid) return;
      const report = adrStorageReportFrom(res, "purge");
      if (!report) {
        state.adrPurgeError = "Dry run did not return a purge report.";
        showToast(`Purge dry run failed: ${state.adrPurgeError}`, "error");
      } else {
        state.adrPurgeReport = report;
        if (report.dry_run === false) state.adrPurgeError = "Purge dry run did not return a dry-run report.";
      }
    } catch (err) {
      if (state.adrPurgeSessionId === sid) {
        const errReport = adrStorageReportFrom(err?.data, "purge");
        if (errReport && adrStorageBlockers(errReport).length) state.adrPurgeReport = errReport;
        state.adrPurgeError = adrStorageErrorText(err, "Purge dry run failed.");
        showToast(`Purge dry run failed: ${state.adrPurgeError}`, "error");
      }
    } finally {
      state.adrPurgeBusy = false;
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
    }
  }

  async function adrSubmitPurgeApply(sessionId) {
    if (state.adrPurgeBusy) return;
    const sid = String(sessionId || "").trim();
    adrSyncPurgeConfirmFromDom(sid);
    if (!sid || sid !== state.adrPurgeSessionId) {
      const message = "Purge target changed — run Dry run again.";
      state.adrPurgeError = message;
      showToast(message, "error");
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
      return;
    }
    const blockers = adrStorageBlockers(state.adrPurgeReport);
    if (!adrPurgeApplyReady(sid, state.adrPurgeReport, state.adrPurgeConfirmInput)) {
      let message = "Purge is not ready — run Dry run again.";
      if (!state.adrPurgeReport) message = "Run a purge dry run first.";
      else if (blockers.length) message = "Purge is blocked — resolve the blockers before applying.";
      else if (state.adrPurgeReport.purged === true || state.adrPurgeReport.applied === true || state.adrPurgeReport.dry_run === false) {
        message = "No dry-run preview is active — run Dry run again.";
      } else if (String(state.adrPurgeConfirmInput || "").trim() !== sid) {
        message = `Type the exact session id (${sid}) to confirm purge.`;
      } else if (Array.isArray(state.adrPurgeReport.errors) && state.adrPurgeReport.errors.length) {
        message = "Purge dry run reported errors — resolve them or run Dry run again.";
      }
      state.adrPurgeError = message;
      showToast(message, "error");
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
      return;
    }
    const confirmText = String(state.adrPurgeConfirmInput || "").trim();
    const previewTitle = String(state.adrPurgeReport?.title || sid);
    state.adrPurgeError = "";
    state.adrPurgeBusy = true;
    if (state.sessionPopoverOpen) adrRenderSessionPopover();
    try {
      const res = await adrPatchSessionStorage(sid, { purge: "apply", purge_confirm: confirmText });
      const report = adrStorageReportFrom(res, "purge");
      const purged = res?.purged === true || report?.purged === true;
      if (purged) {
        const title = String(report?.title || previewTitle || sid);
        state.adrPurgeBusy = false;
        adrResetPurgeUi();
        showToast(`Purged archived session “${title}” (${sid}).`, "ok");
        await adrFetchSessions();
        adrRenderSessionButton();
        return;
      }
      if (report) state.adrPurgeReport = report;
      const reason = report?.reason_code ? ` (${report.reason_code})` : "";
      state.adrPurgeError = adrStorageBlockers(report).length
        ? "Purge was blocked — review the blockers above."
        : `Server did not confirm purge${reason}.`;
      showToast(`Could not purge session: ${state.adrPurgeError}`, "error");
    } catch (err) {
      if (state.adrPurgeSessionId === sid) {
        const errReport = adrStorageReportFrom(err?.data, "purge");
        if (errReport && adrStorageBlockers(errReport).length) state.adrPurgeReport = errReport;
        state.adrPurgeError = adrStorageErrorText(err, "Purge failed.");
        showToast(`Could not purge session: ${state.adrPurgeError}`, "error");
      }
    } finally {
      state.adrPurgeBusy = false;
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
    }
  }

  function adrCancelPurgeUi() {
    if (state.adrPurgeBusy) return;
    adrResetPurgeUi();
    if (state.sessionPopoverOpen) adrRenderSessionPopover();
  }

  async function adrRunGcDryRun() {
    if (state.adrGcBusy) return;
    const sid = adrConnectedSessionId();
    if (!sid) {
      showToast("No connected training session found for storage maintenance.", "error");
      return;
    }
    state.adrGcOpen = true;
    state.adrGcSessionId = sid;
    state.adrGcError = "";
    state.adrGcBusy = true;
    if (state.sessionPopoverOpen) adrRenderSessionPopover();
    try {
      const res = await adrPatchSessionStorage(sid, { maintenance: "dry_run" });
      if (state.adrGcSessionId !== sid) return;
      const report = adrStorageReportFrom(res, "maintenance");
      if (!report) throw new Error("Dry run did not return a maintenance report.");
      state.adrGcReport = report;
    } catch (err) {
      if (state.adrGcSessionId === sid) {
        const errReport = adrStorageReportFrom(err?.data, "maintenance");
        if (errReport) state.adrGcReport = errReport;
        state.adrGcError = adrStorageErrorText(err, "Storage dry run failed.");
        showToast(`Storage dry run failed: ${state.adrGcError}`, "error");
      }
    } finally {
      state.adrGcBusy = false;
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
    }
  }

  async function adrRunGcApply() {
    if (state.adrGcBusy) return;
    const sid = adrConnectedSessionId();
    if (!sid) {
      showToast("No connected training session found for storage maintenance.", "error");
      return;
    }
    if (!adrGcApplyReady(state.adrGcSessionId, state.adrGcReport, sid, state.adrGcError)) {
      const message = state.adrGcError
        ? state.adrGcError
        : adrStorageBlockers(state.adrGcReport).length
          ? "Storage cleanup is blocked — resolve the blockers and run Dry run again."
          : "Run a clean Dry run before applying storage cleanup.";
      state.adrGcError = message;
      showToast(message, "error");
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
      return;
    }
    state.adrGcOpen = true;
    state.adrGcError = "";
    state.adrGcBusy = true;
    if (state.sessionPopoverOpen) adrRenderSessionPopover();
    try {
      const res = await adrPatchSessionStorage(sid, { maintenance: "apply" });
      if (state.adrGcSessionId && state.adrGcSessionId !== sid) return;
      const responseReport = res?.maintenance && typeof res.maintenance === "object" ? res.maintenance : null;
      const report = adrStorageReportFrom(res, "maintenance") || responseReport;
      const applied = responseReport?.applied === true || report?.applied === true;
      if (applied) {
        state.adrGcSessionId = sid;
        state.adrGcReport = report || { dry_run: false, applied: true, swept: [] };
        state.adrGcError = "";
        const sweptCount = Array.isArray(report?.swept) ? report.swept.length : 0;
        showToast(`Storage cleanup complete — swept ${sweptCount} unreferenced file${sweptCount === 1 ? "" : "s"}.`, "ok");
        await adrFetchSessions();
        refreshIndex();
      } else {
        if (report) state.adrGcReport = report;
        const reason = report?.reason_code ? ` (${report.reason_code})` : "";
        state.adrGcError = `Cleanup was not applied${reason}. Review blockers and run Dry run again.`;
        showToast(`Storage cleanup failed: ${state.adrGcError}`, "error");
      }
    } catch (err) {
      if (state.adrGcSessionId === sid || !state.adrGcSessionId) {
        const errReport = adrStorageReportFrom(err?.data, "maintenance");
        if (errReport) state.adrGcReport = errReport;
        state.adrGcError = adrStorageErrorText(err, "Storage cleanup failed.");
        showToast(`Storage cleanup failed: ${state.adrGcError}`, "error");
      }
    } finally {
      state.adrGcBusy = false;
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
    }
  }

  function adrHandlePurgeActionEl(el) {
    if (!el) return;
    const action = String(el.dataset.adrPurgeAction || "");
    const sid = String(el.dataset.sessionId || "");
    if (action === "open" || action === "dry_run") {
      adrStartPurgeDryRun(sid);
      return;
    }
    if (action === "apply") {
      adrSubmitPurgeApply(sid);
      return;
    }
    if (action === "cancel") adrCancelPurgeUi();
  }

  function adrHandleGcActionEl(el) {
    if (!el) return;
    const action = String(el.dataset.adrGcAction || "");
    if (action === "toggle") {
      state.adrGcOpen = !state.adrGcOpen;
      adrReconcileSessionStorageUi();
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
      return;
    }
    const sid = String(el.dataset.sessionId || adrConnectedSessionId());
    const connectedId = adrConnectedSessionId();
    if (sid !== connectedId) {
      state.adrGcError = "Connected session changed — reopen Storage maintenance and run a new Dry run.";
      showToast(state.adrGcError, "error");
      adrReconcileSessionStorageUi();
      if (state.sessionPopoverOpen) adrRenderSessionPopover();
      return;
    }
    if (action === "dry_run") adrRunGcDryRun();
    else if (action === "apply") adrRunGcApply();
  }

  async function adrSwitchSession(sessionId) {
    const sid = String(sessionId || "");
    if (!sid || state.adrSwitchingSessionId) return;
    if (sid === adrConnectedSessionId()) {
      adrClosePopovers();
      return;
    }
    state.adrSwitchingSessionId = sid;
    adrRenderSessionPopover();
    try {
      const res = await api(`/api/training-sessions/${encodeURIComponent(sid)}/open`, {
        method: "POST",
        body: "{}",
      });
      let port = Number(res?.port || 0);
      if (!port && res?.url) {
        try { port = Number(new URL(res.url).port || 0); } catch {}
      }
      const hostname = location.hostname || "127.0.0.1";
      const hostForUrl = hostname.includes(":") && !hostname.startsWith("[") ? `[${hostname}]` : hostname;
      const targetUrl = `${location.protocol}//${hostForUrl}${port ? `:${port}` : ""}${location.hash || ""}`;
      showToast(`Switching to ${res?.session?.title || sid}…`, "info");
      window.location.href = targetUrl;
    } catch (err) {
      state.adrSwitchingSessionId = null;
      adrRenderSessionPopover();
      showToast(`Could not switch session: ${err.message}`, "error");
    }
  }

  async function adrCreateLine(draft) {
    const body = {
      title: String(draft.title || "").trim(),
      goal: String(draft.goal || "").trim(),
      base_run_ids: Array.isArray(draft.baseRunIds) ? draft.baseRunIds.filter(Boolean) : [],
      data_mode: draft.dataMode === "pinned" ? "pinned" : "follow_session",
    };
    const rationale = String(draft.rationale || "").trim();
    if (rationale) body.rationale = rationale;
    const res = await adrApi("/api/experiment-lines", { method: "POST", body: JSON.stringify(body) });
    const line = res?.line || res?.experiment_line || res;
    const newId = String(line?.line_id || line?.id || "");
    state.adrNewLineOpen = false;
    state.adrNewLineDraft = { title: "", goal: "", baseRunIds: [], dataMode: "follow_session", rationale: "" };
    await adrFetchLines();
    if (newId) adrSelectLine(newId);
    else if (state.linePopoverOpen) adrRenderLinePopover(state.linePopoverOpen === "line-overview" ? "adrLinePopoverOverview" : "adrLinePopoverStep");
    showToast(`Experiment line “${String(line?.title || body.title)}” created${newId ? ` (${newId})` : ""} — it shares Steps 1–6 and did not reset the test lock/budget.`, "ok");
    return res;
  }

  async function adrPatchLine(lineId, patch) {
    const res = await adrApi(`/api/experiment-lines/${encodeURIComponent(lineId)}`, { method: "PATCH", body: JSON.stringify(patch) });
    await adrFetchLines();
    adrRenderLineDrawer();
    adrSyncLineButtons();
    return res;
  }

  async function adrAppendDecision(lineId, rationale) {
    const text = String(rationale || "").trim();
    if (!text) return null;
    try {
      const res = await adrApi(`/api/experiment-lines/${encodeURIComponent(lineId)}/decisions`, { method: "POST", body: JSON.stringify({ rationale: text }) });
      await adrFetchLines();
      adrRenderLineDrawer();
      return res;
    } catch (err) {
      // Fallback to PATCH decision_rationale if the decisions endpoint is unavailable.
      if (err?.status === 404 || err?.status === 405) {
        return adrPatchLine(lineId, { decision_rationale: text });
      }
      throw err;
    }
  }

  async function adrDeleteLine(lineId) {
    const res = await adrApi(`/api/experiment-lines/${encodeURIComponent(lineId)}`, { method: "DELETE" });
    await adrFetchLines();
    if (String(state.selectedLineId) === String(lineId)) {
      state.selectedLineId = ADR_MAIN_LINE_ID;
      persistSelectedLineId(ADR_MAIN_LINE_ID);
    }
    adrSetLineDrawerOpen(false);
    adrSyncLineButtons();
    if (state.activeTab === "training") renderTheater();
    return res;
  }

  async function adrCopyLineHandoff(lineId) {
    const lid = String(lineId || adrSelectedLineId());
    const text = adrWithHandoffContext(
      "Continue this experiment line using the compact context above. Lines share Steps 1–6 and never reset the test lock/budget.\n" +
      "Use the scoped tools above; for `runs_combine` only, also pass `parent_run_ids` and `strategy`. Keep the working brief and decisions current as you learn.\n" +
      "Fetch individual run reports only when needed, and ask me before irreversible actions.",
      "line",
      lid,
    );
    await copyTextToClipboard(text, "Agent handoff copied with lean session, line, and next-action context.");
  }

  // ==================== API HELPER ====================
  async function api(path, opts = {}) {
    const res = await fetch(path, {
      headers: { "Content-Type": "application/json", ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      const err = new Error(data.error || `Request failed (HTTP ${res.status})`);
      err.data = data;
      err.status = res.status;
      throw err;
    }
    return data;
  }

  // ==================== HEALTH & INDEX ====================
  function syncBundleUI() {
    const loaded = Boolean(state.bundleLoaded);
    const info = state.bundleInfo || null;
    const engine = $("testEngine")?.value || "onnx";

    const sidebarState = $("sidebarBundleState");
    if (sidebarState) {
      const activeNum = parseRunNumber(state.activeRunId);
      sidebarState.textContent = loaded ? (activeNum ? `Run ${activeNum} · Live` : "Ready") : "Not trained";
    }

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

  function acceleratorFromHealth(h) {
    if (!h) return null;
    return h.accelerator || h.environment?.accelerator || null;
  }

  function currentAccelerator() {
    return state.accelerator || state.environment?.accelerator || null;
  }

  function legacyAcceleratorLabel(env) {
    if (env?.gpu_available && env?.gpu_name) return `${env.gpu_name} (active)`;
    if (env?.gpu_name) return `${env.gpu_name} (detected — run Set Up Python Env for CUDA)`;
    return "CPU only";
  }

  function renderAcceleratorSettings(h, env) {
    const acc = acceleratorFromHealth(h);
    state.accelerator = acc;
    state.acceleratorFix = acc && typeof acc.fix === "object" && acc.fix !== null ? acc.fix : null;
    const gpuRow = $("envGpuRow");
    const gpuEl = $("envGpuState");
    const detailEl = $("envGpuDetail");
    const fixBtn = $("btnAcceleratorFix");
    if (gpuRow) gpuRow.hidden = false;
    if (gpuEl) {
      gpuEl.textContent = acc?.label ? String(acc.label) : legacyAcceleratorLabel(env || {});
      gpuEl.title = acc?.detail ? String(acc.detail) : "";
    }
    if (detailEl) {
      const parts = [];
      if (acc) {
        if (acc.state === "usable") {
          if (acc.selftest === "pass" || acc.torch_version) {
            const bits = [];
            if (acc.selftest === "pass") bits.push("Self-test passed");
            if (acc.torch_version) bits.push(`torch ${acc.torch_version}`);
            if (bits.length) parts.push(bits.join(" · "));
          }
          if (acc.detail) parts.push(String(acc.detail));
        } else {
          if (acc.detail) parts.push(String(acc.detail));
          if (acc.selftest_error) parts.push(String(acc.selftest_error));
        }
        if (acc.setup_warning) parts.push(String(acc.setup_warning));
      }
      detailEl.textContent = parts.join(" · ");
      detailEl.classList.toggle("hidden", !parts.length);
    }
    if (fixBtn) {
      const showFix = Boolean(acc && typeof acc.fix === "object" && acc.fix !== null && acc.fix.action === "setup_python");
      fixBtn.classList.toggle("hidden", !showFix);
      if (showFix) fixBtn.textContent = acc.fix.recreate ? "Repair GPU PyTorch" : "Set up GPU PyTorch";
    }
  }

  async function recheckAccelerator() {
    const res = await api("/api/environment/accelerator/check", {
      method: "POST",
      body: JSON.stringify({}),
    });
    if (res?.accelerator) state.accelerator = res.accelerator;
    if (res?.python_env && typeof res.python_env === "object") {
      state.environment = { ...(state.environment || {}), ...res.python_env };
    }
    state.lastTrainGpuWarning = "";
    for (const j of Object.values(state.activeJobs || {})) {
      if (j && (j.kind === "train_benchmark" || j.step_id === "trained") && j.stats && typeof j.stats === "object" && j.stats.gpu_warning) {
        j.stats = { ...j.stats, gpu_warning: "" };
      }
    }
    await refreshHealth();
    return res?.accelerator || currentAccelerator();
  }

  const checkHealth = refreshHealth;

  async function refreshHealth() {
    try {
      const h = await api("/api/health");
      state.bundleLoaded = Boolean(h.bundle_loaded);
      state.bundleInfo = h.bundle_info || null;
      state.activeRunId = h.active_run_id || null;
      syncTestingExerciseOptions();
      syncTestingExerciseForSelectedVideo();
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
      renderAcceleratorSettings(h, env);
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
      if (typeof getTheaterStationId === "function" && getTheaterStationId() === "trained") {
        renderStepWorkspace();
      }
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
      fetchExercises();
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
    const clipId = state.labelCurrentVideoId;
    const clipLabels = (labels || []).filter((l) => clipId && l.video_id === clipId);
    state.labelSavedLabels = clipLabels;
    const countEl = $("clipLabelsCount");
    if (countEl) countEl.textContent = String(clipLabels.length);
    const wrap = $("clipSavedLabels");
    if (!wrap) return;
    wrap.innerHTML = "";
    if (clipLabels.length === 0) {
      wrap.innerHTML = `<p class="empty-inline">No rep labels saved on this clip yet.</p>`;
      updateLabelTimeline();
      return;
    }
    const faultTitleFor = (exId, fid) => {
      const r = (state.rubrics || []).find((rb) => rb.exercise_id === exId);
      return (r?.faults || []).find((f) => f.id === fid)?.title || humanizeExerciseId(fid);
    };
    for (const l of clipLabels.slice().sort((a, b) => a.start_ms - b.start_ms)) {
      const row = document.createElement("div");
      row.className = "label-row manual-saved-row";
      const qLabel = l.quality === "good" ? "Good" : "Needs Work";
      const qClass = l.quality === "good" ? "badge ok" : "badge warn";
      const fvs = Array.isArray(l.fault_verdicts) ? l.fault_verdicts : [];
      const faultNames = fvs.length > 0
        ? fvs.filter((fv) => fv.verdict === "yes").map((fv) => faultTitleFor(l.exercise_id, fv.fault_id))
        : (l.fault_joints || []);
      const faults = faultNames.length ? ` · ${faultNames.join(", ")}` : "";
      const seekBtn = document.createElement("button");
      seekBtn.type = "button";
      seekBtn.className = "manual-saved-seek";
      seekBtn.title = `Click to seek to ${(l.start_ms / 1000).toFixed(1)}s`;
      seekBtn.innerHTML = `
        <span class="label-meta">
          <strong>${(l.start_ms / 1000).toFixed(1)}s–${(l.end_ms / 1000).toFixed(1)}s <span class="${qClass}">${qLabel}</span></strong>
          <span>${escapeHtml(formatExercise(l.exercise_id))}${escapeHtml(faults)}${l.notes ? ` — ${escapeHtml(l.notes)}` : ""}</span>
        </span>
      `;
      seekBtn.addEventListener("click", () => {
        const vid = $("labelVideo");
        if (vid && vid.getAttribute("src")) {
          vid.currentTime = (l.start_ms || 0) / 1000;
        }
        updateLabelReadout();
      });
      row.appendChild(seekBtn);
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
    updateLabelTimeline();
  }

  function syncLabelControls() {
    const sel = $("labelSourceSelect");
    const hasClip = Boolean(sel && sel.value);
    const canEdit = hasClip && state.labelManualOverride;
    $("btnSaveLabel").disabled = !canEdit;
    $("btnLabelTogglePlay").disabled = !canEdit;
    $("labelScrubber").disabled = !canEdit;
    for (const id of ["btnMarkStart", "btnMarkEnd", "btnLabelSpeed", "btnLabelLoop", "btnLabelSkeleton"]) {
      const btn = $(id);
      if (btn) btn.disabled = !canEdit;
    }
    document.querySelectorAll("#clipSavedLabels .icon-btn").forEach((btn) => {
      btn.disabled = !state.labelManualOverride;
    });
    if (hasClip && state.labelManualOverride) {
      showInlineBanner("labelError", "");
    }
  }

  function syncLabelTransportControls() {
    const speedBtn = $("btnLabelSpeed");
    if (speedBtn) {
      speedBtn.textContent = state.labelSpeed === 1 ? "1×" : `${state.labelSpeed}×`;
      speedBtn.classList.toggle("is-following", state.labelSpeed !== 1);
    }
    const loopBtn = $("btnLabelLoop");
    if (loopBtn) {
      loopBtn.setAttribute("aria-pressed", String(state.labelLoop));
      loopBtn.classList.toggle("is-following", state.labelLoop);
    }
    const skelBtn = $("btnLabelSkeleton");
    if (skelBtn) {
      skelBtn.setAttribute("aria-pressed", String(state.labelShowSkeleton));
      skelBtn.classList.toggle("is-following", state.labelShowSkeleton);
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
      state.benchmarkSelectedModel = report.selected_model || null;
      state.benchmarkSelectedPerTag = report.selected_per_tag || null;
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
      state.benchmarkSelectedModel = null;
      if (tbody) {
        tbody.innerHTML = `<tr><td colspan="6" class="empty-cell">No comparison results yet. Run Step 7 to train and compare models.</td></tr>`;
      }
    }
    updateWorkflowState();
    if (getTheaterStationId() === "trained") renderTheater();
  }

  async function refreshMethods() {
    try {
      const data = await api("/api/methods");
      state.methods = Array.isArray(data.methods) ? data.methods : [];
    } catch {
      state.methods = [];
    }
    if (getTheaterStationId() === "trained") renderStepWorkspace();
  }

  async function refreshRuns() {
    try {
      const data = await api("/api/runs?limit=50");
      state.trainingRuns = Array.isArray(data.runs) ? data.runs : [];
      state.activeRunId = data.active_run_id || null;
      state.testBudget = data.test_budget || null;
    } catch {
      state.trainingRuns = [];
    }
    syncBundleUI();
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
    if (trainingBadgeEl) syncSidebarTrainingBadge();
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

  function watchJob(jobId, kind = null, stepId = null, extra = null) {
    state.activeJobs[jobId] = {
      ...(state.activeJobs[jobId] || {}),
      job_id: jobId,
      kind: kind || state.activeJobs[jobId]?.kind || "",
      step_id: stepId || state.activeJobs[jobId]?.step_id || jobKindToStepId(kind),
      run_id: extra?.run_id || state.activeJobs[jobId]?.run_id || null,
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
        run_id: extra?.run_id || null,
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
    const payload = opts.reextractMismatched
      ? { reextract_mismatched: true }
      : { skip_existing: opts.skipExisting !== false };
    if (Array.isArray(videoIds) && videoIds.length > 0) payload.video_ids = videoIds;
    if (opts.poseModelPath) payload.pose_model_path = opts.poseModelPath;
    const res = await api("/api/jobs/extract", { method: "POST", body: JSON.stringify(payload) });
    watchJob(res.job_id, "extract_dots", "dots");
    if (state.activeTab === "training") {
      const mode = opts.reextractMismatched
        ? "re-extracting dot tables with a different seeing-model SHA-256"
        : payload.skip_existing ? "skipping existing dot tables" : "rebuilding dot tables";
      setStepFeedback("dots", `Started body-dot extraction (${mode}).`, "info");
    }
    return res;
  }

  function renderIntervalInspectResult(data) {
    const mount = $("wsIntervalResult");
    if (!mount) return;
    if (!data) {
      mount.innerHTML = `<p class="ws-inline-note">Enter a time range and click Inspect to see keyframes and metrics.</p>`;
      return;
    }
    const inline = data.inline_images || {};
    const gridData = inline.grid_base64 || inline.grid_jpeg_base64 || inline.grid_png_base64;
    const gridMime = inline.grid_mime || (inline.format === "png" ? "image/png" : "image/jpeg");
    const metrics = data.metrics || {};
    const rows = [
      ["Range", `${data.start_ms ?? 0}–${data.end_ms ?? 0} ms`],
      ["Duration", metrics.duration_ms != null ? `${metrics.duration_ms} ms` : "--"],
      ["Descent", metrics.descent_ms != null ? `${metrics.descent_ms} ms` : "--"],
      ["Ascent", metrics.ascent_ms != null ? `${metrics.ascent_ms} ms` : "--"],
      ["Low confidence", metrics.low_confidence_fraction != null ? `${Math.round(Number(metrics.low_confidence_fraction) * 100)}%` : "--"],
    ];
    const stats = data.signal_stats || {};
    if (data.signal_name) rows.push(["Signal", `${data.signal_name} (${data.signal_unit || "deg"})`]);
    for (const key of ["min", "max", "mean"]) {
      if (stats[key] != null) rows.push([`Signal ${key}`, `${Number(stats[key]).toFixed(1)}${data.signal_unit || ""}`]);
    }
    if (Array.isArray(data.warnings) && data.warnings.length) {
      rows.push(["Warnings", data.warnings.join("; ")]);
    }
    mount.innerHTML = `
      <div class="ws-inspect-grid">
        ${gridData
          ? `<img class="ws-inspect-img" src="data:${escapeHtml(gridMime)};base64,${escapeHtml(gridData)}" alt="Custom interval keyframe grid" />`
          : `<div class="ws-inspect-empty">No grid image returned.</div>`}
        <dl class="ws-inspect-metrics">
          ${rows.map(([k, v]) => `<div class="ws-inspect-metric"><dt>${escapeHtml(k)}</dt><dd class="mono">${escapeHtml(String(v))}</dd></div>`).join("")}
        </dl>
      </div>
    `;
  }

  function buildSignalSvg(series) {
    const values = Array.isArray(series?.values) ? series.values : [];
    const points = values
      .map((v, i) => ({ i, v: typeof v === "number" && Number.isFinite(v) ? v : null }))
      .filter((p) => p.v !== null);
    if (points.length < 2) {
      return `<p class="ws-inline-note">Not enough valid signal points for a curve.</p>`;
    }
    const min = Math.min(...points.map((p) => p.v));
    const max = Math.max(...points.map((p) => p.v));
    const span = Math.max(1e-6, max - min);
    const w = 320;
    const h = 72;
    const pad = 6;
    const denom = Math.max(1, values.length - 1);
    const poly = points.map((p) => {
      const x = pad + (p.i / denom) * (w - pad * 2);
      const y = h - pad - ((p.v - min) / span) * (h - pad * 2);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");
    return `<svg class="ws-signal-svg" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" role="img" aria-label="${escapeHtml(series.name || "Signal")} curve">
      <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" class="ws-signal-axis" />
      <polyline points="${poly}" class="ws-signal-line" />
    </svg>`;
  }

  function renderSignalResult(data) {
    const mount = $("wsSignalsResult");
    if (!mount) return;
    const series = Array.isArray(data?.signals) ? data.signals[0] : null;
    if (!series) {
      mount.innerHTML = `<p class="ws-inline-note">Choose a preset and click Compute Curve.</p>`;
      return;
    }
    const stats = series.stats || {};
    const unit = series.unit || "deg";
    const fmt = (v) => (typeof v === "number" && Number.isFinite(v) ? `${v.toFixed(1)}${unit}` : "--");
    const ref = data?.reference_comparison;
    let refHtml = "";
    if (ref && typeof ref === "object") {
      const dev = Number(ref.deviation_pct);
      const devText = Number.isFinite(dev) ? `${dev.toFixed(1)}%` : "--";
      const top = Array.isArray(ref.top_deviations) ? ref.top_deviations : [];
      refHtml = `
        <div class="ws-signal-ref">
          <div class="ws-signal-ref-head">
            <span>Reference comparison</span>
            <span class="badge accent mono">${escapeHtml(devText)} deviation</span>
          </div>
          <div class="ws-signal-ref-meta">${Number(ref.comparable_features || 0)} comparable features</div>
          ${top.length
            ? `<ul class="ws-signal-dev-list">${top.map((d) => `
              <li><span>${escapeHtml(d.feature || "feature")}</span><span class="mono">${typeof d.measured === "number" ? d.measured.toFixed(1) : "--"} vs ${typeof d.reference === "number" ? d.reference.toFixed(1) : "--"} · ${typeof d.diff_pct === "number" ? `${d.diff_pct.toFixed(1)}%` : "--"}</span></li>
            `).join("")}</ul>`
            : `<p class="ws-inline-note">No top deviations reported.</p>`}
        </div>
      `;
    }
    mount.innerHTML = `
      <div class="ws-signal-name mono">${escapeHtml(series.name || "signal")}</div>
      ${buildSignalSvg(series)}
      <div class="ws-signal-stats">
        <span>Min <strong class="mono">${fmt(stats.min)}</strong></span>
        <span>Max <strong class="mono">${fmt(stats.max)}</strong></span>
        <span>Mean <strong class="mono">${fmt(stats.mean)}</strong></span>
      </div>
      ${refHtml}
    `;
  }

  function renderStep5InspectResults() {
    renderIntervalInspectResult(state.step5IntervalResult);
    renderSignalResult(state.step5SignalResult);
  }

  async function runIntervalInspect() {
    const videoId = $("wsIntervalVideo")?.value || "";
    const startMs = $("wsIntervalStartMs")?.value ?? "";
    const endMs = $("wsIntervalEndMs")?.value ?? "";
    state.step5IntervalDraft = { video_id: videoId, start_ms: startMs, end_ms: endMs };
    const errMount = $("wsIntervalErrorMount");
    if (!videoId || startMs === "" || endMs === "" || !(Number(endMs) > Number(startMs)) || Number(startMs) < 0) {
      state.step5IntervalError = "Choose a clip and enter 0 <= start_ms < end_ms.";
      state.step5IntervalResult = null;
      if (errMount) errMount.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(state.step5IntervalError)}</div>`;
      renderIntervalInspectResult(null);
      return;
    }
    state.step5IntervalError = null;
    if (errMount) errMount.innerHTML = "";
    try {
      const data = await api("/api/intervals/inspect", {
        method: "POST",
        body: JSON.stringify({
          video_id: videoId,
          start_ms: Number(startMs),
          end_ms: Number(endMs),
          inline: true,
        }),
      });
      state.step5IntervalResult = data;
      renderIntervalInspectResult(data);
    } catch (err) {
      state.step5IntervalResult = null;
      state.step5IntervalError = err.message;
      if (errMount) errMount.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(err.message)}</div>`;
      renderIntervalInspectResult(null);
    }
  }

  async function runSignalCompute() {
    const videoId = $("wsIntervalVideo")?.value || "";
    const preset = $("wsSignalPreset")?.value || "knee_bend";
    const compareReference = Boolean($("wsSignalCompareRef")?.checked);
    state.step5SignalPreset = preset;
    state.step5CompareReference = compareReference;
    const spec = SIGNAL_PRESETS[preset]?.spec;
    const errMount = $("wsSignalErrorMount");
    if (!videoId || !spec) {
      state.step5SignalError = "Choose a dot-ready clip and a signal preset.";
      state.step5SignalResult = null;
      if (errMount) errMount.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(state.step5SignalError)}</div>`;
      renderSignalResult(null);
      return;
    }
    state.step5SignalError = null;
    if (errMount) errMount.innerHTML = "";
    try {
      const body = { video_id: videoId, signals: [spec], max_points: 200 };
      if (compareReference) body.compare_reference = true;
      const data = await api("/api/signals/compute", {
        method: "POST",
        body: JSON.stringify(body),
      });
      state.step5SignalResult = data;
      renderSignalResult(data);
    } catch (err) {
      state.step5SignalResult = null;
      state.step5SignalError = err.message;
      if (errMount) errMount.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(err.message)}</div>`;
      renderSignalResult(null);
    }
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
    if (getRunningJobForStep("trained")) {
      setStepFeedback("trained", "Training is already running — watch live progress in the left training panel.", "info");
      return null;
    }
    state.lastTrainGpuWarning = "";
    for (const j of Object.values(state.activeJobs || {})) {
      if (j && (j.kind === "train_benchmark" || j.step_id === "trained") && j.stats && typeof j.stats === "object" && j.stats.gpu_warning) {
        j.stats = { ...j.stats, gpu_warning: "" };
      }
    }
    try {
      const body = {};
      body.strategy = opts.strategy || "from_scratch";
      if (opts.lineId) body.line_id = opts.lineId;
      else if (state.selectedLineId) body.line_id = state.selectedLineId;
      if (opts.parentRunIds && opts.parentRunIds.length) body.parent_run_ids = opts.parentRunIds;
      else if (opts.parentRunId) body.parent_run_ids = [opts.parentRunId];
      const rationaleText = String(opts.rationale || "").trim();
      if (rationaleText) body.rationale = rationaleText;
      if (opts.epochs != null && opts.epochs !== "") body.epochs = Math.max(1, Math.round(Number(opts.epochs)));
      if (opts.forcePromote) body.force_promote = true;
      if (opts.method) body.method = opts.method;
      if (opts.config != null) body.config = opts.config;
      if (opts.acknowledgeTestReuse) body.acknowledge_test_reuse = true;
      state.step7GuardrailError = null;
      adrRenderGuardrailMount();
      const requestedDevice = opts.device || state.step7Device || $("wsTrainDevice")?.value || "auto";
      body.device = ["auto", "cpu", "cuda", "mps"].includes(requestedDevice) ? requestedDevice : "auto";
      state.step7BenchSourceId = null;
      state.step7BenchByRunId = {};
      const res = await api("/api/jobs/train", { method: "POST", body: JSON.stringify(body) });
      if (res?.stats?.gpu_warning) state.lastTrainGpuWarning = String(res.stats.gpu_warning);
      else if (res?.stats && typeof res.stats === "object") state.lastTrainGpuWarning = "";
      if (res?.gpu_warning) state.lastTrainGpuWarning = String(res.gpu_warning);
      else if (res?.stats && typeof res.stats === "object" && !res?.stats?.gpu_warning) state.lastTrainGpuWarning = "";
      if (res?.job_id) {
        try {
          const jobNow = await api(`/api/jobs/${encodeURIComponent(res.job_id)}`);
          if (jobNow?.stats?.gpu_warning) state.lastTrainGpuWarning = String(jobNow.stats.gpu_warning);
          else if (jobNow?.stats && typeof jobNow.stats === "object") state.lastTrainGpuWarning = "";
          if (jobNow?.stats) {
            state.activeJobs[res.job_id] = {
              ...(state.activeJobs[res.job_id] || {}),
              job_id: res.job_id,
              stats: jobNow.stats,
            };
          }
        } catch {
          // Job stats also arrive via the activity snapshot; absence is non-fatal.
        }
      }
      watchJob(res.job_id, "train_benchmark", "trained", { run_id: res.run_id || null });
      if (typeof getTheaterStationId === "function" && getTheaterStationId() === "trained") {
        const __body = $("theaterBody");
        if (__body) __body.dataset.sig = "";
        renderStepWorkspace();
      }
      const runNum = parseRunNumber(res.run_id);
      setStepFeedback("trained", `${runNum ? `Run ${runNum} training` : "Training"} and benchmark started — live progress and logs appear in the left training panel.`, "info");
      return res;
    } catch (err) {
      const data = err?.data || {};
      const accDetail = data?.details?.accelerator || data?.accelerator || null;
      let msg = err.message;
      if (data?.reason_code === "accelerator_not_usable" || accDetail) {
        const label = accDetail?.label ? ` ${accDetail.label}.` : "";
        const detail = accDetail?.detail ? ` ${accDetail.detail}` : "";
        msg = `${err.message}.${label}${detail} Try again or fix the GPU setup in Settings, or choose Auto/CPU and train on CPU.`;
        await refreshHealth();
      }
      // ADR-038 lineage guardrails (validation_required_for_lineage,
      // incompatible_parent_models, …) surface inline, never as a toast-only loss.
      const lineageCodes = ["validation_required_for_lineage", "incompatible_parent_models", "invalid_parent_cardinality", "wrong_session_parent", "unknown_parent_run", "duplicate_parent_run", "parent_artifact_missing", "incompatible_parent"];
      if (lineageCodes.includes(String(data?.reason_code || "")) || data?.reason_code) {
        adrShowGuardrailError(err);
      }
      setStepFeedback("trained", `Could not start training: ${msg}`, "error");
      return null;
    }
  }

  async function triggerCombineRuns(opts = {}) {
    if (getRunningJobForStep("trained")) {
      setStepFeedback("trained", "Training is already running — watch live progress in the left training panel.", "info");
      return null;
    }
    state.lastTrainGpuWarning = "";
    try {
      const body = {
        strategy: opts.strategy || "distill",
        parent_run_ids: Array.isArray(opts.parentRunIds) ? opts.parentRunIds.filter(Boolean) : [],
        line_id: opts.lineId || adrSelectedLineId(),
      };
      const rationale = String(opts.rationale || "").trim();
      if (rationale) body.rationale = rationale;
      if (opts.epochs != null && opts.epochs !== "") body.epochs = Math.max(1, Math.round(Number(opts.epochs)));
      if (opts.config && typeof opts.config === "object") body.config = opts.config;
      const requestedDevice = opts.device || state.step7Device || $("wsTrainDevice")?.value || "auto";
      body.device = ["auto", "cpu", "cuda", "mps"].includes(requestedDevice) ? requestedDevice : "auto";
      if (opts.acknowledgeTestReuse) body.acknowledge_test_reuse = true;
      if (opts.forcePromote) body.force_promote = true;
      if (!body.parent_run_ids.length) {
        setStepFeedback("trained", "Pick at least one parent run to combine.", "error");
        return null;
      }
      state.step7GuardrailError = null;
      adrRenderGuardrailMount();
      state.step7BenchSourceId = null;
      state.step7BenchByRunId = {};
      const res = await api("/api/jobs/combine-runs", { method: "POST", body: JSON.stringify(body) });
      if (res?.job_id) {
        watchJob(res.job_id, "combine_runs", "trained", { run_id: res.run_id || null });
      }
      if (typeof getTheaterStationId === "function" && getTheaterStationId() === "trained") {
        const __body = $("theaterBody");
        if (__body) __body.dataset.sig = "";
        renderStepWorkspace();
      }
      const runNum = parseRunNumber(res?.run_id);
      setStepFeedback("trained", `${runNum ? `Run ${runNum}` : "Combined run"} started — live progress appears in the training panel.`, "info");
      return res;
    } catch (err) {
      adrShowGuardrailError(err);
      setStepFeedback("trained", `Could not start combine: ${err.message}`, "error");
      return null;
    }
  }

  async function triggerEvaluateRun(runId) {
    if (!runId) return;
    if (getRunningJobForStep("trained")) {
      setStepFeedback("trained", "A training or evaluation job is already running.", "info");
      return;
    }
    try {
      const res = await api("/api/jobs/evaluate-run", {
        method: "POST",
        body: JSON.stringify({ run_id: runId, split: "val" }),
      });
      watchJob(res.job_id, "run_eval", "trained", { run_id: runId });
      setStepFeedback("trained", "Validating this run on the val split — locked-test budget is untouched.", "info");
    } catch (err) {
      setStepFeedback("trained", `Could not start val evaluation: ${err.message}`, "error");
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

  function parseModelRemapping(jointMapRaw, kpCountRaw) {
    const fields = {};
    const rawMap = String(jointMapRaw || "").trim();
    if (rawMap) {
      try {
        const parsed = JSON.parse(rawMap);
        if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
          throw new Error("joint_map must be a JSON object.");
        }
        for (const [k, v] of Object.entries(parsed)) {
          if (!Number.isInteger(Number(v)) || Number(v) < 0) {
            throw new Error(`joint_map index for '${k}' must be a non-negative integer.`);
          }
        }
        fields.joint_map = parsed;
      } catch (err) {
        return { error: `Invalid joint_map JSON: ${err.message}` };
      }
    }
    const rawCount = String(kpCountRaw || "").trim();
    if (rawCount) {
      const n = Number(rawCount);
      if (!Number.isInteger(n) || n < 1) return { error: "source_keypoint_count must be a positive integer." };
      fields.source_keypoint_count = n;
    }
    return { fields };
  }

  $("registerModelForm")?.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!state.settingsManualEdit || state.registerSubmitting) return;
    showInlineBanner("modelError", "");
    const remap = parseModelRemapping($("regJointMap")?.value, $("regSourceKpCount")?.value);
    if (remap.error) {
      showInlineBanner("modelError", remap.error, "error");
      return;
    }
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
          ...remap.fields,
        }),
      });
      $("regModelId").value = "";
      $("regModelPath").value = "";
      if ($("regJointMap")) $("regJointMap").value = "";
      if ($("regSourceKpCount")) $("regSourceKpCount").value = "";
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
    if ($("setMaxTestEvals")) $("setMaxTestEvals").value = settings.max_test_evals_per_lock ?? 10;
    if ($("setAllowCustomMethods")) $("setAllowCustomMethods").checked = Boolean(settings.allow_custom_training_methods);
    if ($("setDistinctModels")) $("setDistinctModels").checked = Boolean(settings.distinct_models_for_consensus);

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
      max_test_evals_per_lock: Math.round(Number($("setMaxTestEvals")?.value ?? base.max_test_evals_per_lock ?? 10)),
      allow_custom_training_methods: $("setAllowCustomMethods")
        ? Boolean($("setAllowCustomMethods").checked)
        : Boolean(base.allow_custom_training_methods),
      distinct_models_for_consensus: $("setDistinctModels")
        ? Boolean($("setDistinctModels").checked)
        : Boolean(base.distinct_models_for_consensus),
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
        : `Connected motions MCP (${transport}) to ${okCount} AI agent${okCount === 1 ? "" : "s"}. Restart your agent to use all 80 tools.`;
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

  function isDowngradeConfirmationJob(job) {
    const lastLog = Array.isArray(job?.logs) && job.logs.length ? String(job.logs[job.logs.length - 1] || "") : "";
    return job?.stats?.reason_code === "downgrade_requires_confirmation"
      || String(job?.error || "").includes("downgrade_requires_confirmation")
      || lastLog.includes("downgrade_requires_confirmation")
      || String(job?.stats?.error || "").includes("downgrade_requires_confirmation");
  }

  function setPythonSetupButtonsDisabled(disabled) {
    ["btnSetupPythonEnv", "btnAcceleratorFix", "btnDowngradeInstallAnyway", "btnDowngradeKeepCpu"].forEach((id) => {
      const el = $(id);
      if (el) el.disabled = disabled;
    });
  }

  function forceStep7Render() {
    const body = $("theaterBody");
    if (body) body.dataset.sig = "";
    renderStepWorkspace();
  }

  async function runPythonSetup(bodyObj = {}) {
    if (state.pythonSetupRunning) return null;
    const body = {
      cuda: bodyObj.cuda || "auto",
      recreate: Boolean(bodyObj.recreate),
      cuda_channel: bodyObj.cuda_channel || bodyObj.channel || "auto",
      allow_downgrade: Boolean(bodyObj.allow_downgrade),
    };
    if (bodyObj.python_bin) body.python_bin = bodyObj.python_bin;
    state.lastSetupBody = { ...body };
    state.pythonSetupRunning = true;
    const wrap = $("pythonSetupProgressWrap");
    const label = $("pythonSetupProgressLabel");
    const pct = $("pythonSetupProgressPct");
    const fill = $("pythonSetupProgressFill");
    const downgradeWrap = $("pythonDowngradeConfirmWrap");
    setPythonSetupButtonsDisabled(true);
    wrap?.classList.remove("hidden");
    downgradeWrap?.classList.add("hidden");
    if (label) label.textContent = "Starting Python training environment setup…";
    if (pct) pct.textContent = "0%";
    if (fill) fill.style.width = "0%";
    try {
      const start = await api("/api/environment/setup-python", {
        method: "POST",
        body: JSON.stringify(body),
      });
      const jobId = start?.job_id;
      if (!jobId) throw new Error("Server did not return a job_id");
      for (let i = 0; i < 600; i++) {
        await new Promise((r) => setTimeout(r, 1000));
        const job = await api(`/api/jobs/${encodeURIComponent(jobId)}`);
        const p = Math.round(Math.max(0, Math.min(1, Number(job.progress || 0))) * 100);
        if (pct) pct.textContent = `${p}%`;
        if (fill) fill.style.width = `${p}%`;
        const lastLog = Array.isArray(job.logs) && job.logs.length ? String(job.logs[job.logs.length - 1] || "") : "";
        const jobText = job.error || lastLog || "";
        if (label && jobText) label.textContent = jobText;
        if (job.status === "succeeded") {
          const stats = job.stats && typeof job.stats === "object" ? job.stats : {};
          const statsAcc = stats.accelerator && typeof stats.accelerator === "object" ? stats.accelerator : null;
          if (statsAcc) state.accelerator = statsAcc;
          const setupWarning = stats.setup_warning || statsAcc?.setup_warning || null;
          let acc = statsAcc;
          try {
            acc = await recheckAccelerator();
          } catch {
            await refreshHealth();
            acc = currentAccelerator();
          }
          const finalLabel = acc?.label || statsAcc?.label || null;
          const successText = job.error || lastLog || statsAcc?.label || statsAcc?.detail || "Python training environment ready.";
          if (setupWarning) {
            showToast(`${successText} ${setupWarning}`, "warning");
            if (label) label.textContent = `${successText} ${setupWarning}`;
          } else {
            showToast(successText.includes("ready") || successText.includes("Ready") ? successText : (finalLabel ? `Python training environment ready. ${finalLabel}` : successText), "ok");
          }
          if (finalLabel && label && !setupWarning) label.textContent = finalLabel;
          forceStep7Render();
          return { ok: true, job, accelerator: acc || statsAcc };
        }
        if (job.status === "failed" || job.status === "cancelled") {
          if (isDowngradeConfirmationJob(job)) {
            const s = job.stats && typeof job.stats === "object" ? job.stats : {};
            const installed = s.installed_version || "the installed PyTorch";
            const candidate = s.candidate_version || "an older GPU build";
            const channel = s.channel || body.cuda_channel || "auto";
            const textEl = $("pythonDowngradeConfirmText");
            const explain = `Setup stopped before replacing PyTorch. Installed PyTorch ${installed} is newer than the GPU build ${candidate} (${channel}). The only usable GPU build here is older, so we will not replace it silently. Choose “Install older GPU build anyway” to install ${candidate} (${channel}), or “Keep CPU” to keep the installed CPU PyTorch ${installed}.`;
            if (textEl) textEl.textContent = explain;
            downgradeWrap?.classList.remove("hidden");
            wrap?.classList.remove("hidden");
            if (label) label.textContent = job.error || lastLog || "Older GPU PyTorch downgrade needs your choice — see the confirmation above.";
            showToast("Older GPU PyTorch downgrade needs your choice.", "warning");
            return { ok: false, downgrade: true, job };
          }
          throw new Error(job.error || lastLog || `Python setup ${job.status}`);
        }
      }
      throw new Error("Python setup timed out");
    } catch (err) {
      showToast(`Python setup failed: ${err.message}`, "error");
      return { ok: false, error: err };
    } finally {
      state.pythonSetupRunning = false;
      setPythonSetupButtonsDisabled(false);
    }
  }

  $("btnSetupPythonEnv")?.addEventListener("click", async () => {
    await runPythonSetup({
      cuda: $("envSetupCuda")?.value || "auto",
      recreate: Boolean($("envSetupRecreate")?.checked),
      cuda_channel: $("envSetupCudaChannel")?.value || "auto",
      allow_downgrade: Boolean($("envSetupAllowDowngrade")?.checked),
    });
  });

  $("btnAcceleratorRecheck")?.addEventListener("click", async () => {
    const btn = $("btnAcceleratorRecheck");
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Checking…";
    }
    try {
      const acc = await recheckAccelerator();
      showToast(acc?.label || "Accelerator re-checked", "ok");
      forceStep7Render();
    } catch (err) {
      showToast(`Accelerator check failed: ${err.message}`, "error");
    } finally {
      if (btn) {
        btn.disabled = false;
        btn.textContent = "Try again";
      }
    }
  });

  $("btnAcceleratorFix")?.addEventListener("click", async () => {
    const fix = state.acceleratorFix || (currentAccelerator()?.fix && typeof currentAccelerator().fix === "object" ? currentAccelerator().fix : null);
    if (!fix || fix.action !== "setup_python") return;
    await runPythonSetup({
      cuda: fix.cuda || "cuda",
      cuda_channel: fix.cuda_channel || "auto",
      recreate: Boolean(fix.recreate),
      allow_downgrade: Boolean(fix.allow_downgrade),
    });
  });

  $("btnDowngradeInstallAnyway")?.addEventListener("click", async () => {
    const last = state.lastSetupBody || {};
    $("pythonDowngradeConfirmWrap")?.classList.add("hidden");
    await runPythonSetup({
      cuda: last.cuda === "cpu" ? "cuda" : (last.cuda || "auto"),
      cuda_channel: last.cuda_channel || "auto",
      recreate: false,
      allow_downgrade: true,
    });
  });

  $("btnDowngradeKeepCpu")?.addEventListener("click", async () => {
    const last = state.lastSetupBody || {};
    $("pythonDowngradeConfirmWrap")?.classList.add("hidden");
    await runPythonSetup({
      ...last,
      cuda: "cpu",
      allow_downgrade: false,
    });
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

  function renderRubricCodeChecks(faults, exerciseId) {
    const box = $("rubricCodeChecks");
    if (!box) return;
    const list = Array.isArray(faults) ? faults : [];
    const countEl = $("rubricCodeCheckCount");
    if (countEl) countEl.textContent = String(list.length);
    box.innerHTML = "";
    if (!list.length) {
      box.innerHTML = `<p class="empty-inline">No code-checked rubric faults reported for this exercise.</p>`;
      return;
    }
    const rubric = (state.rubrics || []).find((r) => r.exercise_id === exerciseId);
    const titles = new Map((rubric?.faults || []).map((f) => [f.id, f.title || f.id]));
    for (const f of list) {
      const verdict = String(f.verdict || "cant_tell").toLowerCase();
      const badge = verdict === "yes"
        ? { cls: "error", text: "flagged" }
        : verdict === "no"
          ? { cls: "ok", text: "pass" }
          : { cls: "warn", text: "cant_tell" };
      const title = titles.get(f.fault_id) || f.fault_id || "Code check";
      const showId = f.fault_id && title !== f.fault_id ? ` <span class="mono code-check-id">${escapeHtml(f.fault_id)}</span>` : "";
      const row = document.createElement("div");
      row.className = "code-check-row";
      row.innerHTML = `
        <div class="code-check-head">
          <span class="code-check-title">${escapeHtml(title)}${showId}</span>
          <span class="badge ${badge.cls}">${badge.text}</span>
        </div>
        ${f.reason ? `<p class="code-check-reason">${escapeHtml(f.reason)}</p>` : ""}
      `;
      box.appendChild(row);
    }
  }

  function renderNamedFaults(namedFaults) {
    const list = $("namedFaultsList");
    const head = $("namedFaultsHead");
    const countEl = $("namedFaultsCount");
    const faults = Array.isArray(namedFaults) ? namedFaults : [];
    if (countEl) countEl.textContent = String(faults.length);
    if (!list || !head) return;
    const hasNamed = faults.length > 0;
    head.classList.toggle("hidden", !hasNamed);
    list.classList.toggle("hidden", !hasNamed);
    $("jointFeedbackHead")?.classList.toggle("hidden", hasNamed);
    $("feedbackList")?.classList.toggle("hidden", hasNamed);
    if (!hasNamed) {
      list.innerHTML = "";
      return;
    }
    list.innerHTML = faults.map((f) => {
      const p = Number(f?.probability);
      const pct = Number.isFinite(p) ? Math.round(Math.max(0, Math.min(1, p)) * 100) : 0;
      const flagged = Boolean(f?.flagged);
      return `
        <div class="named-fault-card">
          <div class="named-fault-head">
            <span class="named-fault-id mono">${escapeHtml(f?.fault_id || "fault")}</span>
            <span class="badge ${flagged ? "error" : "ok"}">${flagged ? "flagged" : "clear"}</span>
          </div>
          <div class="named-fault-meter" aria-hidden="true"><div class="named-fault-meter-fill ${flagged ? "is-flagged" : ""}" style="transform:scaleX(${(pct / 100).toFixed(3)})"></div></div>
          <span class="named-fault-prob mono">${pct}% probability</span>
        </div>`;
    }).join("");
  }

  function updateResultUI(r) {
    state.lastResult = r;
    const named = r?.named_faults || r?.out?.named_faults || r?.last_evaluation?.named_faults || [];
    renderNamedFaults(named);
    renderRubricCodeChecks(r.rubric_code_faults, $("testExercise")?.value || r.exercise || "");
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
    showInlineBanner("stageError", "");
    syncBundleUI();
  });

  $("testExercise")?.addEventListener("change", () => {
    showInlineBanner("stageError", "");
    renderRubricCodeChecks([], $("testExercise").value);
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
    const engine = $("testEngine").value;
    const exerciseId = $("testExercise")?.value || "";
    if (engine === "onnx" && !state.bundleLoaded) {
      showInlineBanner(
        "stageError",
        "No trained ONNX judging bundle is loaded. Click Try Angle Rules Now, or run the Training pipeline to export a model.",
        "error"
      );
      return;
    }
    if (engine === "baseline" && !STARTER_EXERCISES.includes(exerciseId)) {
      // Ask the server for the authoritative 400 message instead of guessing client-side.
      try {
        await api("/api/evaluate/frame", {
          method: "POST",
          body: JSON.stringify({
            exercise_id: exerciseId,
            engine: "baseline",
            frame_width: 640,
            frame_height: 480,
            skeleton_id: state.activeDotTable?.header?.skeleton_id || "coco_17",
            end_timestamp_ms: 0,
            frames: [],
          }),
        });
      } catch (err) {
        showInlineBanner("stageError", err.message, "error");
        syncTestingIdleState();
        return;
      }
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

  $("step3DotsImportInput")?.addEventListener("change", async (e) => {
    const file = e.target?.files?.[0];
    if (!file) return;
    try {
      const payload = JSON.parse(await file.text());
      if (!payload || typeof payload !== "object" || Array.isArray(payload)) {
        throw new Error("Landmarks JSON must be an object.");
      }
      if (!payload.source || typeof payload.source !== "object" || !payload.joint_map || !Array.isArray(payload.frames)) {
        throw new Error("Landmarks JSON needs source, joint_map, and frames.");
      }
      const requiredSource = ["licence", "model_id", "model_version", "source_skeleton_name"];
      const missingSource = requiredSource.filter((k) => !String(payload.source[k] || "").trim());
      if (missingSource.length) {
        throw new Error(`Landmarks JSON needs non-empty source.${missingSource.join(", source.")} (licence is required for research/offline imports).`);
      }
      const videos = state.index?.videos || [];
      const videoId = String(payload.video_id || state.clipInspector?.videoId || videos[0]?.video_id || "");
      if (!videoId) throw new Error("Import a clip in Step 2 before importing landmarks.");
      const res = await api("/api/jobs/import-dots", {
        method: "POST",
        body: JSON.stringify({ ...payload, video_id: videoId }),
      });
      watchJob(res.job_id, "dots_import", "dots");
      setStepFeedback("dots", `Importing landmarks JSON for ${videoId} — watch the job strip for progress.`, "info");
    } catch (err) {
      setStepFeedback("dots", `Could not import landmarks JSON: ${err.message}`, "error");
    } finally {
      e.target.value = "";
    }
  });

  $("step6GoldImportInput")?.addEventListener("change", async (e) => {
    const file = e.target?.files?.[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      const labels = Array.isArray(parsed) ? parsed : parsed?.labels;
      if (!Array.isArray(labels)) {
        throw new Error("Gold JSON must be an array of label entries or an object with a 'labels' array.");
      }
      const res = await api("/api/labels/gold/import", {
        method: "POST",
        body: JSON.stringify({ labels }),
      });
      showToast(`Imported ${res?.imported ?? labels.length} gold label(s).`, "ok");
      await refreshIndex();
      await refreshLabelMonitor();
      fetchPipelineStatus();
      fetchAgentLog();
    } catch (err) {
      setStepFeedback("labels", `Could not import gold labels: ${err.message}`, "error");
      showToast(`Could not import gold labels: ${err.message}`, "error");
    } finally {
      e.target.value = "";
    }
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
  function currentLabelExerciseId() {
    return String($("labelExercise")?.value || "").trim();
  }

  function currentLabelRubric() {
    const ex = currentLabelExerciseId();
    if (!ex) return null;
    return (state.rubrics || []).find((r) => r.exercise_id === ex) || null;
  }

  function humanizeExerciseId(id) {
    const words = String(id || "").split(/[_-]+/).filter(Boolean)
      .map((part) => part.charAt(0).toUpperCase() + part.slice(1));
    return words.join(" ") || String(id || "");
  }

  function shortExerciseName(id) {
    const shortMap = { squat: "Squat", glute_bridge: "Glute Bridge", bird_dog: "Bird-Dog" };
    if (shortMap[id]) return shortMap[id];
    const entry = exerciseCatalogEntries().find((e) => e.exercise_id === id);
    const title = entry?.title || (state.rubrics || []).find((r) => r.exercise_id === id)?.title || "";
    const cleaned = String(title || "").replace(/\s+Form Rubric$/i, "").trim();
    if (cleaned) {
      const lower = cleaned.toLowerCase();
      if (id === "glute_bridge" && lower.includes("bridge")) return "Glute Bridge";
      return cleaned.length <= 22 ? cleaned : cleaned.slice(0, 21).trimEnd() + "…";
    }
    return humanizeExerciseId(id);
  }

  function exerciseCatalogEntries() {
    if (Array.isArray(state.exercises) && state.exercises.length > 0) return state.exercises;
    const ids = new Set(["squat", "glute_bridge", "bird_dog"]);
    const titles = new Map();
    for (const r of state.rubrics || []) {
      if (r?.exercise_id) {
        ids.add(r.exercise_id);
        titles.set(r.exercise_id, r.title);
      }
    }
    for (const v of state.index?.videos || []) {
      if (v?.exercise_id) ids.add(v.exercise_id);
    }
    return [...ids].sort().map((id) => ({
      exercise_id: id,
      title: titles.get(id) || humanizeExerciseId(id),
      has_rubric: (state.rubrics || []).some((r) => r.exercise_id === id),
      detection_supported: ["squat", "glute_bridge", "bird_dog"].includes(id),
    }));
  }

  function sortedExerciseEntries() {
    const starterOrder = ["squat", "glute_bridge", "bird_dog"];
    return [...exerciseCatalogEntries()].sort((a, b) => {
      const ia = starterOrder.indexOf(a.exercise_id);
      const ib = starterOrder.indexOf(b.exercise_id);
      if (ia !== -1 || ib !== -1) return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      return String(a.exercise_id).localeCompare(String(b.exercise_id));
    });
  }

  function populateLabelExerciseDatalist() {
    const dl = $("labelExerciseOptions");
    if (!dl) return;
    const entries = sortedExerciseEntries();
    const cur = currentLabelExerciseId();
    const ids = new Set(entries.map((e) => e.exercise_id));
    dl.innerHTML = "";
    for (const e of entries) {
      const opt = document.createElement("option");
      opt.value = e.exercise_id;
      opt.label = shortExerciseName(e.exercise_id) + (e.has_rubric === false ? " (no rubric)" : "");
      dl.appendChild(opt);
    }
    if (cur && !ids.has(cur)) {
      const opt = document.createElement("option");
      opt.value = cur;
      opt.label = shortExerciseName(cur) + " (no rubric)";
      dl.appendChild(opt);
    }
  }

  function testingExerciseOptions() {
    const byId = new Map();
    for (const id of STARTER_EXERCISES) byId.set(id, shortExerciseName(id));
    for (const e of sortedExerciseEntries()) {
      if (e.exercise_id) byId.set(e.exercise_id, e.title || shortExerciseName(e.exercise_id));
    }
    const rawBundleExercises = state.bundleInfo?.exercises || state.index?.bundle_info?.exercises || [];
    const bundleExercises = Array.isArray(rawBundleExercises)
      ? rawBundleExercises
      : Object.entries(rawBundleExercises).map(([id, val]) =>
          typeof val === "string" ? { id, name: val } : { id, ...(val || {}) });
    for (const item of bundleExercises) {
      const id = typeof item === "string" ? item : (item?.id || item?.exercise_id);
      if (!id) continue;
      const label = typeof item === "string"
        ? shortExerciseName(item)
        : (item?.name || shortExerciseName(id));
      byId.set(id, label);
    }
    const starred = STARTER_EXERCISES.filter((id) => byId.has(id));
    const rest = [...byId.keys()].filter((id) => !starred.includes(id)).sort();
    return [...starred, ...rest].map((id) => ({ exercise_id: id, title: byId.get(id) }));
  }

  function syncTestingExerciseOptions() {
    const sel = $("testExercise");
    if (!sel) return;
    const entries = testingExerciseOptions();
    if (!entries.length) return;
    const prev = sel.value;
    sel.innerHTML = entries.map((e) =>
      `<option value="${escapeHtml(e.exercise_id)}">${escapeHtml(e.title)}</option>`
    ).join("");
    sel.value = entries.some((e) => e.exercise_id === prev) ? prev : entries[0].exercise_id;
  }

  async function fetchExercises() {
    try {
      const data = await api("/api/exercises");
      state.exercises = Array.isArray(data?.exercises) ? data.exercises : [];
      state.rubricErrors = Array.isArray(data?.rubric_errors) ? data.rubric_errors : [];
      populateLabelExerciseDatalist();
      syncTestingExerciseOptions();
      syncTestingExerciseForSelectedVideo();
      if (state.activeTab === "training") renderTheater();
    } catch {
      // Leave previous/derived catalog in place when server is unreachable.
    }
  }

  function labelDurationMs() {
    const vid = $("labelVideo");
    if (vid && Number.isFinite(vid.duration) && vid.duration > 0) {
      return Math.round(vid.duration * 1000);
    }
    return labelSelectedVideo()?.duration_ms || 0;
  }

  function markRangeIsValid() {
    return state.markStartSet && state.markEndSet && state.markEndMs > state.markStartMs;
  }

  function labelLoopStartSec() {
    return markRangeIsValid() ? state.markStartMs / 1000 : 0;
  }

  function updateClipRange() {
    const rangeEl = $("clipRange");
    if (rangeEl) {
      rangeEl.textContent = `${(state.markStartMs / 1000).toFixed(1)}s – ${(state.markEndMs / 1000).toFixed(1)}s`;
    }
    const status = $("markRangeState");
    if (status) {
      if (!state.markStartSet && !state.markEndSet) {
        status.textContent = "No rep marked yet — scrub to the start, then Mark Start ([), scrub to the end, then Mark End (]).";
      } else if (state.markStartSet && !state.markEndSet) {
        status.textContent = `Start marked at ${(state.markStartMs / 1000).toFixed(1)}s — scrub to the end and press Mark End (]).`;
      } else if (state.markEndMs > state.markStartMs) {
        const dur = (state.markEndMs - state.markStartMs) / 1000;
        status.textContent = `Rep marked: ${(state.markStartMs / 1000).toFixed(1)}s – ${(state.markEndMs / 1000).toFixed(1)}s (${dur.toFixed(1)}s).`;
      } else {
        status.textContent = "End must be after the start — scrub later in the clip and press Mark End (]).";
      }
    }
    updateLabelTimeline();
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
    const label = $("labelPlayLabel");
    if (label) label.textContent = playing ? "Pause" : "Play";
    const icon = $("labelPlayIcon");
    if (icon) icon.innerHTML = playing ? STOP_ICON_SVG : PLAY_ICON_SVG;
    $("btnLabelTogglePlay")?.setAttribute("aria-pressed", String(playing));
    syncLabelingPill(playing);
  }

  function updateLabelOverlay() {
    const canvas = $("labelOverlayCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!state.labelShowSkeleton) return;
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
    const playhead = $("labelTimelinePlayhead");
    if (playhead) {
      const durMs = durationSec * 1000;
      const pct = durMs > 0 ? Math.max(0, Math.min(1, (currentSec * 1000) / durMs)) : 0;
      playhead.style.left = `${(pct * 100).toFixed(2)}%`;
    }
    updateLabelOverlay();
  }

  function updateLabelTimeline() {
    const durMs = labelDurationMs();
    const marked = $("labelTimelineMarked");
    if (marked) {
      const showMarked = markRangeIsValid() && durMs > 0;
      marked.classList.toggle("is-visible", showMarked);
      if (showMarked) {
        const left = Math.max(0, Math.min(100, (state.markStartMs / durMs) * 100));
        const right = Math.max(0, Math.min(100, (state.markEndMs / durMs) * 100));
        marked.style.left = `${left.toFixed(2)}%`;
        marked.style.width = `${Math.max(0.5, right - left).toFixed(2)}%`;
      }
    }
    const savedWrap = $("labelTimelineSaved");
    if (savedWrap) {
      savedWrap.innerHTML = "";
      if (durMs > 0) {
        for (const l of state.labelSavedLabels || []) {
          if (!(l.end_ms > l.start_ms)) continue;
          const seg = document.createElement("span");
          const left = Math.max(0, Math.min(100, (l.start_ms / durMs) * 100));
          const right = Math.max(0, Math.min(100, (l.end_ms / durMs) * 100));
          seg.className = `manual-timeline-seg ${l.quality === "good" ? "is-good" : "is-needs-work"}`;
          seg.style.left = `${left.toFixed(2)}%`;
          seg.style.width = `${Math.max(0.6, right - left).toFixed(2)}%`;
          seg.title = `${(l.start_ms / 1000).toFixed(1)}s–${(l.end_ms / 1000).toFixed(1)}s · ${l.quality === "good" ? "Good" : "Needs Work"}`;
          savedWrap.appendChild(seg);
        }
      }
    }
  }

  function renderLabelRubricFaults(force = false) {
    const wrap = $("labelRubricFaults");
    if (!wrap) return;
    const rubric = currentLabelRubric();
    const ex = currentLabelExerciseId();
    const exerciseChanged = state.labelRubricExercise !== ex;
    if (exerciseChanged) {
      state.labelRubricExercise = ex;
      state.labelRubricVerdicts = {};
    }
    const verEl = $("labelRubricVersion");
    if (verEl) verEl.textContent = rubric?.rubric_version ? `v${rubric.rubric_version}` : "";
    const faults = Array.isArray(rubric?.faults) ? rubric.faults : [];
    const countEl = $("labelFaultCount");
    const answeredCount = () => faults.filter((f) => {
      const v = state.labelRubricVerdicts[f.id];
      return v === "yes" || v === "no";
    }).length;
    const hintEl = $("labelRubricHint");

    const key = `${ex}|${rubric?.rubric_version || "none"}|${faults.map((f) => f.id).join(",")}`;
    if (!force && !exerciseChanged && state.labelRubricRenderedKey === key) {
      if (countEl) countEl.textContent = String(answeredCount());
      return;
    }
    state.labelRubricRenderedKey = key;

    if (countEl) {
      countEl.textContent = String(answeredCount());
      countEl.title = rubric ? "Answered rubric faults" : "No rubric for this exercise";
    }
    if (!rubric || faults.length === 0) {
      wrap.innerHTML = `<div class="manual-no-rubric">No rubric for <strong>${escapeHtml(ex || "this exercise")}</strong> — saving Good/Needs Work and notes only.</div>`;
      if (hintEl) hintEl.textContent = "Per-fault verdicts require a rubric for this exercise. Quality labels work for any pose.";
      return;
    }
    if (hintEl) hintEl.textContent = "Choose Yes, No, or leave — (unanswered). Only answered faults are saved.";
    wrap.innerHTML = "";
    for (const fault of faults) {
      const card = document.createElement("div");
      card.className = "manual-fault";
      card.title = fault.description || fault.title || fault.id;
      const decider = fault.decided_by === "code" ? "code" : "llm";
      card.innerHTML = `
        <div class="manual-fault-top">
          <span class="manual-fault-title">${escapeHtml(fault.title || fault.id)}</span>
          <span class="badge neutral mono">${decider}</span>
        </div>
        <div class="segmented manual-fault-seg" role="group" aria-label="${escapeHtml(fault.title || fault.id)} verdict">
          <button type="button" class="seg-btn" data-fv="">—</button>
          <button type="button" class="seg-btn" data-fv="yes">Yes</button>
          <button type="button" class="seg-btn" data-fv="no">No</button>
        </div>
      `;
      const buttons = [...card.querySelectorAll("button[data-fv]")];
      const syncRow = () => {
        const cur = state.labelRubricVerdicts[fault.id];
        const answered = cur === "yes" || cur === "no";
        card.classList.toggle("is-answered", answered);
        for (const b of buttons) {
          const val = b.dataset.fv || "";
          const active = answered ? cur === val : val === "";
          b.classList.toggle("active", active);
          b.setAttribute("aria-pressed", String(active));
          b.title = val === "" ? "Unanswered (not saved)" : val === "yes" ? "Fault present (Yes)" : "Fault not present (No)";
        }
      };
      for (const b of buttons) {
        b.addEventListener("click", () => {
          const val = b.dataset.fv || "";
          const cur = state.labelRubricVerdicts[fault.id];
          const next = val === "" ? "" : (cur === val ? "" : val);
          if (next) state.labelRubricVerdicts[fault.id] = next;
          else delete state.labelRubricVerdicts[fault.id];
          syncRow();
          if (countEl) countEl.textContent = String(answeredCount());
        });
      }
      syncRow();
      wrap.appendChild(card);
    }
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
      if (state.labelLoop && markRangeIsValid() && currentMs >= state.markEndMs) {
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
    state.markStartMs = 0;
    state.markEndMs = 0;
    state.markStartSet = false;
    state.markEndSet = false;
    state.labelRubricVerdicts = {};
    state.labelRubricExercise = null;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const video = videoId ? (state.index?.videos || []).find((v) => v.video_id === videoId) : null;
    if (!video) {
      state.labelCurrentVideoId = null;
      $("labelExercise").value = "";
      if (vid.getAttribute("src")) {
        vid.removeAttribute("src");
        vid.load();
      }
      $("labelStageIdle").classList.remove("hidden");
      $("labelStageLoading").classList.add("hidden");
      $("labelTimeReadout").textContent = "0.0s / 0.0s";
      $("labelScrubber").value = "0";
      updateClipRange();
      renderLabelRubricFaults();
      renderLabels(state.index?.labels || []);
      syncLabelTransportControls();
      syncLabelControls();
      return;
    }

    state.labelCurrentVideoId = videoId;
    $("labelExercise").value = String(video.exercise_id || "").trim();
    populateLabelExerciseDatalist();
    renderLabelRubricFaults(true);
    updateClipRange();
    renderLabels(state.index?.labels || []);
    canvas.width = video.width || 640;
    canvas.height = video.height || 480;
    $("labelTimeReadout").textContent = `0.0s / ${formatClipSeconds(video.duration_ms || 0)}`;
    $("labelScrubber").value = "0";
    syncLabelTransportControls();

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
    if (vid.ended) vid.currentTime = state.labelLoop && markRangeIsValid() ? state.markStartMs / 1000 : 0;
    try {
      vid.playbackRate = state.labelSpeed;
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
    labelVideoEl.playbackRate = state.labelSpeed;
    updateLabelReadout();
    updateLabelTimeline();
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
    if (state.labelLoop) {
      labelVideoEl.currentTime = labelLoopStartSec();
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

  $("labelTimelineTrack")?.addEventListener("click", (e) => {
    if (!state.labelManualOverride) return;
    const vid = $("labelVideo");
    if (!vid || !vid.getAttribute("src")) return;
    const durationSec = Number.isFinite(vid.duration) && vid.duration > 0
      ? vid.duration
      : (labelSelectedVideo()?.duration_ms || 0) / 1000;
    if (!(durationSec > 0)) return;
    const rect = e.currentTarget.getBoundingClientRect();
    if (!(rect.width > 0)) return;
    const pct = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    vid.currentTime = pct * durationSec;
    updateLabelReadout();
  });

  $("btnMarkStart").addEventListener("click", () => {
    if (!state.labelManualOverride) return;
    const vid = $("labelVideo");
    state.markStartMs = Math.max(0, Math.round((vid.currentTime || 0) * 1000));
    state.markStartSet = true;
    if (state.markEndSet && state.markEndMs <= state.markStartMs) {
      state.markEndSet = false;
      state.markEndMs = 0;
    }
    updateClipRange();
  });

  $("btnMarkEnd").addEventListener("click", () => {
    if (!state.labelManualOverride) return;
    const vid = $("labelVideo");
    const currentMs = Math.max(0, Math.round((vid.currentTime || 0) * 1000));
    if (!state.markStartSet) {
      state.markStartMs = 0;
      state.markStartSet = true;
    }
    state.markEndMs = currentMs > state.markStartMs ? currentMs : state.markStartMs + 1500;
    state.markEndSet = true;
    updateClipRange();
  });

  $("labelExercise")?.addEventListener("input", () => {
    renderLabelRubricFaults();
  });

  $("btnLabelSpeed")?.addEventListener("click", () => {
    const rates = [1, 0.5, 0.25];
    const idx = rates.indexOf(state.labelSpeed);
    state.labelSpeed = rates[(idx + 1) % rates.length];
    const vid = $("labelVideo");
    if (vid) vid.playbackRate = state.labelSpeed;
    syncLabelTransportControls();
  });

  $("btnLabelLoop")?.addEventListener("click", () => {
    state.labelLoop = !state.labelLoop;
    syncLabelTransportControls();
  });

  $("btnLabelSkeleton")?.addEventListener("click", () => {
    state.labelShowSkeleton = !state.labelShowSkeleton;
    updateLabelOverlay();
    syncLabelTransportControls();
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
    if (!state.markStartSet || !state.markEndSet || state.markEndMs <= state.markStartMs) {
      showInlineBanner("labelError", "Mark the rep boundaries first: scrub to the start, press Mark Start ([), scrub to the end, press Mark End (]).", "error");
      return;
    }
    const exId = currentLabelExerciseId();
    if (!exId) {
      showInlineBanner("labelError", "Enter an exercise ID before saving.", "error");
      return;
    }

    const btn = $("btnSaveLabel");
    btn.disabled = true;
    const rubric = currentLabelRubric();
    const faultVerdicts = rubric
      ? (rubric.faults || [])
          .filter((f) => state.labelRubricVerdicts[f.id] === "yes" || state.labelRubricVerdicts[f.id] === "no")
          .map((f) => ({
            fault_id: f.id,
            decided_by: f.decided_by === "code" ? "code" : "llm",
            verdict: state.labelRubricVerdicts[f.id],
            confidence: 1.0,
            evidence_frame: null,
            reason: "",
          }))
      : [];
    const startMs = state.markStartMs;
    const endMs = state.markEndMs;
    try {
      const payload = {
        video_id: video.video_id,
        person_id: video.person_id,
        exercise_id: exId,
        start_ms: startMs,
        end_ms: endMs,
        quality: state.selectedQuality,
        notes: $("labelNotes").value.trim(),
      };
      if (faultVerdicts.length > 0) payload.fault_verdicts = faultVerdicts;
      await api("/api/labels", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      $("labelNotes").value = "";
      state.labelRubricVerdicts = {};
      renderLabelRubricFaults(true);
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
    const anyOpen = Boolean(
      state.activityDrawerOpen ||
      state.showTechDetails ||
      state.calibrationDrawerOpen ||
      state.lineDrawerOpen ||
      state.agentHandoffOpen ||
      state.stepTakeoverDrawerOpen ||
      state.clipInspector?.open
    );
    const backdrop = $("studioDrawerBackdrop");
    if (backdrop) {
      backdrop.classList.toggle("is-visible", anyOpen);
      backdrop.setAttribute("aria-hidden", String(!anyOpen));
    }
  }

  function closeHandoffAndTakeoverDrawers() {
    let changed = false;
    if (state.agentHandoffOpen) {
      state.agentHandoffOpen = false;
      const d = $("agentHandoffDrawer");
      if (d) {
        d.classList.remove("is-open");
        d.setAttribute("aria-hidden", "true");
      }
      const body = $("agentHandoffDrawerBody");
      if (body) {
        body.innerHTML = "";
        body.dataset.sig = "";
      }
      changed = true;
    }
    if (state.stepTakeoverDrawerOpen) {
      state.stepTakeoverDrawerOpen = false;
      const d = $("stepTakeoverDrawer");
      if (d) {
        d.classList.remove("is-open");
        d.setAttribute("aria-hidden", "true");
      }
      changed = true;
    }
    if (changed) {
      const handoffBtn = document.querySelector('#theaterActions [data-ws-action="toggle-handoff"]');
      if (handoffBtn) handoffBtn.setAttribute("aria-expanded", "false");
    }
  }

  function setAgentHandoffDrawerOpen(open) {
    const next = Boolean(open);
    if (next) {
      closeHandoffAndTakeoverDrawers();
      if (state.activityDrawerOpen) setActivityDrawerOpen(false);
      if (state.showTechDetails) {
        state.showTechDetails = false;
        applyTechDetailsToggle();
      }
      if (state.calibrationDrawerOpen) setCalibrationDrawerOpen(false);
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      if (state.clipInspector?.open) setClipInspectorOpen(false);
    }
    state.agentHandoffOpen = next;
    const drawer = $("agentHandoffDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", next);
      drawer.setAttribute("aria-hidden", String(!next));
    }
    renderHandoffPanel(getTheaterStationId());
    syncStudioBackdrop();
  }

  function setStepTakeoverDrawerOpen(open) {
    const next = Boolean(open);
    if (next) {
      closeHandoffAndTakeoverDrawers();
      if (state.activityDrawerOpen) setActivityDrawerOpen(false);
      if (state.showTechDetails) {
        state.showTechDetails = false;
        applyTechDetailsToggle();
      }
      if (state.calibrationDrawerOpen) setCalibrationDrawerOpen(false);
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      if (state.clipInspector?.open) setClipInspectorOpen(false);
    }
    state.stepTakeoverDrawerOpen = next;
    const drawer = $("stepTakeoverDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", next);
      drawer.setAttribute("aria-hidden", String(!next));
    }
    renderTakeoverPanel(getTheaterStationId());
    syncStudioBackdrop();
  }

  function closeAllStudioDrawers() {
    if (state.activityDrawerOpen) setActivityDrawerOpen(false);
    if (state.showTechDetails) {
      state.showTechDetails = false;
      applyTechDetailsToggle();
    }
    if (state.calibrationDrawerOpen) setCalibrationDrawerOpen(false);
    if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
    if (state.clipInspector?.open) setClipInspectorOpen(false);
    if (state.agentHandoffOpen) setAgentHandoffDrawerOpen(false);
    if (state.stepTakeoverDrawerOpen) setStepTakeoverDrawerOpen(false);
    adrClosePopovers();
  }

  $("studioDrawerBackdrop")?.addEventListener("click", closeAllStudioDrawers);
  $("btnCloseAgentHandoffDrawer")?.addEventListener("click", () => setAgentHandoffDrawerOpen(false));
  $("btnCloseStepTakeoverDrawer")?.addEventListener("click", () => setStepTakeoverDrawerOpen(false));

  function syncStep6ManualView() {
    const showManualClip = Boolean(isStepTakenOver("labels") && state.step6ManualClipOpen);
    const queueView = $("step6QueueView");
    const manualPanel = $("labelManualOverridePanel");
    if (queueView) queueView.classList.toggle("hidden", showManualClip);
    if (manualPanel) manualPanel.classList.toggle("hidden", !showManualClip);
    if (showManualClip) {
      renderLabelRubricFaults();
      const vid = $("labelVideo");
      if (vid && !vid.getAttribute("src")) loadLabelClip($("labelSourceSelect")?.value || "");
      updateClipRange();
      syncLabelTransportControls();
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
      if (state.clipInspector?.open) setClipInspectorOpen(false);
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      closeHandoffAndTakeoverDrawers();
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
      if (state.clipInspector?.open) setClipInspectorOpen(false);
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      closeHandoffAndTakeoverDrawers();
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
      if (state.clipInspector?.open) setClipInspectorOpen(false);
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      closeHandoffAndTakeoverDrawers();
      refreshCalibration();
    }
    syncStudioBackdrop();
  }

  $("btnToggleCalibration")?.addEventListener("click", () => setCalibrationDrawerOpen(!state.calibrationDrawerOpen));
  $("btnCloseCalibration")?.addEventListener("click", () => setCalibrationDrawerOpen(false));
  $("btnCloseClipInspector")?.addEventListener("click", () => setClipInspectorOpen(false));
  $("btnCloseExperimentLineDrawer")?.addEventListener("click", () => adrSetLineDrawerOpen(false));

  function pauseClipInspectorMedia() {
    ["inspectorVideo", "wsDotsVideo"].forEach((id) => {
      const v = $(id);
      if (v && typeof v.pause === "function") {
        try { v.pause(); } catch {}
      }
    });
  }

  function setClipInspectorOpen(open) {
    const next = Boolean(open);
    if (!next) pauseClipInspectorMedia();
    state.clipInspector.open = next;
    const drawer = $("clipInspectorDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", next);
      drawer.setAttribute("aria-hidden", String(!next));
    }
    if (next) {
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
      if (state.calibrationDrawerOpen) {
        state.calibrationDrawerOpen = false;
        $("calibrationDrawer")?.classList.remove("is-open");
        $("calibrationDrawer")?.setAttribute("aria-hidden", "true");
      }
      if (state.lineDrawerOpen) adrSetLineDrawerOpen(false);
      closeHandoffAndTakeoverDrawers();
    }
    syncStudioBackdrop();
  }

  function openClipInspector(videoId, mode = "video") {
    if (!videoId) return;
    const prevVid = state.clipInspector.videoId;
    const prevMode = state.clipInspector.mode;
    if (prevVid !== videoId || prevMode !== mode) pauseClipInspectorMedia();
    state.clipInspector.mode = mode === "dots" ? "dots" : "video";
    state.clipInspector.videoId = videoId;
    if (state.clipInspector.mode === "dots") {
      state.selectedDotsVideoId = videoId;
      state.autoSeekedForVideoId = null;
    } else {
      state.selectedStageVideoId = videoId;
    }
    setClipInspectorOpen(true);
    renderClipInspector();
  }

  document.addEventListener("toggle", (e) => {
    if (e.target?.id === "ws7MethodDetails") state.step7MethodOpen = Boolean(e.target.open);
  }, true);

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      if (state.profileModal.open) closeExerciseProfileModal();
      if (state.methodPreview.open) closeMethodPreviewModal();
      if (state.sessionPopoverOpen || state.linePopoverOpen) {
        adrClosePopovers();
        return;
      }
      closeAllStudioDrawers();
    }
  });

  // ADR-038 sidebar session control (outside #panel-training delegation root).
  $("adrSessionButton")?.addEventListener("click", (e) => {
    e.preventDefault();
    e.stopPropagation();
    adrTogglePopover("session");
  });
  $("adrSessionPopover")?.addEventListener("click", (e) => {
    const select = e.target.closest("[data-adr-session-select]");
    if (select) {
      e.preventDefault();
      adrSwitchSession(select.dataset.adrSessionSelect);
      return;
    }
    const rename = e.target.closest("[data-adr-session-rename]");
    if (rename) {
      e.preventDefault();
      state.adrSessionRenameId = state.adrSessionRenameId === rename.dataset.adrSessionRename ? null : rename.dataset.adrSessionRename;
      adrRenderSessionPopover();
      return;
    }
    const archive = e.target.closest("[data-adr-session-archive]");
    if (archive) {
      e.preventDefault();
      const sid = archive.dataset.adrSessionArchive;
      const status = archive.dataset.adrSessionStatus || "archived";
      adrPatchSession(sid, { status }).then(() => showToast(status === "archived" ? "Training session archived." : "Training session restored.", "ok")).catch((err) => showToast(`Could not update session: ${err.message}`, "error"));
      return;
    }
    const purgeAction = e.target.closest("[data-adr-purge-action]");
    if (purgeAction) {
      e.preventDefault();
      e.stopPropagation();
      adrHandlePurgeActionEl(purgeAction);
      return;
    }
    const gcAction = e.target.closest("[data-adr-gc-action]");
    if (gcAction) {
      e.preventDefault();
      e.stopPropagation();
      adrHandleGcActionEl(gcAction);
      return;
    }
    const toggleNew = e.target.closest("[data-adr-toggle-new-session]");
    if (toggleNew) {
      e.preventDefault();
      state.adrNewSessionOpen = !state.adrNewSessionOpen;
      adrRenderSessionPopover();
    }
  });
  $("adrSessionPopover")?.addEventListener("input", (e) => {
    if (e.target?.id === "adrNewSessionTitle") state.adrNewSessionTitle = e.target.value || "";
    if (e.target?.dataset?.adrPurgeConfirmInput !== undefined) adrHandlePurgeConfirmInput(e.target);
  });
  $("adrSessionPopover")?.addEventListener("submit", (e) => {
    if (e.target?.dataset?.adrPurgeApplyForm) {
      e.preventDefault();
      e.stopPropagation();
      const sid = e.target.dataset.adrPurgeApplyForm;
      adrSyncPurgeConfirmFromDom(sid);
      adrSubmitPurgeApply(sid);
      return;
    }
    if (e.target && (e.target.id === "adrNewSessionForm" || e.target.dataset.adrSessionRenameForm)) {
      e.preventDefault();
      handleWorkspaceSubmit(e.target);
    }
  });
  window.addEventListener("resize", () => {
    if (state.sessionPopoverOpen) adrPositionSessionPopover();
  });
  // Capture phase runs before popover click handlers re-render their innerHTML,
  // so remember whether the click started inside a popover before nodes detach.
  document.addEventListener("click", (e) => {
    const t = e.target;
    state.adrClickInsidePopover = Boolean(
      t && t.closest && (t.closest(".adr-popover") || t.closest(".adr-session-wrap") || t.closest("[data-adr-pop-toggle]"))
    );
  }, true);
  document.addEventListener("click", () => {
    if (!state.sessionPopoverOpen && !state.linePopoverOpen) return;
    if (state.adrClickInsidePopover) return;
    adrClosePopovers();
  });

  $("btnCloseProfileModal")?.addEventListener("click", closeExerciseProfileModal);
  $("btnProfileModalCancel")?.addEventListener("click", closeExerciseProfileModal);
  $("exerciseProfileModal")?.addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeExerciseProfileModal();
  });
  $("btnSaveProfileModal")?.addEventListener("click", (e) => saveExerciseProfileModal(e.currentTarget));
  $("btnCloseMethodPreview")?.addEventListener("click", closeMethodPreviewModal);
  $("btnMethodPreviewClose")?.addEventListener("click", closeMethodPreviewModal);
  $("methodPreviewModal")?.addEventListener("click", (e) => {
    if (e.target === e.currentTarget) closeMethodPreviewModal();
  });

  async function fetchRubrics() {
    try {
      const data = await api("/api/rubrics");
      state.rubrics = Array.isArray(data) ? data : [];
      populateLabelExerciseDatalist();
      renderLabelRubricFaults();
      fetchExercises();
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
    splits: "Person Splits",
    reps: "Rep Cards",
    labels: "Rep Labels",
    trained: "Train & Compare",
    bundle: "Load Bundle",
  };

  const STEP_GROUPS = [
    { id: "inputs", num: "1", label: "01 · Inputs", range: "Steps 1–2", ids: ["seeing_model", "videos"] },
    { id: "prep", num: "2", label: "02 · Prep", range: "Steps 3–5", ids: ["dots", "splits", "reps"] },
    { id: "review", num: "3", label: "03 · Review", range: "Step 6", ids: ["labels"] },
    { id: "model", num: "4", label: "04 · Model", range: "Steps 7–8", ids: ["trained", "bundle"] },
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
        "Help me with Step 1 (Seeing Model) over MCP. Use the compact context above; refresh health/status only if stale.\n" +
        "1. Call `models_catalog` and `models_list`; compare only candidates relevant to our clips.\n" +
        "2. Recommend a commercially clean Apache-2.0 model: MoveNet Lightning for speed, Thunder for slower stretches and lying-down poses.\n" +
        "3. Ask before downloading or switching. Prefer `models_download` with `wait: false` plus `jobs_wait`, then `models_use`. Confirm the active skeleton and licence.",
    },
    videos: {
      title: "Import exercise videos",
      purpose: "Bring in real exercise clips from this computer or a public dataset manifest. Record person IDs, camera view, and dataset licence so later steps stay clean and compliant.",
      cli: "motions videos import --path ./clip.mp4 --person-id person_01 --exercise-id squat",
      mcpTools: "dataset_import, videos_import, videos_list",
      prompt:
        "Help me with Step 2 (Videos) over MCP. Use the compact context above; call `videos_list` only if current import details are needed.\n" +
        "1. Ask where the videos/manifest live, which exercise(s) they cover, and their dataset licence before importing.\n" +
        "2. Prefer `dataset_import` for manifests (preserves licence, dataset, and camera_view metadata), or `videos_import` for single files (`path`, `person_id`, `exercise_id`, optional `camera_view` and `licence`).\n" +
        "3. Report total clips and unique `person_id`s; warn me if fewer than 2 people make unseen-person testing unreliable.",
    },
    dots: {
      title: "Extract body dots",
      purpose: "Run the seeing model over each imported clip to save joint positions and confidence scores over time. The judging model learns from these dot tables, never raw pixels.",
      cli: "motions extract --wait",
      mcpTools: "extract_dots, jobs_wait, videos_dots_summary",
      prompt:
        "Help me run Step 3 (Body Dots) over MCP. Confirm the active seeing model and imported videos from the compact context; refresh only if stale.\n" +
        "1. Run `extract_dots` with `skip_existing: true`, `wait: false`; track with `jobs_wait`/`jobs_get`.\n" +
        "2. Inspect only failed-job logs needed to explain missing models, unreadable videos, or low-confidence detections.\n" +
        "3. Use `videos_dots_summary` on processed clips for frame counts and mean keypoint scores; confirm `pose_model_sha256` matches the active seeing model.",
    },
    splits: {
      title: "Split by person, never by clip",
      purpose: "Hold out whole people for validation and testing so the model cannot memorize body shapes. Locking the test split freezes it for honest before/after comparisons.",
      cli: "motions splits auto",
      mcpTools: "splits_auto, splits_lock, videos_update",
      prompt:
        "Help me with Step 4 (Person Splits) over MCP. Start from the compact split snapshot; fetch `videos_list` only if person-level details are needed.\n" +
        "1. Verify `split_health.ok` (no person in more than one split) and warn if fewer than 2 unique people make testing unreliable.\n" +
        "2. Run `splits_auto` (train_ratio 0.7, val_ratio 0.15 unless I say otherwise) and show people counts per split.\n" +
        "3. Do NOT call `splits_lock` until I explicitly confirm; it permanently freezes test membership.",
    },
    reps: {
      title: "Build rep evidence cards",
      purpose: "Find repetitions in body dots and turn each one into a picture grid, joint-angle chart, and checklist card that reviewers can judge consistently.",
      cli: "motions reps propose --wait",
      mcpTools: "reps_propose, jobs_wait, reps_list",
      prompt:
        "Help me with Step 5 (Rep Cards) over MCP. Use the compact dot/card snapshot; call `reps_list` only for current card details.\n" +
        "1. Run `reps_propose` (`wait: false`, `keyframes: 9`) and track with `jobs_wait`.\n" +
        "2. Summarize card counts by exercise and clips with 0 reps, including likely causes (wrong exercise label, camera angle, or too few cycles). Inspect only the relevant failures.",
    },
    labels: {
      title: "Label and verify reps",
      purpose: "AI reviewers score each rep against its exercise checklist while code checks measurements and flags contradictions. Only Accepted or Gold reps are used to train.",
      cli: "motions label next --help",
      mcpTools: "label_next_task, label_submit, label_disputed, label_resolve, label_calibrate",
      prompt:
        "Start a rep labeling session over MCP; you are the reviewer, so no external API key is needed. Use the compact queue snapshot and call `label_summary` only if it is stale.\n" +
        "1. Call `rubrics_list` for active faults. Pull one task with `label_next_task(model=\"<your-model-name>\", image_format=\"jpeg\")`; after seeing an exercise reference once, pass `include_reference: false`.\n" +
        "2. Inspect only the current card's `grid.png`, `chart.png`, and `metrics.json`. Answer every active LLM fault (`yes`, `no`, or `cant_tell`) with frame evidence, then `label_submit`.\n" +
        "3. Call `label_release` for unfinished leases. Report concise consensus counts and disputed reps (`label_disputed`), not full label history. If I want batch labeling instead, explain that `label_autolabel` needs a server-side API-key env and run a 20–30 item pilot before mass labeling.",
    },
    trained: {
      title: "Train and benchmark models",
      purpose: "Compare Angle Rules, TCN, JEPA, and MAE on locked person-level test splits.",
      cli: "motions train --wait",
      mcpTools: "train_start, jobs_wait, runs_list, benchmark_get",
      prompt:
        "Help me run Step 7 (Train & Benchmark) over MCP. Use the compact label/split/budget snapshot; call `server_health` only to confirm fresh Python/accelerator readiness.\n" +
        "1. Confirm accepted/gold labels in BOTH train and test. Ask before `splits_lock` (if needed) and `train_start`; remember training locks the test split after pre-flight. Use `wait: false` and `jobs_wait`.\n" +
        "2. Select models on val or an internal train holdout—never locked test. Afterward, use `benchmark_get` and line-scoped `runs_list`; fetch `runs_get` only for finalists.\n" +
        "3. Explain the winner, baseline comparison, budgeted locked-test score, and whether promotion updated the live bundle.",
    },
    bundle: {
      title: "Verify and use your model",
      purpose: "Package the winning ONNX judging model, seeing model checksums, and bridge settings into one self-contained bundle folder for private on-device Testing.",
      cli: "motions bundle verify",
      mcpTools: "bundle_verify, bundle_load, runs_promote",
      prompt:
        "Help me with Step 8 (Bundle) over MCP. Use the compact champion/bundle snapshot; call line-scoped `runs_list` only if run details are needed.\n" +
        "1. Run `bundle_verify` for the manifest, bridge version, pose/judging SHA-256 checksums, and ONNX smoke inference. Report failures plainly.\n" +
        "2. If verification passes and another bundle is loaded, ask before `bundle_load`. Never call `runs_promote` without my explicit confirmation.\n" +
        "3. Tell me when the verified bundle is ready for human evaluation in Testing.",
    },
  };

  function buildFirstTimeSetupPrompt() {
    return (
      "Help me with first-time `motions-lab` setup over MCP. Do not change anything yet.\n" +
      "1. Use the compact readiness context above; refresh `server_health` and scoped `pipeline_status` only if facts are stale or missing.\n" +
      "2. Explain in plain English what motions does and what is ready/missing: ffmpeg, Python training, seeing model, videos, labels, and loaded bundle.\n" +
      "3. Ask my goal, exercise(s), video/dataset location and licence, and whether I want guided steps or end-to-end. For labeling, ask visual agent review versus batch auto-label (API key), and whether clinician gold labels exist.\n" +
      "4. Stop after a short plan. Ask before downloads, imports, `splits_lock`, training, or promotion."
    );
  }

  function buildFullPipelinePrompt() {
    return (
      "Guide me through the `motions` 8-step pipeline from the compact context above, one decision at a time.\n" +
      "1. Explain what is done and next in plain English; ask only for missing inputs (exercise, dataset/videos, person IDs, licence). Refresh status only if stale.\n" +
      "2. Fetch only task-specific details. Enforce dataset licence hygiene and strict person-level splits; select models on val/internal holdout, never locked test.\n" +
      "3. Use `wait: false` + `jobs_wait` for slow jobs. Ask before `splits_lock`, `train_start`, `runs_combine`, `runs_promote`, or destructive actions.\n" +
      "4. For labeling, ask visual review (`label_next_task`/`label_submit`) versus `label_autolabel` (server API key); calibrate only when expert gold labels exist.\n" +
      "5. After training, compare `benchmark_get` and line-scoped `runs_list`, fetching finalist `runs_get` reports only as needed. Verify with `bundle_verify`; ask before `bundle_load` or promotion."
    );
  }

  function getStepMeta(stepId) {
    return STEP_WORKSPACE_META[stepId] || STEP_WORKSPACE_META.seeing_model;
  }

  function parseRunNumber(runId) {
    const m = /^run_(\d+)$/.exec(String(runId || "").trim());
    return m ? Number(m[1]) : null;
  }

  function getCurrentRunContext() {
    const sr = state.pipelineStatus?.run || null;
    const runs = state.trainingRuns || [];
    const latestRunEntry = runs.reduce((best, r) => {
      if (!r) return best;
      if (!best) return r;
      const bKey = Number(best.created_at_ms || 0);
      const rKey = Number(r.created_at_ms || 0);
      if (rKey !== bKey) return rKey > bKey ? r : best;
      return (parseRunNumber(r.run_id) || 0) > (parseRunNumber(best.run_id) || 0) ? r : best;
    }, null);

    const completedRuns = Math.max(Number(sr?.completed_runs ?? 0), runs.length);
    const activeRunId = sr?.active_run_id || state.activeRunId || null;
    const activeRunNumber = sr?.active_run_number ?? parseRunNumber(activeRunId);
    const latestRunId = sr?.latest_run_id || latestRunEntry?.run_id || null;
    const latestRunNumber = sr?.latest_run_number ?? parseRunNumber(latestRunId) ?? (completedRuns > 0 ? completedRuns : null);
    const latestRunStatus = sr?.latest_run_status || latestRunEntry?.status || null;

    const liveJobs = Object.values(state.activeJobs || {}).filter((j) => j && !isTerminalJobStatus(j.status));
    const liveTrainJob = liveJobs.find((j) => j.kind === "train_benchmark") || null;
    const liveWorkingSteps = [];
    for (const j of liveJobs) {
      if (j.step_id && !liveWorkingSteps.includes(j.step_id)) liveWorkingSteps.push(j.step_id);
    }
    if (Object.keys(state.activeLeasesByRep || {}).length > 0 && !liveWorkingSteps.includes("labels")) {
      liveWorkingSteps.push("labels");
    }

    let phase = sr?.phase || (completedRuns > 0 && state.bundleLoaded ? "complete" : "in_progress");
    let hasChanges = Boolean(sr?.has_changes_since_last_run);
    let currentNumber = Number(sr?.current_number) || (completedRuns > 0 && !hasChanges ? (latestRunNumber || completedRuns) : (latestRunNumber || completedRuns) + 1);
    let currentId = sr?.current_id || `run_${String(currentNumber).padStart(4, "0")}`;
    let changeReasons = Array.isArray(sr?.change_reasons) ? sr.change_reasons.slice() : [];
    let isNextRun = completedRuns > 0 && (hasChanges || phase !== "complete");

    if (liveTrainJob) {
      phase = "training";
      if (liveTrainJob.run_id) {
        currentId = liveTrainJob.run_id;
        currentNumber = parseRunNumber(currentId) || currentNumber;
      } else if (completedRuns > 0 && !isNextRun) {
        currentNumber = (latestRunNumber || completedRuns) + 1;
        currentId = `run_${String(currentNumber).padStart(4, "0")}`;
      }
      isNextRun = completedRuns > 0;
      hasChanges = isNextRun || hasChanges;
      if (!changeReasons.some((r) => r.includes(currentId))) {
        changeReasons.push(`training ${currentId}`);
      }
    } else if (completedRuns > 0 && phase === "complete" && liveWorkingSteps.length > 0) {
      phase = "in_progress";
      isNextRun = true;
      hasChanges = true;
      currentNumber = (latestRunNumber || completedRuns) + 1;
      currentId = `run_${String(currentNumber).padStart(4, "0")}`;
    }

    return {
      currentNumber,
      currentId,
      phase,
      completedRuns,
      activeRunId,
      activeRunNumber,
      latestRunId,
      latestRunNumber,
      latestRunStatus,
      isNextRun,
      hasChanges,
      changeReasons,
      liveWorkingSteps,
      serverPhase: sr?.phase || null,
    };
  }

  function syncSidebarTrainingBadge(runCtx = null) {
    const badgeEl = $("sidebarTrainingBadge");
    if (!badgeEl) return;
    const ctx = runCtx || getCurrentRunContext();
    const steps = getStepsForRender();
    const doneInRun = steps.filter((s) => {
      if (ctx.isNextRun && (s.id === "trained" || s.id === "bundle")) return false;
      return Boolean(s.done || s.run_state === "done" || s.run_state === "reused");
    }).length;
    if (ctx.completedRuns === 0 && ctx.phase !== "complete") {
      badgeEl.className = "nav-badge";
      setText(badgeEl, `${doneInRun}/${STEP_ORDER.length}`);
      badgeEl.title = `Run ${ctx.currentNumber} · ${doneInRun} of ${STEP_ORDER.length} steps ready`;
    } else {
      const isBusy = ctx.phase === "training" || ctx.liveWorkingSteps.length > 0;
      badgeEl.className = `nav-badge ${ctx.phase === "complete" && !isBusy ? "is-pass" : "is-active"}`;
      setText(badgeEl, `Run ${ctx.currentNumber}`);
      badgeEl.title = ctx.phase === "complete" && !isBusy
        ? `Run ${ctx.currentNumber} complete${ctx.activeRunNumber ? ` · Live in Testing: Run ${ctx.activeRunNumber}` : ""}`
        : `Working on Run ${ctx.currentNumber}${ctx.activeRunNumber ? ` · Live in Testing: Run ${ctx.activeRunNumber}` : ""}`;
    }
  }

  function getStepsForRender() {
    const serverSteps = Array.isArray(state.pipelineStatus?.steps) ? state.pipelineStatus.steps : [];
    return STEP_ORDER.map((id) => {
      const s = serverSteps.find((it) => it && it.id === id);
      return s || { id, title: SPINE_SHORT_TITLES[id], done: false, run_state: "pending", detail: "", blocked_reason: null };
    });
  }

  function getPipelineTargetStepId() {
    const runCtx = getCurrentRunContext();
    const steps = getStepsForRender();
    const isStepDoneRaw = (s) => {
      if (!s) return false;
      if (runCtx.isNextRun && (s.id === "trained" || s.id === "bundle")) return false;
      return Boolean(s.done || s.run_state === "done" || s.run_state === "reused");
    };
    const naId = state.pipelineStatus?.next_action?.step_id;
    if (naId && STEP_ORDER.includes(naId) && !isStepDoneRaw(steps.find((s) => s.id === naId))) return naId;
    const firstUndone = steps.find((s) => !isStepDoneRaw(s));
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
    if (state.selectedStationId === "labels" && stepId !== "labels" && state.labelPlaying) {
      stopLabelPlayback();
    }
    if (state.clipInspector?.open && stepId !== "videos" && stepId !== "dots") {
      setClipInspectorOpen(false);
    }
    state.followLiveStage = Boolean(opts.followLive);
    state.selectedStationId = stepId;
    state.trainingSubTab = "step";
    if (!state.sidebarTrainingExpanded) {
      applySidebarTrainingExpanded(true, false);
    }
    if (state.activeTab !== "training") {
      setActiveTab("training", false);
    }
    if (opts.updateHash !== false && state.activeTab === "training") {
      const hashTarget = `#training/${stepId}`;
      if (location.hash !== hashTarget) history.replaceState(null, "", hashTarget);
    }
    renderTrainingWorkspace();
  }

  function setTrainingSubTab(subTab, opts = {}) {
    if (subTab === "dataset") {
      const dsIds = ["seeing_model", "videos", "dots", "splits", "reps"];
      const panelMap = { model: "seeing_model", import: "videos", prep: "dots" };
      const mapped = (opts.panel && panelMap[opts.panel])
        || dsIds.find((id) => !getStepsForRender().find((s) => s.id === id)?.done)
        || "videos";
      selectPipelineStep(mapped, { followLive: false });
      return;
    }
    if (subTab === "review" || subTab === "labels") {
      selectPipelineStep("labels", { followLive: false });
      return;
    }
    if (subTab === "models") {
      const runs = state.trainingRuns || [];
      selectPipelineStep(runs.length > 0 && !state.bundleLoaded ? "bundle" : "trained", { followLive: false });
      return;
    }
    if (STEP_ORDER.includes(subTab)) {
      selectPipelineStep(subTab, { followLive: false });
      return;
    }
    if (state.labelPlaying) stopLabelPlayback();
    if (state.clipInspector?.open) setClipInspectorOpen(false);
    state.trainingSubTab = "overview";
    if (state.activeTab === "training" && location.hash !== "#training") {
      history.replaceState(null, "", "#training");
    }
    renderTrainingWorkspace();
  }

  function stepShortMeta(stepId, info, runCtx = null) {
    const ctx = runCtx || getCurrentRunContext();
    const videos = state.index?.videos || [];
    const models = state.index?.models || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const cards = state.repCards || [];
    const items = buildLabelBrowserItems();
    const readyLabels = items.filter((it) => it.status === "accepted" || it.status === "gold").length;
    const runs = state.trainingRuns || [];
    if (info?.runningJob) {
      const pct = Math.round(Math.max(0, Math.min(1, Number(info.runningJob.progress) || 0)) * 100);
      return `${pct}%`;
    }
    switch (stepId) {
      case "seeing_model":
        if (info?.runState === "reused") return "Reused";
        if (!models.length) return "None";
        return state.index?.active_pose_model_id ? "Active" : "Pick one";
      case "videos":
        return videos.length ? `${videos.length} clip${videos.length === 1 ? "" : "s"}` : "0 clips";
      case "dots":
        return videos.length ? `${withDots}/${videos.length}` : "Waiting";
      case "splits": {
        if (state.pipelineStatus?.split_health?.ok === false && videos.length > 0) return "Leak";
        const recs = state.pipelineStatus?.split_health?.summary?.recordings_per_split || {};
        const tr = Number(recs.train || 0);
        const va = Number(recs.val || 0);
        const te = Number(recs.test || 0);
        return tr + va + te > 0 ? `${tr}/${va}/${te}` : "Unset";
      }
      case "reps":
        if (cards.length > 0) return `${cards.length} card${cards.length === 1 ? "" : "s"}`;
        return videos.some((v) => v.reps_proposed) ? "0 found" : "Pending";
      case "labels":
        if (info?.disputedCount > 0) return `${info.disputedCount} disp.`;
        return items.length > 0 ? `${readyLabels}/${items.length}` : "Empty";
      case "trained":
        if (info?.runState === "pending" && ctx.isNextRun) return `Run ${ctx.currentNumber}`;
        return runs.length > 0 ? `Run ${ctx.latestRunNumber || runs.length}` : "Not run";
      case "bundle":
        if (info?.runState === "pending" && ctx.isNextRun) {
          return ctx.activeRunNumber ? `Live: R${ctx.activeRunNumber}` : `Run ${ctx.currentNumber}`;
        }
        if (state.bundleLoaded) {
          return ctx.activeRunNumber ? `Live · R${ctx.activeRunNumber}` : "Loaded";
        }
        return "Not loaded";
      default:
        return "";
    }
  }

  function computePipelineStages() {
    const runCtx = getCurrentRunContext();
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const sh = state.pipelineStatus?.split_health;
    const recs = sh?.summary?.recordings_per_split || {};
    const tr = Number(recs.train || 0);
    const te = Number(recs.test || 0);
    const splitHealthy = Boolean(sh?.ok) && tr > 0 && te > 0;
    const cards = state.repCards || [];
    const items = buildLabelBrowserItems();
    const readyLabels = items.filter((it) => it.status === "accepted" || it.status === "gold").length;
    const disputed = items.filter((it) => it.status === "disputed").length;
    const runs = state.trainingRuns || [];
    const hasSplitLeak = Boolean(videos.length > 0 && sh && sh.ok === false);

    const buildStageSteps = (ids) => ids.map((id) => {
      const idx = STEP_ORDER.indexOf(id);
      const info = computeStepStatus(id);
      const isWarn = id === "labels" && info.disputedCount > 0;
      const nodeContent = info.isWorking
        ? `<span class="mini-spinner" aria-hidden="true"></span>`
        : info.isError
          ? "!"
          : (info.runState === "done" || info.runState === "reused")
            ? `<svg class="icon" style="width:10px;height:10px" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3.5 8.2 3 3 6-6.5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
            : String(idx + 1);
      return {
        id,
        num: idx + 1,
        title: SPINE_SHORT_TITLES[id],
        meta: stepShortMeta(id, info, runCtx),
        done: info.done,
        satisfied: info.satisfied,
        runState: info.runState,
        isWorking: info.isWorking,
        isError: info.isError,
        isWarn,
        isTarget: info.isTarget,
        runningJob: info.runningJob,
        nodeContent,
      };
    });

    const stages = STEP_GROUPS.map((grp) => {
      const stageSteps = buildStageSteps(grp.ids);
      const targetStepId = (stageSteps.find((st) => st.isTarget && !st.satisfied)?.id)
        || (stageSteps.find((st) => st.isWorking)?.id)
        || (stageSteps.find((st) => !st.satisfied)?.id)
        || grp.ids[0];
      const working = stageSteps.some((st) => st.isWorking);
      const error = grp.id === "prep" ? hasSplitLeak : stageSteps.some((st) => st.isError);
      const warn = grp.id === "review" ? disputed > 0 : false;
      const allReused = stageSteps.length > 0 && stageSteps.every((st) => st.runState === "reused");
      const allSatisfied = stageSteps.every((st) => st.satisfied);
      const done = !working && !error && !allReused && allSatisfied && (grp.id !== "review" || disputed === 0);
      const reused = !working && !error && allReused;

      let pct = 0;
      if (grp.id === "inputs") {
        pct = (stageSteps[0]?.satisfied ? 50 : 0) + (stageSteps[1]?.satisfied ? 50 : 0);
      } else if (grp.id === "prep") {
        const dotsPart = videos.length > 0 ? Math.round((withDots / videos.length) * 34) : 0;
        const splitsPart = stageSteps[1]?.satisfied ? 33 : 0;
        const repsPart = stageSteps[2]?.satisfied ? 33 : 0;
        pct = videos.length === 0 ? 0 : Math.min(100, dotsPart + splitsPart + repsPart);
        if (working && pct >= 100) pct = 99;
      } else if (grp.id === "review") {
        const labelsSt = stageSteps[0];
        if (labelsSt?.satisfied && disputed === 0 && !working) {
          pct = 100;
        } else if (labelsSt?.runningJob) {
          pct = Math.max(5, Math.min(99, Math.round((Number(labelsSt.runningJob.progress) || 0) * 100)));
        } else if (items.length > 0) {
          pct = Math.min(99, Math.round((readyLabels / items.length) * 100));
        } else {
          pct = 0;
        }
      } else if (grp.id === "model") {
        const trainedSt = stageSteps[0];
        const bundleSt = stageSteps[1];
        if (trainedSt?.isWorking) {
          pct = Math.round(Math.max(0.05, Math.min(1, Number(trainedSt.runningJob?.progress) || 0.05)) * 85);
        } else if (trainedSt?.satisfied && bundleSt?.satisfied) {
          pct = 100;
        } else if (trainedSt?.satisfied) {
          pct = 50;
        } else {
          pct = 0;
        }
      }

      return {
        id: grp.id,
        num: grp.num,
        label: grp.label,
        range: grp.range,
        pct,
        done,
        reused,
        working,
        error,
        warn,
        targetStepId,
        steps: stageSteps,
        note: grp.id === "review" ? "Accept or resolve disputed reps before Step 7." : "",
      };
    });

    let activeIdx = stages.findIndex((s) => s.working);
    if (activeIdx < 0) activeIdx = stages.findIndex((s) => !s.done && !s.reused);
    if (activeIdx < 0) activeIdx = 3;

    const allSteps = stages.flatMap((s) => s.steps);
    const stepsDoneCount = allSteps.filter((st) => st.done).length;
    const stepsSatisfiedCount = allSteps.filter((st) => st.satisfied).length;
    const overallPct = Math.round(stages.reduce((acc, s) => acc + s.pct, 0) / stages.length);
    return { stages, activeIdx, overallPct, stepsDoneCount, stepsSatisfiedCount, disputed, readyLabels, totalLabels: items.length, withDots, videos, splitHealthy, cards, runs, runCtx };
  }

  function getPromptPresetText(presetKey) {
    if (presetKey === "setup") return adrWithHandoffContext(buildFirstTimeSetupPrompt(), "setup");
    if (presetKey === "import") {
      return adrWithHandoffContext(
        "Set up Steps 1–2 from the compact context above; refresh only stale facts.\n" +
        "1. Call `models_catalog`/`models_list`, recommend an Apache-2.0 seeing model, and ask before download or switching.\n" +
        "2. Ask for video/manifest locations, exercises, person IDs, and dataset licence. Use `dataset_import` for manifests or `videos_import` for clips.\n" +
        "3. Report clip and unique-person counts, then stop before Step 3 unless I ask you to continue.",
        "import",
      );
    }
    if (presetKey === "prep") {
      return adrWithHandoffContext(
        "Run automated prep Steps 3–5 from the compact context above:\n" +
        "1. `extract_dots` (`skip_existing: true`, `wait: false`), tracked with `jobs_wait`.\n" +
        "2. `splits_auto`; verify `split_health.ok` and never lock test without asking me.\n" +
        "3. `reps_propose` (`keyframes: 9`, `wait: false`), then summarize rep counts and only the relevant failures.",
        "prep",
      );
    }
    if (presetKey === "label") return adrWithHandoffContext(STEP_WORKSPACE_META.labels.prompt, "label");
    if (presetKey === "train") {
      return adrWithHandoffContext(
        "Use the compact label/split/budget context above; refresh `server_health` only for Python/accelerator readiness.\n" +
        "Confirm accepted/gold labels in both train and test, then ask before `splits_lock` and `train_start`. Use `wait: false` + `jobs_wait`.\n" +
        "Select on val/internal holdout, compare `benchmark_get` and line-scoped `runs_list`, and verify with `bundle_verify`. Ask before `bundle_load` or `runs_promote`.",
        "train",
      );
    }
    return adrWithHandoffContext(buildFullPipelinePrompt(), "pipeline");
  }

  function getAutoPresetKey(computed) {
    const isFirstTimeSetup = computed.stepsDoneCount === 0
      && computed.videos.length === 0
      && !state.index?.active_pose_model_id;
    if (isFirstTimeSetup) return "setup";
    const idx = computed.activeIdx;
    if (idx === 0) return "import";
    if (idx === 1) return "prep";
    if (idx === 2) return "label";
    return "train";
  }

  function trStageLabelForStep(stepId) {
    return groupLabelForStep(stepId);
  }

  function renderSidebarTrainingSteps() {
    const listEl = $("sidebarTrainingSteps");
    const trainingBtn = $("tab-btn-training");
    const isTraining = state.activeTab === "training";
    const isStepView = isTraining && state.trainingSubTab === "step";
    const activeStepId = isStepView ? getTheaterStationId() : null;

    if (trainingBtn) {
      trainingBtn.classList.toggle("active", isTraining && !isStepView);
      trainingBtn.classList.toggle("has-active-child", isStepView);
      trainingBtn.setAttribute("aria-selected", String(isTraining && !isStepView));
    }

    const runCtx = getCurrentRunContext();
    syncSidebarTrainingBadge(runCtx);
    if (!listEl) return;
    const items = STEP_ORDER.map((id, idx) => {
      const info = computeStepStatus(id);
      const isActive = activeStepId === id;
      const isWarn = id === "labels" && info.disputedCount > 0;
      const takeover = isStepTakenOver(id);
      return { id, num: idx + 1, title: SPINE_SHORT_TITLES[id], info, isActive, isWarn, takeover };
    });
    const sig = `${runCtx.currentNumber}|${runCtx.phase}|` + items.map((it) => `${it.id}:${it.isActive}:${it.info.runState}:${it.info.isWorking}:${it.info.isError}:${it.isWarn}:${it.info.isTarget}:${it.takeover}`).join("|");
    renderIntoIfChanged(listEl, sig, items.map(({ id, num, title, info, isActive, isWarn, takeover }) => {
      const stateCls = info.isWorking
        ? "is-working"
        : info.isError
          ? "is-error"
          : info.runState === "done"
            ? "is-done"
            : info.runState === "reused"
              ? "is-reused"
              : isWarn
                ? "is-warn"
                : info.isTarget
                  ? "is-target"
                  : "";
      const cls = ["sidebar-step-btn", stateCls, isActive ? "is-active" : ""].filter(Boolean).join(" ");
      const nodeHtml = info.isWorking
        ? `<span class="mini-spinner" aria-hidden="true"></span>`
        : info.isError
          ? "!"
          : (info.runState === "done" || info.runState === "reused")
            ? `<svg class="icon" style="width:10px;height:10px" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3.5 8.2 3 3 6-6.5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
            : String(num);
      const trailingHtml = takeover
        ? `<span class="sidebar-step-dot accent" title="Manual takeover active" aria-label="Manual takeover active"></span>`
        : info.isError
          ? `<span class="sidebar-step-dot error" title="Needs attention" aria-label="Needs attention"></span>`
          : isWarn
            ? `<span class="sidebar-step-dot warn" title="Disputed labels need review" aria-label="Disputed labels"></span>`
            : (info.isTarget && !info.satisfied && !info.isWorking)
              ? `<span class="sidebar-step-tag">Next</span>`
              : "";
      const reusedTip = info.runState === "reused" && runCtx.latestRunNumber
        ? ` — Carried over from Run ${runCtx.latestRunNumber}`
        : ` — ${info.badgeText}`;
      return `<button type="button" role="listitem" class="${cls}" data-sidebar-step="${id}" aria-current="${isActive ? "step" : "false"}" title="Run ${runCtx.currentNumber} · Step ${num} of ${STEP_ORDER.length}: ${escapeHtml(title)}${escapeHtml(reusedTip)}">
        <span class="sidebar-step-node">${nodeHtml}</span>
        <span class="sidebar-step-title">${escapeHtml(title)}</span>
        ${trailingHtml}
      </button>`;
    }).join(""));
  }

  function renderTrainingTabs(computed) {
    const sub = state.trainingSubTab || "overview";
    const isOverview = sub === "overview";
    const stationId = getTheaterStationId();
    const stepIdx = Math.max(0, STEP_ORDER.indexOf(stationId));

    $("trWorkspaceNav")?.classList.toggle("hidden", isOverview);
    $("trToolbarTitle")?.classList.toggle("sr-only", !isOverview);
    const trainingPanel = $("panel-training");
    if (trainingPanel) trainingPanel.dataset.station = isOverview ? "overview" : stationId;

    if (!isOverview) {
      setText($("trCrumbStage"), trStageLabelForStep(stationId));
      setText($("trCrumbStep"), `Step ${stepIdx + 1} of ${STEP_ORDER.length} · ${SPINE_SHORT_TITLES[stationId]}`);
      const prevBtn = $("trPrevStepBtn");
      if (prevBtn) {
        prevBtn.disabled = stepIdx <= 0;
        prevBtn.title = stepIdx > 0 ? `Previous: Step ${stepIdx} · ${SPINE_SHORT_TITLES[STEP_ORDER[stepIdx - 1]]}` : "First step";
      }
      const nextBtn = $("trNextStepBtn");
      if (nextBtn) {
        nextBtn.disabled = stepIdx >= STEP_ORDER.length - 1;
        nextBtn.title = stepIdx < STEP_ORDER.length - 1 ? `Next: Step ${stepIdx + 2} · ${SPINE_SHORT_TITLES[STEP_ORDER[stepIdx + 1]]}` : "Last step";
      }
    }

    const ovPanel = $("trViewOverview");
    if (ovPanel) {
      ovPanel.classList.toggle("active", isOverview);
      ovPanel.hidden = !isOverview;
    }
    const stepPanel = $("trViewStep");
    if (stepPanel) {
      stepPanel.classList.toggle("active", !isOverview);
      stepPanel.hidden = isOverview;
    }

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
    adrSyncLineButtons();
    const runCtx = computed.runCtx || getCurrentRunContext();
    const runPill = $("trRunPill");
    if (runPill) {
      let rpCls = "badge accent mono";
      let rpHtml = `Run ${runCtx.currentNumber}`;
      let rpSig = `run|${runCtx.currentNumber}|${runCtx.phase}|${runCtx.latestRunStatus || ""}`;
      if (runCtx.phase === "training") {
        rpCls = "badge working mono";
        rpHtml = `<span class="mini-spinner" aria-hidden="true"></span>Run ${runCtx.currentNumber} · Training`;
      } else if (runCtx.phase === "complete") {
        if (runCtx.latestRunStatus === "kept_as_archive") {
          rpCls = "badge neutral mono";
          rpHtml = `Run ${runCtx.currentNumber} · Archived`;
        } else {
          rpCls = "badge ok mono";
          rpHtml = `Run ${runCtx.currentNumber} · Live`;
        }
      }
      if (runPill.dataset.sig !== rpSig) {
        runPill.dataset.sig = rpSig;
        runPill.className = rpCls;
        runPill.innerHTML = rpHtml;
      }
    }

    const overallPill = $("trOverallPill");
    if (overallPill) {
      const activeNum = computed.activeIdx + 1;
      const remainingSteps = Math.max(0, STEP_ORDER.length - computed.stepsSatisfiedCount);
      const trainJob = getRunningJobForStep("trained");
      let text;
      let cls = "badge neutral mono";
      if (runCtx.phase === "training") {
        const pct = trainJob ? Math.round(Math.max(0, Math.min(1, Number(trainJob.progress) || 0)) * 100) : null;
        text = pct != null ? `Training Run ${runCtx.currentNumber} · ${pct}%` : `Training Run ${runCtx.currentNumber} · Stage 4 active`;
        cls = "badge accent mono";
      } else if (runCtx.phase === "complete") {
        text = runCtx.activeRunNumber && runCtx.activeRunNumber !== runCtx.currentNumber
          ? `Run ${runCtx.currentNumber} complete · Live: Run ${runCtx.activeRunNumber}`
          : `Run ${runCtx.currentNumber} complete · Live in Testing`;
        cls = "badge ok mono";
      } else if (runCtx.isNextRun) {
        text = `${remainingSteps} step${remainingSteps === 1 ? "" : "s"} left · Stage ${activeNum} active`;
        cls = "badge accent mono";
      } else {
        text = `${computed.stepsSatisfiedCount} / ${STEP_ORDER.length} steps · Stage ${activeNum} active`;
        cls = "badge accent mono";
      }
      setText(overallPill, text);
      overallPill.className = cls;
    }

    const hintEl = $("trPipelineHint");
    if (hintEl) {
      if (runCtx.isNextRun && runCtx.changeReasons.length > 0) {
        const liveTxt = runCtx.activeRunNumber ? ` · Live in Testing: Run ${runCtx.activeRunNumber}` : "";
        setText(hintEl, `${runCtx.changeReasons.slice(0, 2).join(" · ")}${liveTxt}`);
      } else if (runCtx.phase === "complete" && runCtx.completedRuns >= 1) {
        setText(hintEl, `Add new videos, adjust labels, or train in Step 7 to start Run ${runCtx.currentNumber + 1}`);
      } else {
        setText(hintEl, "Click any stage or numbered step below, or jump from the left sidebar");
      }
    }

    const flowEl = $("trPipelineFlow");
    if (flowEl) {
      const sig = `${runCtx.currentNumber}|${runCtx.phase}|` + computed.stages.map((s, i) => {
        const stepsSig = s.steps.map((st) => `${st.id}:${st.runState}:${st.isWorking}:${st.isError}:${st.isWarn}:${st.isTarget}:${st.meta}`).join(",");
        return `${s.id}:${s.pct}:${s.done}:${s.reused}:${s.working}:${s.error}:${s.warn}:${i === computed.activeIdx}:${stepsSig}`;
      }).join("|");
      renderIntoIfChanged(flowEl, sig, computed.stages.map((s, i) => {
        const isActive = !s.working && !s.done && !s.reused && i === computed.activeIdx;
        const cardCls = `tr-stage-card${s.error ? " is-error" : s.working ? " is-working" : isActive ? " is-active" : s.reused ? " is-reused" : s.done ? " is-done" : ""}`;
        const pctCls = `tr-sc-pct${s.error ? " is-error" : s.reused ? " is-reused" : s.done ? " is-pass" : s.working || s.warn || isActive ? " is-warn" : ""}`;
        const pctLabel = s.reused ? "Reused" : `${s.pct}%`;
        const fillCls = `tr-tick-fill${s.working || isActive || s.warn ? " is-warn" : s.reused ? " is-reused" : ""}`;
        const nodeContent = s.working
          ? `<span class="mini-spinner" aria-hidden="true"></span>`
          : s.error
            ? "!"
            : (s.done || s.reused)
              ? `<svg class="icon" style="width:12px;height:12px" viewBox="0 0 16 16" fill="none" aria-hidden="true"><path d="m3.5 8.2 3 3 6-6.5" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>`
              : s.num;
        const stepsHtml = s.steps.map((st) => {
          const stCls = st.isWorking
            ? " is-working"
            : st.isError
              ? " is-error"
              : st.runState === "done"
                ? " is-done"
                : st.runState === "reused"
                  ? " is-reused"
                  : st.isWarn
                    ? " is-warn"
                    : st.isTarget
                      ? " is-target"
                      : "";
          const btnCls = `tr-stage-step-btn${stCls}`;
          const stTitle = st.runState === "reused" && runCtx.latestRunNumber
            ? `Step ${st.num}: ${st.title} — Carried over from Run ${runCtx.latestRunNumber}`
            : `Open Step ${st.num}: ${st.title}`;
          return `<button type="button" class="${btnCls}" data-ws-action="goto-step" data-step="${st.id}" title="${escapeHtml(stTitle)}">
            <span class="tr-stage-step-num">${st.nodeContent}</span>
            <span class="tr-stage-step-name">${escapeHtml(st.title)}</span>
            <span class="tr-stage-step-meta mono">${escapeHtml(st.meta)}</span>
          </button>`;
        }).join("");
        const noteHtml = s.note ? `<p class="tr-stage-note">${escapeHtml(s.note)}</p>` : "";
        const cardHtml = `
          <div class="${cardCls}">
            <button type="button" class="tr-stage-head-btn" data-ws-action="goto-step" data-step="${s.targetStepId}" title="Open ${escapeHtml(s.label)} (${escapeHtml(s.range)})">
              <div class="tr-sc-top">
                <div class="tr-sc-title-group">
                  <span class="tr-sc-node">${nodeContent}</span>
                  <div class="tr-sc-title-stack">
                    <span class="tr-sc-name">${escapeHtml(s.label)}</span>
                    <span class="tr-sc-range mono">${escapeHtml(s.range)}</span>
                  </div>
                </div>
                <span class="${pctCls}">${escapeHtml(pctLabel)}</span>
              </div>
              <div class="tr-tick-meter" aria-hidden="true"><div class="${fillCls}" style="transform:scaleX(${(Math.max(0, Math.min(100, s.pct)) / 100).toFixed(3)})"></div></div>
            </button>
            <div class="tr-stage-steps">
              ${stepsHtml}
              ${noteHtml}
            </div>
          </div>`;
        if (i === computed.stages.length - 1) return cardHtml;
        const nextStage = computed.stages[i + 1];
        const nextIsActive = nextStage && (nextStage.working || (!nextStage.done && !nextStage.reused && i + 1 === computed.activeIdx));
        const arrowCls = (s.done || s.reused) && nextIsActive
          ? " is-active"
          : s.done
            ? " is-pass"
            : "";
        const dashAttr = (s.done || s.reused) ? "" : ` stroke-dasharray="3 3"`;
        return `${cardHtml}
          <div class="tr-flow-arrow${arrowCls}" aria-hidden="true">
            <svg width="26" height="16" viewBox="0 0 26 16" fill="none">
              <path d="M2 8h18" stroke="currentColor" stroke-width="1.8"${dashAttr} stroke-linecap="round"/>
              <path d="M16 3.5 21.5 8 16 12.5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
          </div>`;
      }).join(""));
    }

    // Agent Reports (2 calm status cards pointing straight to the exact numbered step)
    const reportsMount = $("trAgentReportsMount");
    if (reportsMount) {
      const sh = state.pipelineStatus?.split_health;
      const splitLeak = Boolean(computed.videos.length > 0 && sh && sh.ok === false);
      const lc = state.pipelineStatus?.label_counts || {};
      const canTrain = computed.withDots > 0 && Number(lc.accepted_train || 0) > 0 && Number(lc.accepted_test || 0) > 0;
      const models = state.index?.models || [];
      const labelsSt = computeStepStatus("labels");

      let card1;
      if (runCtx.phase === "training") {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Training now`, text: `Training and benchmarking ${runCtx.currentId} on locked person splits.${runCtx.activeRunNumber ? ` Live in Testing stays Run ${runCtx.activeRunNumber} until finished.` : ""}`, btn: `Step 7 · Watch Run ${runCtx.currentNumber} →`, action: "goto-step", step: "trained" };
      } else if (splitLeak) {
        card1 = { cls: "is-alert", kicker: "Split leakage detected", text: sh?.error || "A person appears in more than one split.", btn: "Step 4 · Fix Person Splits →", action: "goto-step", step: "splits" };
      } else if (computed.disputed > 0) {
        card1 = { cls: "is-warn", kicker: "Needs your decision", text: `${computed.disputed} disputed rep label${computed.disputed === 1 ? "" : "s"} need your call before training.`, btn: `Step 6 · Review ${computed.disputed} dispute${computed.disputed === 1 ? "" : "s"} →`, action: "review-disputed" };
      } else if (models.length === 0) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 1 of 8`, text: "Choose a commercially clean Apache-2.0 seeing model to begin.", btn: "Step 1 · Choose Seeing Model →", action: "goto-step", step: "seeing_model" };
      } else if (computed.videos.length === 0) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 2 of 8`, text: "No training clips imported yet. Upload videos or paste a local path.", btn: "Step 2 · Import Videos →", action: "goto-step", step: "videos" };
      } else if (computed.withDots < computed.videos.length) {
        const rem = computed.videos.length - computed.withDots;
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 3 of 8`, text: `${rem} clip${rem === 1 ? "" : "s"} still need body dots extracted before splitting and labeling.`, btn: "Step 3 · Extract Body Dots →", action: "goto-step", step: "dots" };
      } else if (!computed.splitHealthy) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 4 of 8`, text: "Assign person-level Train / Val / Test splits so people never leak across partitions.", btn: "Step 4 · Person Splits →", action: "goto-step", step: "splits" };
      } else if (computed.cards.length === 0 || !computeStepStatus("reps").satisfied) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 5 of 8`, text: "Generate rep evidence cards from your extracted body dots for review.", btn: "Step 5 · Generate Rep Cards →", action: "goto-step", step: "reps" };
      } else if (!canTrain || !labelsSt.satisfied) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 6 of 8`, text: labelsSt.stepObj?.blocked_reason || "Score reps so both Train and Test splits have accepted or gold labels.", btn: "Step 6 · Rep Labels →", action: "goto-step", step: "labels" };
      } else if (runCtx.isNextRun) {
        const why = runCtx.changeReasons.length ? runCtx.changeReasons.join(", ") : "updated inputs";
        const cmp = runCtx.activeRunNumber ? ` It will be compared against live Run ${runCtx.activeRunNumber}.` : "";
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 7 of 8`, text: `Ready to train Run ${runCtx.currentNumber} (${why}).${cmp}`, btn: `Step 7 · Train Run ${runCtx.currentNumber} →`, action: "goto-step", step: "trained" };
      } else if (computed.runs.length === 0) {
        card1 = { cls: "is-accent", kicker: "Run 1 · Step 7 of 8", text: "All data and label checks pass. Train and benchmark models on locked splits.", btn: "Step 7 · Train & Compare →", action: "goto-step", step: "trained" };
      } else if (!state.bundleLoaded) {
        card1 = { cls: "is-accent", kicker: `Run ${runCtx.currentNumber} · Step 8 of 8`, text: "Verify checksums and load your trained bundle into Testing.", btn: "Step 8 · Load Bundle →", action: "goto-step", step: "bundle" };
      } else {
        const liveTxt = runCtx.activeRunNumber ? `Live champion is Run ${runCtx.activeRunNumber}. ` : "";
        card1 = { cls: "is-ok", kicker: `Run ${runCtx.currentNumber} complete`, text: `${liveTxt}Add more clips, adjust labels, or open Step 7 to start Run ${runCtx.currentNumber + 1}.`, btn: "Open Testing →", action: "open-testing" };
      }

      const card2 = computed.videos.length > 0 && computed.splitHealthy && !splitLeak
        ? { cls: "is-ok", kicker: "Data & splits clean", text: `${computed.withDots}/${computed.videos.length} body dots extracted with zero person leakage across splits.`, btn: "Step 4 · View Person Splits →", action: "goto-step", step: "splits" }
        : models.length > 0
          ? { cls: "is-ok", kicker: "Seeing model ready", text: `${state.index?.active_pose_model_id || models[0].model_id} is installed and ready to extract body dots.`, btn: "Step 1 · Seeing Model →", action: "goto-step", step: "seeing_model" }
          : { cls: "is-neutral", kicker: "On-device only", text: "Videos, dot tables, and trained bundles stay strictly on this computer.", btn: "Connect AI agent →", action: "open-settings", pref: "pref-env" };

      const adrLine = adrSelectedLine();
      const adrBrief = String(adrLine?.working_brief?.summary || adrLine?.working_brief_summary || adrLine?.summary || "");
      const adrNext = String(adrLine?.working_brief?.next_action || adrLine?.next_action || "");
      const adrReportLine = `Session: ${adrConnectedSessionTitle()} (${adrConnectedSessionId()}) · Line: ${adrLineTitle(adrSelectedLineId())} (${adrSelectedLineId()})${adrBrief ? ` · ${adrBrief}` : ""}${adrNext ? ` · Next: ${adrNext}` : ""}`;
      const rSig = `${card1.kicker}|${card1.text}|${card2.kicker}|${card2.text}|${adrReportLine}`;
      renderIntoIfChanged(reportsMount, rSig, [card1, card2].map((c, ci) => `
        <div class="tr-report-card ${c.cls}">
          <span class="tr-rc-kicker">${escapeHtml(c.kicker)}</span>
          <p class="tr-rc-text">${escapeHtml(c.text)}</p>
          ${ci === 0 ? `<p class="adr-report-line">${escapeHtml(adrReportLine)}</p>` : ""}
          <button type="button" class="tr-rc-btn" data-ws-action="${c.action}"${c.step ? ` data-step="${c.step}"` : ""}${c.pref ? ` data-pref="${c.pref}"` : ""}>${escapeHtml(c.btn)}</button>
        </div>`).join(""));
    }

    // Recent Agent Activity ledger (latest 5 entries)
    const actMount = $("trRecentActivityMount");
    const recentEntries = state.agentLogEntries.slice().reverse().slice(0, 5);
    setText($("trRecentActivityMeta"), `${state.agentLogEntries.length} total event${state.agentLogEntries.length === 1 ? "" : "s"}`);
    if (actMount) {
      const aSig = recentEntries.map((e) => `${e.ts_ms || e.ts}:${e.summary}:${e.status}:${e.step_id}`).join("|");
      const aHtml = recentEntries.length === 0
        ? `<div class="tr-ledger-empty"><strong>No activity yet</strong><p>Connect an AI agent over MCP or open Step 2 (Videos) in the left sidebar — live actions will stream here.</p></div>`
        : `<table class="tr-ledger-table">
            <thead>
              <tr>
                <th>Action</th>
                <th>Stage / Step</th>
                <th>Result</th>
                <th style="text-align:right">When</th>
              </tr>
            </thead>
            <tbody>
              ${recentEntries.map((e) => {
                const status = Number(e.status || 200);
                const ok = status < 400;
                const ts = e.ts_ms ? formatClockTime(e.ts_ms) : (e.ts ? String(e.ts).slice(11, 16) : "—");
                const sid = e.step_id && STEP_ORDER.includes(e.step_id) ? e.step_id : "";
                const stageStep = sid ? `${trStageLabelForStep(sid)} · ${SPINE_SHORT_TITLES[sid]}` : "System";
                return `<tr class="is-clickable" data-ws-action="goto-step" data-step="${escapeHtml(sid || "videos")}">
                  <td>${escapeHtml(e.summary || e.path || "Pipeline action")}</td>
                  <td class="mono" style="font-size:12px;color:var(--color-ink-secondary)">${escapeHtml(stageStep)}</td>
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
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="videos">2. Videos</button>
        ${computed.disputed > 0
          ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="review-disputed">6. Disputes</button>`
          : computed.withDots < computed.videos.length
            ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="dots">3. Body Dots</button>`
            : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained">7. Train</button>`}`);
    }
  }

  function renderTrainingWorkspace() {
    if (!$("trViewOverview") || !$("trViewStep")) return;
    const computed = computePipelineStages();
    renderTrainingTabs(computed);
    renderSidebarTrainingSteps();
    renderStepFeedbackBanner();
    syncStepJobStrip();
    if ((state.trainingSubTab || "overview") === "overview") {
      renderTrainingOverview(computed);
    } else {
      renderStepWorkspace();
    }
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
    const runCtx = getCurrentRunContext();
    const stepObj = getStepsForRender().find((s) => s.id === stepId) || { id: stepId, done: false, run_state: "pending" };
    const serverDone = Boolean(stepObj.done);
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

    const srState = stepObj.run_state;
    let runState;
    if (isWorking) {
      runState = "working";
    } else if (runCtx.isNextRun && (stepId === "trained" || stepId === "bundle")) {
      runState = "pending";
    } else if (srState === "done" || srState === "reused" || srState === "pending") {
      if (srState === "done" && runCtx.isNextRun && runCtx.serverPhase === "complete") {
        runState = "reused";
      } else {
        runState = srState;
      }
    } else if (srState === "working") {
      runState = serverDone ? "done" : "pending";
    } else {
      runState = serverDone ? "done" : "pending";
    }

    const done = runState === "done";
    const satisfied = runState === "done" || runState === "reused";
    const isError = !isWorking && (splitLeak || (!satisfied && latestJob?.status === "failed"));

    const targetId = getPipelineTargetStepId();
    const isTarget = !satisfied && !isWorking && targetId === stepId;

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
          ? "Switching applies to future extractions — re-extract clips in Step 3 so all dot tables match."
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
        statusText = isWorking && stepId === "trained"
          ? `Training ${runCtx.currentId} in progress…${runCtx.activeRunNumber ? ` Live in Testing stays Run ${runCtx.activeRunNumber} until finished.` : ""}`
          : ready
            ? (runCtx.isNextRun
              ? `Ready to train Run ${runCtx.currentNumber}${runCtx.changeReasons.length ? ` (${runCtx.changeReasons.join(", ")})` : ""}. Test split is ${locked ? "locked" : "auto-locked on start"}.`
              : `Ready to train on ${acceptedTrain} train and ${acceptedTest} test accepted/gold labels. Test split locks automatically when training starts.`)
            : runs.length
              ? `${runs.length} saved run${runs.length === 1 ? "" : "s"} so far. New runs need accepted/gold labels in both train (${acceptedTrain}) and test (${acceptedTest}).`
              : `Training gate: at least 1 accepted/gold label in train (have ${acceptedTrain}) and 1 in test (have ${acceptedTest}).`;
        break;
      }
      case "bundle": {
        prereqStepId = null;
        ready = Boolean(state.bundleLoaded || runs.length > 0);
        const info = state.bundleInfo;
        statusText = runCtx.isNextRun
          ? `Pending Run ${runCtx.currentNumber}.${runCtx.activeRunNumber ? ` Currently live in Testing: Run ${runCtx.activeRunNumber}.` : ""}`
          : state.bundleLoaded
            ? `Trained ONNX bundle ${info?.bundle_version ? `v${info.bundle_version}` : ""} is loaded and active for Testing${runCtx.activeRunNumber ? ` (Run ${runCtx.activeRunNumber})` : ""}.`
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
      badgeText = runningJob?.status === "queued"
        ? "Queued"
        : (stepId === "trained" && runCtx.currentNumber)
          ? `Training Run ${runCtx.currentNumber}`
          : (leaseWorking && !runningJob ? "Reviewing" : "Working");
      badgeCls = "badge working";
    } else if (splitLeak) {
      badgeText = "Leakage";
      badgeCls = "badge error";
    } else if (isError) {
      badgeText = "Run failed";
      badgeCls = "badge error";
    } else if (runState === "done") {
      badgeText = stepId === "bundle" ? "Loaded" : "Done";
      badgeCls = "badge ok";
    } else if (runState === "reused") {
      badgeText = runCtx.latestRunNumber ? `Reused (Run ${runCtx.latestRunNumber})` : "Reused";
      badgeCls = "badge neutral";
    } else if (stepId === "labels" && disputedCount > 0) {
      badgeText = "Needs review";
      badgeCls = "badge warn";
    } else if (stepId === "reps" && cards.length === 0 && withDots > 0 && videos.some((v) => v.reps_proposed)) {
      badgeText = "No reps found";
      badgeCls = "badge warn";
    } else if (isTarget) {
      badgeText = "Up next";
      badgeCls = "badge accent";
    } else if (runState === "pending" && runCtx.isNextRun && (stepId === "trained" || stepId === "bundle")) {
      badgeText = stepId === "trained" && ready
        ? `Ready · Run ${runCtx.currentNumber}`
        : `Pending Run ${runCtx.currentNumber}`;
      badgeCls = "badge neutral";
    } else if (ready) {
      badgeText = "Ready";
      badgeCls = "badge neutral";
    }

    return {
      stepObj,
      done,
      satisfied,
      runState,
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
    renderSidebarTrainingSteps();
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
        const blockedCls = !info.satisfied && !info.isWorking && !info.isError && !info.ready;
        const cls = [
          "spine-item",
          info.isError ? "is-error" : info.isWorking ? "is-working" : info.runState === "done" ? "is-done" : info.runState === "reused" ? "is-reused" : blockedCls ? "is-blocked" : "",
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
        const nodeKey = info.isWorking ? "spin" : info.isError ? "err" : info.satisfied ? "check" : String(STEP_ORDER.indexOf(step.id) + 1);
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
    const entries = sortedExerciseEntries().map((e) => [e.exercise_id, shortExerciseName(e.exercise_id)]);
    if (selected && !entries.some(([v]) => v === selected)) {
      entries.push([selected, formatExercise(selected)]);
    }
    return entries.map(([v, label]) => `<option value="${escapeHtml(v)}"${selected === v ? " selected" : ""}>${escapeHtml(label)}</option>`).join("");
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
      const nextDoneHighlight = info.satisfied ? "btn-primary" : "btn-secondary";
      right = `<button type="button" class="btn ${nextDoneHighlight} btn-sm" data-ws-action="goto-step" data-step="${nextId}">Next: ${escapeHtml(SPINE_SHORT_TITLES[nextId])} →</button>`;
    } else {
      right = `<button type="button" class="btn ${state.bundleLoaded ? "btn-primary" : "btn-secondary"} btn-sm" data-ws-action="open-testing" ${state.bundleLoaded ? "" : "disabled title=\"Load or train a bundle before evaluating in Testing\""}>Open Testing</button>`;
    }
    return `<div class="ws-footer-nav"><div>${left}</div><div>${right}</div></div>`;
  }

  // ---------- Agent handoff & feedback & job strip ----------
  function renderHandoffPanel(stationId) {
    const panel = $("agentHandoffDrawerBody");
    if (!panel) return;
    const drawer = $("agentHandoffDrawer");
    if (drawer) {
      drawer.classList.toggle("is-open", Boolean(state.agentHandoffOpen));
      drawer.setAttribute("aria-hidden", String(!state.agentHandoffOpen));
    }
    if (!state.agentHandoffOpen) {
      panel.innerHTML = "";
      panel.dataset.sig = "";
      return;
    }
    const meta = getStepMeta(stationId);
    const idx = STEP_ORDER.indexOf(stationId);
    const cliCmd = state.pipelineStatus?.next_action?.step_id === stationId && state.pipelineStatus?.next_action?.command
      ? state.pipelineStatus.next_action.command
      : meta.cli;
    const handoffPrompt = adrWithHandoffContext(meta.prompt, stationId);
    const sig = `${stationId}|${cliCmd}|${handoffPrompt}`;
    const titleEl = $("agentHandoffDrawerTitle");
    if (titleEl) titleEl.textContent = `Hand Step ${idx + 1} (${SPINE_SHORT_TITLES[stationId]}) to your AI agent`;
    if (panel.dataset.sig !== sig) {
      panel.dataset.sig = sig;
      panel.innerHTML = `
        <div class="agent-handoff-panel agent-handoff-drawer-body">
          <p class="agent-handoff-copy">Paste this into any AI chat connected to the <strong>motions</strong> MCP server (Antigravity, Claude, Cursor, OpenCode, etc.). It uses the exact MCP tools for this step and asks before irreversible actions.</p>
          <pre class="agent-handoff-prompt" id="wsHandoffPromptText">${escapeHtml(handoffPrompt)}</pre>
          <div class="agent-handoff-actions">
            <button type="button" class="btn btn-primary btn-sm" data-ws-action="copy-handoff-prompt">Copy prompt</button>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="copy-handoff-cli">Copy CLI command</button>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-agent-tools">Open Agent Tools</button>
          </div>
          <span class="agent-handoff-meta">MCP prompt name: ${stationId === "labels" ? "motions_label_reps" : "motions_run_training_pipeline"}</span>
          <span class="agent-handoff-meta">CLI preview: ${escapeHtml(cliCmd)}</span>
        </div>
      `;
    }
  }

  function renderStepFeedbackBanner() {
    const row = $("wsFeedbackRow");
    if (!row) return;
    if ((state.trainingSubTab || "overview") === "overview") {
      row.classList.add("hidden");
      row.innerHTML = "";
      row.dataset.sig = "";
      return;
    }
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
    const isOverview = (state.trainingSubTab || "overview") === "overview";
    const stationId = getTheaterStationId();
    const runningJob = isOverview
      ? (getRunningJobs().sort((a, b) => (b.created_at_ms || 0) - (a.created_at_ms || 0))[0] || null)
      : getRunningJobForStep(stationId);
    const latestJob = runningJob || (isOverview ? null : getLatestJobForStep(stationId));
    const showFailed = !runningJob && latestJob && latestJob.status === "failed";

    if (!runningJob && !showFailed) {
      strip.classList.add("hidden");
      strip.innerHTML = "";
      strip.dataset.jobId = "";
      return;
    }

    // Step 7's Instrument Split left dock renders live stage progress, log console and Cancel in place.
    if (runningJob && !isOverview && stationId === "trained") {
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
    const runNum = job.kind === "train_benchmark" ? parseRunNumber(job.run_id) : null;
    const runTag = runNum ? ` (Run ${runNum})` : "";
    setText($("wsJobStripTitleText"), runningJob ? `Running: ${label}${runTag}${job.startedByUi ? " (started here)" : " (started via agent/API)"}` : `Last job failed: ${label}${runTag}`);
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

    switch (stationId) {
      case "seeing_model":
        if (models.length === 0) {
          const dl = state.downloadingModelId;
          return [
            { action: "download-model", modelId: "movenet_thunder", label: dl ? "Downloading model…" : "Download MoveNet Thunder", primary: true, noJob: true, extraDisabled: Boolean(dl) },
          ];
        }
        return info.satisfied
          ? [{ action: "goto-step", step: "videos", label: "Next: Import Videos", primary: true }]
          : [{ action: "download-model", modelId: "movenet_lightning", label: state.downloadingModelId ? "Downloading…" : "Get Faster Model (Lightning)", primary: true, noJob: true, extraDisabled: Boolean(state.downloadingModelId) }];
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
          { action: "import-gold-json", label: "Import Gold JSON…", noJob: true, tip: "Import expert gold labels from a JSON file (same as MCP label_import_gold / CLI labels import-gold; requires Manual controls takeover)." },
          {
            action: "toggle-manual-labeler",
            label: state.step6ManualClipOpen ? "Back to Rep Cards" : "Mark Rep on Raw Clip",
            tip: state.step6ManualClipOpen
              ? "Return to the rep card review queue"
              : "Open the raw clip player and draw rep start/end boundaries yourself",
          },
        ];
      case "trained":
        // Primary Train button lives inside the left control dock next to its settings.
        return [];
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
    const runCtx = getCurrentRunContext();
    const sig = [
      stationId, info.runState, info.badgeText, runCtx.currentNumber, runCtx.isNextRun, takeover, state.agentHandoffOpen,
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
        if (b.tip) btn.title = b.tip;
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
      handoffBtn.title = "Open a ready-made prompt to run this step with your MCP-connected AI agent";
      handoffBtn.textContent = "Ask AI agent";
      actionsEl.appendChild(handoffBtn);

      const takeoverBtn = document.createElement("button");
      takeoverBtn.type = "button";
      takeoverBtn.className = "btn btn-secondary takeover-btn";
      takeoverBtn.dataset.wsAction = "toggle-takeover";
      takeoverBtn.setAttribute("aria-pressed", String(takeover));
      takeoverBtn.title = takeover
        ? "Open manual controls for this step (finish editing inside the drawer)"
        : `Unlock direct record editing on Step ${STEP_ORDER.indexOf(stationId) + 1} only (other steps stay agent-led)`;
      takeoverBtn.textContent = takeover ? "Manual controls" : "Do this step myself";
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

  // ---------- Per-step takeover controls (slide-over drawer) ----------
  function renderTakeoverPanel(stationId) {
    const box = $("stepTakeoverDrawerBody");
    if (!box) return;
    const on = isStepTakenOver(stationId);
    if (!on) {
      box.innerHTML = "";
      box.dataset.sig = "";
      if (state.stepTakeoverDrawerOpen) {
        state.stepTakeoverDrawerOpen = false;
        const d = $("stepTakeoverDrawer");
        if (d) {
          d.classList.remove("is-open");
          d.setAttribute("aria-hidden", "true");
        }
        syncStudioBackdrop();
      }
      return;
    }
    const videos = state.index?.videos || [];
    const idx = STEP_ORDER.indexOf(stationId) + 1;
    const titleEl = $("stepTakeoverDrawerTitle");
    if (titleEl) titleEl.textContent = `Manual controls — Step ${idx}: ${SPINE_SHORT_TITLES[stationId]}`;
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
            <details class="pref-advanced ws-col-12">
              <summary class="pref-advanced-summary">
                <span>Advanced keypoint remapping</span>
                <svg class="icon details-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true">
                  <path d="m4.5 6.25 3.5 3.5 3.5-3.5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" />
                </svg>
              </summary>
              <div class="pref-advanced-body">
                <div class="field">
                  <label for="reg_ws_joint_map">joint_map JSON (optional)</label>
                  <textarea id="reg_ws_joint_map" class="input-mono reg-json-input" rows="4" spellcheck="false" placeholder='{"left_hip": 11, "right_hip": 12}'></textarea>
                  <p class="field-help">Maps canonical joint names to keypoint indexes in the source ONNX output.</p>
                </div>
                <div class="field">
                  <label for="reg_ws_kp_count">source_keypoint_count (optional)</label>
                  <input type="number" id="reg_ws_kp_count" min="1" step="1" placeholder="33" />
                  <p class="field-help">Number of keypoints the source model outputs.</p>
                </div>
              </div>
            </details>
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
          <p class="ws-inline-note"><strong>Takeover is on.</strong> In the rep detail panel you can now save a <strong>Human Override</strong> verdict on non-disputed labels and delete labels; exercise profile JSON becomes editable too.</p>
          <p class="ws-inline-note" style="margin-top:6px">Disputed labels can always be settled without takeover. To mark rep start/end boundaries yourself on a raw clip, use <strong>Mark Rep on Raw Clip</strong> in the step header.</p>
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
          <span class="ws-takeover-note">Unlocked for this step only. Every change is recorded in Activity.</span>
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="toggle-takeover">Done editing</button>
        </div>
        ${inner}
      `;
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
    const installedById = new Map(models.map((m) => [m.model_id, m]));
    const skelDots = active?.skeleton_id === "halpe26" ? "26" : "17";

    // Unified list: each catalog or installed custom model appears exactly once.
    const unified = [];
    const seen = new Set();
    for (const c of catalog) {
      const inst = installedById.get(c.model_id) || null;
      seen.add(c.model_id);
      unified.push({
        model_id: c.model_id,
        name: inst?.name || c.name || c.model_id,
        description: c.description || inst?.notes || "",
        licence: inst?.licence || c.licence || "Apache-2.0",
        commercial_ok: inst ? Boolean(inst.commercial_ok) : true,
        skeleton_id: inst?.skeleton_id || c.skeleton_id || "coco17",
        input_size: inst?.input_size || c.input_size,
        size_bytes: c.size_bytes || null,
        sha256: inst?.sha256 || "",
        installed: Boolean(inst),
        custom: false,
      });
    }
    for (const m of models) {
      if (seen.has(m.model_id)) continue;
      unified.push({
        model_id: m.model_id,
        name: m.name || m.model_id,
        description: m.notes || "Registered local ONNX pose model.",
        licence: m.licence || "licence?",
        commercial_ok: Boolean(m.commercial_ok),
        skeleton_id: m.skeleton_id || "coco17",
        input_size: m.input_size,
        size_bytes: null,
        sha256: m.sha256 || "",
        installed: true,
        custom: true,
      });
    }
    unified.sort((a, b) => {
      if (a.model_id === activeId) return -1;
      if (b.model_id === activeId) return 1;
      if (a.installed !== b.installed) return a.installed ? -1 : 1;
      return 0;
    });

    const sig = [
      stationId, activeId,
      unified.map((u) => `${u.model_id}:${u.installed}:${u.licence}:${u.commercial_ok}:${u.sha256}`).join(","),
      state.downloadingModelId || "",
    ].join("|");

    const cardsHtml = unified.length
      ? `<div class="ws-model-grid">${unified.map((m) => {
          const isActive = m.installed && m.model_id === activeId;
          const thisDl = state.downloadingModelId === m.model_id;
          const anyDl = Boolean(state.downloadingModelId);
          const sizeMb = m.size_bytes ? `${(Number(m.size_bytes) / 1_000_000).toFixed(1)} MB` : "";
          const action = isActive
            ? `<span class="badge accent">Active</span>`
            : m.installed
              ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="use-model" data-model-id="${escapeHtml(m.model_id)}">Use</button>`
              : `<button type="button" class="btn btn-primary btn-sm" data-ws-action="download-model" data-model-id="${escapeHtml(m.model_id)}" ${anyDl ? "disabled" : ""}>${thisDl ? "Downloading…" : "Download"}</button>`;
          return `
            <div class="ws-model-option${isActive ? " is-active" : ""}">
              <div class="ws-model-top">
                <span class="ws-model-name">${escapeHtml(m.name)}</span>
                <div class="ws-badge-row">${action}</div>
              </div>
              ${m.description ? `<p class="ws-model-desc">${escapeHtml(m.description)}</p>` : ""}
              <div class="ws-badge-row">
                <span class="badge neutral">${escapeHtml(m.skeleton_id)}</span>
                <span class="badge ${m.commercial_ok ? "ok" : "warn"}">${escapeHtml(m.licence)}</span>
                <span class="badge neutral mono">${escapeHtml(modelInputLabel(m.input_size))}</span>
                ${sizeMb ? `<span class="badge neutral mono">${sizeMb}</span>` : ""}
                ${m.custom ? `<span class="badge neutral">Custom</span>` : ""}
              </div>
              ${m.installed ? `<div class="ws-model-foot"><span class="ws-sha" title="SHA-256 ${escapeHtml(m.sha256)}">sha256: ${escapeHtml(String(m.sha256 || "").slice(0, 12) || "--")}…</span></div>` : ""}
            </div>
          `;
        }).join("")}</div>`
      : `<p class="ws-inline-note">No seeing models available yet — check server connection or register a local ONNX file.</p>`;

    return {
      sig,
      html: `
        <div class="ws-kpi-band">
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Active seeing model</span>
            <span class="ws-kpi-value text-val wrap">${escapeHtml(active ? (active.name || active.model_id) : "None")}</span>
            <span class="ws-kpi-sub">${escapeHtml(activeId || "Download or register one below")}</span>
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
              <h3>Seeing models</h3>
              <p class="ws-section-sub">Recommended Apache-2.0 MoveNet models download directly with SHA-256 verification. <strong>Thunder</strong> is best for slow stretches and lying-down poses; <strong>Lightning</strong> is fastest.</p>
            </div>
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="enable-takeover-focus" data-focus="reg_ws_model_id">Register Custom ONNX</button>
          </div>
          ${cardsHtml}
        </div>
      `,
    };
  }

  function buildImportFormHtml() {
    const mode = ["upload", "path", "manifest"].includes(state.step2ImportMode) ? state.step2ImportMode : "upload";
    const tabs = `
      <div class="step-manual-tabs" role="group" aria-label="Import method">
        <button type="button" class="step-manual-tab${mode === "upload" ? " active" : ""}" data-ws-action="step2-import-mode" data-mode="upload" aria-pressed="${mode === "upload"}">Upload File</button>
        <button type="button" class="step-manual-tab${mode === "path" ? " active" : ""}" data-ws-action="step2-import-mode" data-mode="path" aria-pressed="${mode === "path"}">Local Path</button>
        <button type="button" class="step-manual-tab${mode === "manifest" ? " active" : ""}" data-ws-action="step2-import-mode" data-mode="manifest" aria-pressed="${mode === "manifest"}">Dataset Manifest</button>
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
        ` : mode === "path" ? `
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
        ` : `
          <form id="wsDatasetManifestForm" class="ws-form-grid">
            <div class="field ws-col-9">
              <label for="wsImpManifestPath">Dataset manifest path on this machine</label>
              <input type="text" id="wsImpManifestPath" class="input-mono" placeholder="/home/you/datasets/manifest.json" required />
              <p class="field-help">Same format as <code>motions dataset import --manifest</code> and MCP <code>dataset_import</code> (dataset, licence, commercial_ok, root_dir, videos).</p>
            </div>
            <div class="field ws-col-3">
              <label style="margin-bottom:2px">&nbsp;</label>
              <label class="ws-check-label" for="wsImpSkipMissing"><input type="checkbox" id="wsImpSkipMissing" /> Skip missing files</label>
            </div>
            <div class="ws-col-12 ws-form-actions">
              <button type="submit" id="wsImportSubmitBtn" class="btn btn-primary" ${state.importSubmitting ? "disabled" : ""}>${state.importSubmitting ? "Importing…" : "Import Dataset Manifest"}</button>
              <span class="ws-inline-note">Batch-imports every clip in the manifest with strict person-level IDs and licence checks.</span>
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
    const exFilter = state.step2ExerciseFilter || "all";
    const spFilter = state.step2SplitFilter || "all";
    const tagFilter = state.step2TagFilter || "";
    const tagTerms = parseTagList(tagFilter);
    const filtered = videos.filter((v) => {
      if (exFilter !== "all" && v.exercise_id !== exFilter) return false;
      if (spFilter !== "all" && (v.split || "unassigned") !== spFilter) return false;
      if (tagTerms.length) {
        const vTags = new Set(parseTagList(v.tags || []));
        if (!tagTerms.every((t) => vTags.has(t))) return false;
      }
      return true;
    });
    const inspectedId = state.clipInspector?.open && state.clipInspector.mode === "video" ? state.clipInspector.videoId : null;

    const exCounts = {};
    videos.forEach((v) => { exCounts[v.exercise_id] = (exCounts[v.exercise_id] || 0) + 1; });
    const exSummary = Object.entries(exCounts).map(([k, n]) => `${formatExercise(k)} ${n}`).join(" · ");

    const sig = [
      stationId, importOpen, state.step2ImportMode, takeover, exFilter, spFilter, tagFilter, tagTerms.join(","), inspectedId || "",
      videos.map((v) => [v.video_id, v.person_id, v.exercise_id, v.split, v.dot_table_path ? "1" : "0", v.licence || "", v.commercial_ok, v.camera_view || "", parseTagList(v.tags || []).join(",")].join(":")).join("|"),
    ].join("|");

    let libraryHtml = "";
    if (videos.length > 0) {
      const rows = filtered.length
        ? filtered.map((v) => {
            const dur = formatDurationSec(v.duration_ms);
            const camLabel = { side: "Side view", front: "Front view", other: "Other angle" }[v.camera_view] || "Unspecified view";
            return `
              <tr class="${v.video_id === inspectedId ? "ws-row-selected" : ""}${takeover ? "" : " ws-clickable-row"}" data-ws-select-kind="stage" data-ws-select-video="${escapeHtml(v.video_id)}">
                <td>
                  <span class="ws-table-name">${escapeHtml(v.filename || v.video_id)}</span>
                  <span class="ws-table-sub">${escapeHtml(camLabel)}${v.dataset ? ` · ${escapeHtml(v.dataset)}` : ""}</span>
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
                <td>${tagPillsHtml(v.tags || [])}</td>
                <td><span class="badge ${v.licence ? "neutral" : "warn"}" title="${escapeHtml(v.licence || "No licence recorded")}">${v.licence ? escapeHtml(v.licence) : "Missing"}</span></td>
                <td>${v.dot_table_path ? `<span class="badge ok">Dots</span>` : `<span class="badge neutral">Raw</span>`}</td>
                <td class="num mono">${dur}</td>
                <td class="num">
                  <div class="ws-row-actions">
                    <button type="button" class="btn btn-secondary btn-sm" data-ws-action="inspect-video" data-video-id="${escapeHtml(v.video_id)}">Preview</button>
                    ${takeover ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-video" data-video-id="${escapeHtml(v.video_id)}">Delete</button>` : ""}
                  </div>
                </td>
              </tr>
            `;
          }).join("")
        : `<tr><td colspan="9" class="empty-cell">No clips match these filters — clear the exercise, split, or tag filter to show all ${videos.length} clips.</td></tr>`;

      libraryHtml = `
        <div class="ws-section flush ws-table-sticky-section">
          <div class="ws-section-head ws-table-sticky-head">
            <div>
              <h3>Imported clips <span class="count-tag">${filtered.length}${filtered.length !== videos.length ? ` / ${videos.length}` : ""}</span></h3>
              <p class="ws-section-sub">${takeover ? "Takeover is on — edit Person, Exercise, or Split inline. Click Preview to watch any clip in the side inspector." : "Click any row or Preview to open the video player and metadata drawer without crowding the table."}</p>
            </div>
            <div class="ws-table-filters">
              <select class="tr-ledger-select" id="wsStep2ExFilter" aria-label="Filter clips by exercise">
                <option value="all"${exFilter === "all" ? " selected" : ""}>All exercises</option>
                ${exerciseOptionsHtml(exFilter === "all" ? "" : exFilter)}
              </select>
              <select class="tr-ledger-select" id="wsStep2SpFilter" aria-label="Filter clips by split">
                <option value="all"${spFilter === "all" ? " selected" : ""}>All splits</option>
                <option value="train"${spFilter === "train" ? " selected" : ""}>Train</option>
                <option value="val"${spFilter === "val" ? " selected" : ""}>Val</option>
                <option value="test"${spFilter === "test" ? " selected" : ""}>Test</option>
                <option value="unassigned"${spFilter === "unassigned" ? " selected" : ""}>Unassigned</option>
              </select>
              <input type="text" id="wsStep2TagFilter" class="ws-tag-filter" placeholder="Tags (CSV, AND)" aria-label="Filter clips by tags" value="${escapeHtml(tagFilter)}" />
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Clip</th><th>Person</th><th>Exercise</th><th>Split</th><th>Tags</th><th>Licence</th><th>Body dots</th><th class="num">Length</th><th class="num">Action</th>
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

  function ensureDotsSummariesForVideos() {
    const videos = state.index?.videos || [];
    videos.forEach((v) => {
      if (!v.dot_table_path) {
        if (state.dotsSummariesByVideo[v.video_id]) delete state.dotsSummariesByVideo[v.video_id];
        return;
      }
      const cur = state.dotsSummariesByVideo[v.video_id];
      if (cur && cur.path === v.dot_table_path && !cur.stale) return;
      if (cur && cur.loading && cur.path === v.dot_table_path) return;
      state.dotsSummariesByVideo[v.video_id] = { path: v.dot_table_path, loading: true, data: null, error: null };
      api(`/api/videos/${encodeURIComponent(v.video_id)}/dots/summary`)
        .then((data) => {
          const entry = state.dotsSummariesByVideo[v.video_id];
          if (!entry || entry.path !== v.dot_table_path) return;
          state.dotsSummariesByVideo[v.video_id] = { path: v.dot_table_path, loading: false, data, error: null };
          if (state.activeTab === "training" && state.trainingSubTab === "step" && getTheaterStationId() === "dots") {
            renderStepWorkspace();
          }
          if (state.clipInspector?.open && state.clipInspector.videoId === v.video_id && state.clipInspector.mode === "dots") {
            renderDotsSummaryMount();
          }
        })
        .catch((err) => {
          const entry = state.dotsSummariesByVideo[v.video_id];
          if (!entry || entry.path !== v.dot_table_path) return;
          state.dotsSummariesByVideo[v.video_id] = { path: v.dot_table_path, loading: false, data: null, error: err.message };
          if (state.activeTab === "training" && state.trainingSubTab === "step" && getTheaterStationId() === "dots") {
            renderStepWorkspace();
          }
        });
    });
  }

  function buildStep3Body(stationId) {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const activeModelId = state.index?.active_pose_model_id || "None";
    const activeModel = (state.index?.models || []).find((m) => m.model_id === activeModelId) || null;
    const activeSha = activeModel?.sha256 || "";
    const takeover = isStepTakenOver("dots");
    const inspectedId = state.clipInspector?.open && state.clipInspector.mode === "dots" ? state.clipInspector.videoId : null;

    const sumSig = videos.map((v) => {
      const e = state.dotsSummariesByVideo[v.video_id];
      return `${v.video_id}:${v.dot_table_path || ""}:${e ? (e.loading ? "L" : e.data ? `${e.data.frame_count}:${e.data.mean_keypoint_score}:${e.data.low_confidence_frame_fraction}:${e.data.pose_model_sha256 || ""}:${e.data.pose_model_id || ""}` : "E") : "N"}`;
    }).join(",");

    const sig = [
      stationId, videos.length === 0, activeModelId, activeSha, takeover, inspectedId || "", sumSig,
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
                <p>Body-dot tables are extracted from real imported videos. Once you add clips, this table tracks extraction health and lets you inspect any clip's skeleton and confidence timeline.</p>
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

    let loadedMeanSum = 0;
    let loadedMeanCount = 0;
    let mismatchCount = 0;
    videos.forEach((v) => {
      const s = state.dotsSummariesByVideo[v.video_id]?.data;
      if (s && s.mean_keypoint_score != null) {
        loadedMeanSum += Number(s.mean_keypoint_score);
        loadedMeanCount += 1;
      }
      if (s && activeSha && s.pose_model_sha256 && s.pose_model_sha256 !== activeSha) {
        mismatchCount += 1;
      }
    });
    const avgMean = loadedMeanCount > 0 ? loadedMeanSum / loadedMeanCount : null;
    const avgMeanPct = avgMean != null ? Math.round(avgMean * 100) : null;
    const covPct = videos.length ? withDots / videos.length : 0;

    const rowsHtml = videos.map((v) => {
      const entry = state.dotsSummariesByVideo[v.video_id];
      const s = entry?.data || null;
      const hasDots = Boolean(v.dot_table_path);
      const mismatch = Boolean(s && activeSha && s.pose_model_sha256 && s.pose_model_sha256 !== activeSha);
      const isExternal = String(s?.pose_model_id || "").startsWith("external:");
      const badgeCls = !hasDots ? "neutral" : mismatch ? "warn" : "ok";
      const badgeText = !hasDots ? "Pending" : mismatch ? "Model mismatch" : "Ready";
      const framesText = s ? String(s.frame_count ?? "—") : (hasDots && entry?.loading ? "…" : "—");
      let meanHtml = `<span class="ws-inline-note">${hasDots ? (entry?.loading ? "Loading…" : "—") : "—"}</span>`;
      if (s && s.mean_keypoint_score != null) {
        const score = Math.max(0, Math.min(1, Number(s.mean_keypoint_score)));
        const pct = Math.round(score * 100);
        const tone = score >= 0.6 ? "" : score >= 0.35 ? " is-warn" : " is-alert";
        meanHtml = `<div class="ws-conf-meter"><span class="mono ws-conf-pct${tone}">${pct}%</span><div class="tr-conf-track" aria-hidden="true"><div class="tr-conf-fill${tone}" style="transform:scaleX(${score.toFixed(3)})"></div></div></div>`;
      }
      let lowHtml = `<span class="ws-inline-note">—</span>`;
      if (s && s.low_confidence_frame_fraction != null) {
        const frac = Number(s.low_confidence_frame_fraction);
        const pctText = `${(frac * 100).toFixed(1)}%`;
        const cls = frac >= 0.2 ? "ws-low-warn" : frac < 0.1 ? "ws-low-ok" : "";
        lowHtml = `<span class="mono ${cls}">${pctText}</span>`;
      }
      const camLabel = { side: "Side", front: "Front", other: "Other" }[v.camera_view] || "Unspecified";
      return `
        <tr class="${v.video_id === inspectedId ? "ws-row-selected" : ""}${hasDots ? " ws-clickable-row" : ""}"${hasDots ? ` data-ws-select-kind="dots" data-ws-select-video="${escapeHtml(v.video_id)}"` : ""}>
          <td>
            <span class="ws-table-name">${escapeHtml(v.filename || v.video_id)}</span>
            <span class="ws-table-sub">${escapeHtml(formatExercise(v.exercise_id))} · ${escapeHtml(camLabel)} view</span>
          </td>
          <td class="mono">${escapeHtml(v.person_id)}</td>
          <td>
            <div class="ws-badge-row">
              <span class="badge ${badgeCls}" data-dot-badge="${escapeHtml(v.video_id)}">${badgeText}</span>
              ${isExternal ? `<span class="ws-research-badge" title="Imported from external landmarks — research only unless a matching ONNX seeing model is registered">Research only</span>` : ""}
            </div>
          </td>
          <td class="num mono">${escapeHtml(framesText)}</td>
          <td>${meanHtml}</td>
          <td class="num">${lowHtml}</td>
          <td class="num">
            <div class="ws-row-actions">
              ${hasDots ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="inspect-dots" data-video-id="${escapeHtml(v.video_id)}">Inspect</button>` : ""}
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-one" data-video-id="${escapeHtml(v.video_id)}" data-dot-extract-btn="${escapeHtml(v.video_id)}">${hasDots ? "Redo" : "Extract"}</button>
            </div>
          </td>
        </tr>
      `;
    }).join("");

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
            <span class="ws-kpi-label">${avgMeanPct != null ? "Avg joint confidence" : "Batch coverage"}</span>
            <span class="ws-kpi-value" id="wsDotsPctKpi">${avgMeanPct != null ? `${avgMeanPct}%` : `${Math.round(covPct * 100)}%`}</span>
            <div class="progress-track" aria-hidden="true"><div class="progress-fill" id="wsDotsPctBar" style="transform:scaleX(${(avgMean != null ? avgMean : covPct).toFixed(3)})"></div></div>
          </div>
          <div class="ws-kpi-cell">
            <span class="ws-kpi-label">Active pose model</span>
            <span class="ws-kpi-value text-val">${escapeHtml(activeModelId)}</span>
            <span class="ws-kpi-sub">${mismatchCount > 0 ? `${mismatchCount} clip${mismatchCount === 1 ? "" : "s"} extracted with another model` : "All dot tables checked against active SHA-256"}</span>
          </div>
        </div>

        <div class="ws-section flush ws-table-sticky-section">
          <div class="ws-section-head ws-table-sticky-head">
            <div>
              <h3>Body dots quality <span class="count-tag">${videos.length}</span></h3>
              <p class="ws-section-sub">Click any extracted row or <strong>Inspect</strong> to open the skeleton overlay, frame-confidence timeline, and jump straight to the best or worst frame.</p>
            </div>
            <div class="ws-table-filters">
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="import-dots-json" title="Import external landmarks JSON for a clip (research only unless backed by a registered ONNX model)">Import landmarks JSON…</button>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-mismatches" title="Re-extract dot tables whose seeing-model SHA-256 differs from the active model">Re-extract SHA mismatches${mismatchCount > 0 ? ` (${mismatchCount})` : ""}</button>
            </div>
          </div>
          <div class="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Clip</th><th>Person</th><th>Status</th><th class="num">Frames</th><th>Mean conf.</th><th class="num">Low-conf frames</th><th class="num">Actions</th>
                </tr>
              </thead>
              <tbody>${rowsHtml}</tbody>
            </table>
          </div>
        </div>
      `,
      afterRender: ensureDotsSummariesForVideos,
    };
  }

  function renderClipInspector() {
    const drawer = $("clipInspectorDrawer");
    const titleEl = $("clipInspectorTitle");
    const badgeEl = $("clipInspectorBadge");
    const bodyEl = $("clipInspectorBody");
    const footerEl = $("clipInspectorFooter");
    if (!drawer || !bodyEl || !state.clipInspector?.open) return;

    const { videoId, mode } = state.clipInspector;
    const v = (state.index?.videos || []).find((x) => x.video_id === videoId);
    if (!v) {
      setClipInspectorOpen(false);
      return;
    }

    setText(titleEl, v.filename || v.video_id);
    if (mode === "dots") {
      const activeModel = (state.index?.models || []).find((m) => m.model_id === state.index?.active_pose_model_id) || null;
      const summary = state.dotsSummariesByVideo[v.video_id]?.data || (state.dotsPreview.videoId === v.video_id ? state.dotsPreview.summary : null);
      const mismatch = Boolean(summary && activeModel?.sha256 && summary.pose_model_sha256 && summary.pose_model_sha256 !== activeModel.sha256);
      if (badgeEl) {
        badgeEl.className = `badge ${!v.dot_table_path ? "neutral" : mismatch ? "warn" : "ok"}`;
        badgeEl.id = "wsDotsPreviewBadge";
        setText(badgeEl, !v.dot_table_path ? "Not extracted" : mismatch ? "Model mismatch" : "Dots on disk");
      }
      const sig = `dots|${v.video_id}|${v.dot_table_path || ""}`;
      renderIntoIfChanged(bodyEl, sig, `
        <div class="ws-video-bar-pair" id="wsDotsVideoWrap" data-video="${escapeHtml(v.video_id)}">
          <div class="ws-video-frame">
            <video id="wsDotsVideo" src="/api/videos/${encodeURIComponent(v.video_id)}/stream" muted playsinline controls preload="metadata"></video>
            <canvas id="wsDotsCanvas"></canvas>
          </div>
          <div class="ws-video-meta-bar">
            <label class="ws-check-label" for="wsDotsOverlayChk">
              <input type="checkbox" id="wsDotsOverlayChk" checked /> Draw skeleton
            </label>
            <span class="mono" id="wsDotsFrameStats">${v.dot_table_path ? "Loading dot table…" : "Extract dots to draw this skeleton"}</span>
          </div>
        </div>
        ${v.dot_table_path ? `
          <div class="dots-conf-panel">
            <div class="dots-conf-head">
              <div class="dots-conf-title-group">
                <span class="dots-conf-label">Frame confidence timeline</span>
                <span class="dots-conf-legend">
                  <span><i class="dots-conf-swatch is-ok"></i>Good</span>
                  <span><i class="dots-conf-swatch is-warn"></i>Low</span>
                  <span><i class="dots-conf-swatch is-miss"></i>None</span>
                </span>
              </div>
              <div class="dots-conf-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="dots-jump-best">Best frame</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="dots-jump-worst">Worst frame</button>
              </div>
            </div>
            <canvas id="wsDotsConfCanvas" class="dots-conf-canvas" width="480" height="26" aria-label="Clickable frame confidence timeline"></canvas>
          </div>
        ` : ""}
        <div class="ws-inspector-section">
          <h3>Dot-table quality summary</h3>
          <div id="wsDotsSummaryMount">
            <p class="ws-inline-note">${v.dot_table_path ? "Loading summary…" : "No dot table saved for this clip yet."}</p>
          </div>
        </div>
      `, () => {
        bindDotsPreviewVideo();
        bindDotsConfCanvas();
      });
      bindDotsPreviewVideo();
      bindDotsConfCanvas();
      renderDotsSummaryMount();
      drawDotsConfidenceTimeline();
      if (footerEl) {
        footerEl.classList.remove("hidden");
        renderIntoIfChanged(footerEl, `dots-f|${v.video_id}|${Boolean(v.dot_table_path)}`, `
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="inspect-video" data-video-id="${escapeHtml(v.video_id)}">Video Details</button>
          <button type="button" class="btn btn-primary btn-sm" data-ws-action="extract-one" data-video-id="${escapeHtml(v.video_id)}">${v.dot_table_path ? "Redo Extraction" : "Extract Body Dots"}</button>
        `);
      }
    } else {
      const camLabel = { side: "Side view", front: "Front view", other: "Other angle" }[v.camera_view] || "Not recorded";
      if (badgeEl) {
        const sp = v.split || "unassigned";
        badgeEl.className = `badge ${sp === "test" ? "warn" : sp === "val" ? "accent" : "neutral"}`;
        badgeEl.id = "clipInspectorBadge";
        setText(badgeEl, formatSplitName(v.split));
      }
      const sig = `video|${v.video_id}|${v.split}|${v.dot_table_path || ""}|${v.licence || ""}|${v.commercial_ok}`;
      renderIntoIfChanged(bodyEl, sig, `
        <div class="ws-video-bar-pair">
          <div class="ws-video-frame">
            <video id="inspectorVideo" src="/api/videos/${encodeURIComponent(v.video_id)}/stream" muted playsinline controls preload="metadata"></video>
          </div>
          <div class="ws-video-meta-bar">
            <span><strong>${escapeHtml(formatExercise(v.exercise_id))}</strong> · ${escapeHtml(v.filename || v.video_id)}</span>
            <span class="mono">${escapeHtml(v.person_id)}</span>
          </div>
        </div>
        <div class="ws-badge-row" style="margin-top:12px">
          ${splitBadgeHtml(v.split)}
          ${v.dot_table_path ? `<span class="badge ok">Dots extracted</span>` : `<span class="badge neutral">Raw clip</span>`}
          <span class="badge ${v.licence ? "neutral" : "warn"}">${escapeHtml(v.licence || "No licence tag")}</span>
        </div>
        <div class="ws-inspector-section">
          <h3>Clip details</h3>
          <div class="ws-verify-grid">
            <div class="ws-verify-item"><span>Person ID</span><span class="mono">${escapeHtml(v.person_id)}</span></div>
            <div class="ws-verify-item"><span>Camera view</span><span>${escapeHtml(camLabel)}</span></div>
            <div class="ws-verify-item"><span>Resolution</span><span class="mono">${v.width || "--"}×${v.height || "--"}</span></div>
            <div class="ws-verify-item"><span>Frame rate</span><span class="mono">${v.fps ? `${Number(v.fps).toFixed(1)} fps` : "--"}</span></div>
            <div class="ws-verify-item"><span>Duration</span><span class="mono">${formatDurationSec(v.duration_ms)}</span></div>
            <div class="ws-verify-item"><span>Commercial OK</span><span>${v.commercial_ok == null ? "--" : v.commercial_ok ? "Yes" : "No"}</span></div>
            ${v.dataset ? `<div class="ws-verify-item" style="grid-column:1 / -1"><span>Dataset source</span><span class="mono">${escapeHtml(v.dataset)}</span></div>` : ""}
          </div>
        </div>
      `);
      if (footerEl) {
        footerEl.classList.remove("hidden");
        renderIntoIfChanged(footerEl, `vid-f|${v.video_id}|${Boolean(v.dot_table_path)}`, `
          <button type="button" class="btn btn-secondary btn-sm" data-ws-action="extract-one" data-video-id="${escapeHtml(v.video_id)}">${v.dot_table_path ? "Re-extract Dots" : "Extract Dots"}</button>
          ${v.dot_table_path
            ? `<button type="button" class="btn btn-primary btn-sm" data-ws-action="inspect-dots" data-video-id="${escapeHtml(v.video_id)}">Inspect Skeleton →</button>`
            : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="dots">Open Body Dots</button>`}
        `);
      }
    }
  }

  function frameConfidenceMetrics(frame) {
    const kps = Array.isArray(frame?.keypoints) ? frame.keypoints : [];
    if (!kps.length) return { tracked: 0, confident: 0, mean: 0 };
    let tracked = 0;
    let confident = 0;
    let sum = 0;
    for (const kp of kps) {
      const sc = Number(kp.score) || 0;
      if (sc > 0) tracked += 1;
      if (sc > 0.3) confident += 1;
      sum += sc;
    }
    return { tracked, confident, mean: sum / kps.length };
  }

  function findBestAndWorstDotFrames(frames) {
    if (!Array.isArray(frames) || frames.length === 0) return { bestIdx: 0, worstIdx: 0, firstGoodIdx: 0 };
    let bestIdx = 0;
    let bestMean = -1;
    let worstIdx = 0;
    let worstMean = Infinity;
    let firstGoodIdx = -1;
    for (let i = 0; i < frames.length; i += 1) {
      const m = frameConfidenceMetrics(frames[i]);
      if (m.mean > bestMean) { bestMean = m.mean; bestIdx = i; }
      if (m.mean < worstMean) { worstMean = m.mean; worstIdx = i; }
      if (firstGoodIdx === -1 && m.confident >= 10 && m.mean >= 0.5) firstGoodIdx = i;
    }
    if (firstGoodIdx === -1) {
      firstGoodIdx = frames.findIndex((f) => frameConfidenceMetrics(f).confident >= 5);
    }
    return { bestIdx, worstIdx, firstGoodIdx: firstGoodIdx >= 0 ? firstGoodIdx : bestIdx };
  }

  function maybeAutoSeekPastBlankIntro(vid) {
    if (!vid || !state.clipInspector?.open || state.clipInspector.mode !== "dots") return;
    const curId = state.selectedDotsVideoId;
    if (!curId || state.autoSeekedForVideoId === curId) return;
    const table = state.dotsPreview.videoId === curId ? state.dotsPreview.table : null;
    if (!table || !Array.isArray(table.frames) || table.frames.length === 0) return;
    const doSeek = () => {
      if (state.autoSeekedForVideoId === curId) return;
      state.autoSeekedForVideoId = curId;
      if ((vid.currentTime || 0) > 0.15) return;
      const firstM = frameConfidenceMetrics(table.frames[0]);
      if (firstM.confident >= 5) return;
      const { firstGoodIdx } = findBestAndWorstDotFrames(table.frames);
      const targetMs = Number(table.frames[firstGoodIdx]?.timestamp_ms || 0);
      if (targetMs > 0) {
        vid.currentTime = targetMs / 1000;
      }
    };
    if (vid.readyState >= 1) doSeek();
    else vid.addEventListener("loadedmetadata", doSeek, { once: true });
  }

  function drawDotsConfidenceTimeline() {
    const canvas = $("wsDotsConfCanvas");
    const vid = $("wsDotsVideo");
    if (!canvas) return;
    const table = state.dotsPreview.videoId === state.selectedDotsVideoId ? state.dotsPreview.table : null;
    const rectW = Math.max(240, Math.round(canvas.clientWidth || 480));
    const h = 26;
    if (canvas.width !== rectW || canvas.height !== h) {
      canvas.width = rectW;
      canvas.height = h;
    }
    const ctx = canvas.getContext("2d");
    const styles = getComputedStyle(document.documentElement);
    const bg = styles.getPropertyValue("--color-ground-canvas").trim() || "#171614";
    const pass = styles.getPropertyValue("--color-pass-border").trim() || "#2f855a";
    const warn = styles.getPropertyValue("--color-caution-border").trim() || "#d69e2e";
    const alert = styles.getPropertyValue("--color-alert-border").trim() || "#c53d34";
    const ink = styles.getPropertyValue("--color-ink-primary").trim() || "#f2ede6";
    ctx.fillStyle = bg;
    ctx.fillRect(0, 0, rectW, h);
    if (!table || !Array.isArray(table.frames) || table.frames.length === 0) return;

    const n = table.frames.length;
    const cols = Math.min(rectW, n);
    const colW = rectW / cols;
    for (let x = 0; x < cols; x += 1) {
      const i0 = Math.floor((x * n) / cols);
      const i1 = Math.max(i0 + 1, Math.floor(((x + 1) * n) / cols));
      let sumMean = 0;
      let anyTracked = false;
      for (let i = i0; i < i1; i += 1) {
        const m = frameConfidenceMetrics(table.frames[i]);
        sumMean += m.mean;
        if (m.tracked > 0) anyTracked = true;
      }
      const avg = sumMean / (i1 - i0);
      ctx.fillStyle = !anyTracked ? alert : avg >= 0.5 ? pass : warn;
      ctx.fillRect(x * colW, 0, Math.ceil(colW), h);
    }

    if (vid) {
      const startMs = Number(table.frames[0]?.timestamp_ms || 0);
      const endMs = Number(table.frames[n - 1]?.timestamp_ms || table.header?.duration_ms || 1);
      const span = Math.max(1, endMs - startMs);
      const curMs = (vid.currentTime || 0) * 1000;
      const frac = Math.max(0, Math.min(1, (curMs - startMs) / span));
      const px = Math.round(frac * (rectW - 2)) + 1;
      ctx.fillStyle = ink;
      ctx.fillRect(px - 1, 0, 2, h);
    }
  }

  function bindDotsConfCanvas() {
    const canvas = $("wsDotsConfCanvas");
    if (!canvas || canvas.dataset.bound === "1") return;
    canvas.dataset.bound = "1";
    const seekFromPointer = (ev) => {
      const vid = $("wsDotsVideo");
      const table = state.dotsPreview.videoId === state.selectedDotsVideoId ? state.dotsPreview.table : null;
      if (!vid || !table || !Array.isArray(table.frames) || !table.frames.length) return;
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - rect.left) / Math.max(1, rect.width)));
      const idx = Math.min(table.frames.length - 1, Math.floor(frac * table.frames.length));
      const targetMs = Number(table.frames[idx]?.timestamp_ms || 0);
      vid.currentTime = targetMs / 1000;
    };
    let dragging = false;
    canvas.addEventListener("pointerdown", (ev) => {
      dragging = true;
      canvas.setPointerCapture?.(ev.pointerId);
      seekFromPointer(ev);
    });
    canvas.addEventListener("pointermove", (ev) => {
      if (dragging) seekFromPointer(ev);
    });
    ["pointerup", "pointercancel"].forEach((evName) => {
      canvas.addEventListener(evName, () => { dragging = false; });
    });
  }

  function bindDotsPreviewVideo() {
    const vid = $("wsDotsVideo");
    if (!vid || vid.dataset.bound === "1") return;
    vid.dataset.bound = "1";
    ["timeupdate", "seeked", "loadedmetadata", "play", "pause"].forEach((ev) => {
      vid.addEventListener(ev, () => {
        updateDotsPreviewOverlay();
        drawDotsConfidenceTimeline();
      });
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
        drawDotsConfidenceTimeline();
      }
      return;
    }
    if (state.dotsPreview.loading && state.dotsPreview.videoId === curId) return;
    if (state.dotsPreview.videoId === curId && state.dotsPreview.table && !state.dotsPreview.stale) {
      renderDotsSummaryMount();
      updateDotsPreviewOverlay();
      drawDotsConfidenceTimeline();
      maybeAutoSeekPastBlankIntro(vid || $("wsDotsVideo"));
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
      state.dotsSummariesByVideo[curId] = { path: v.dot_table_path, loading: false, data: summary, error: null };
    } catch (err) {
      if (state.selectedDotsVideoId !== curId) return;
      state.dotsPreview = { videoId: curId, table: null, summary: null, loading: false, error: err.message };
    }
    renderDotsSummaryMount();
    updateDotsPreviewOverlay();
    drawDotsConfidenceTimeline();
    maybeAutoSeekPastBlankIntro(vid || $("wsDotsVideo"));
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
    const vidId = state.clipInspector?.open && state.clipInspector.mode === "dots"
      ? state.clipInspector.videoId
      : state.selectedDotsVideoId;
    const dp = state.dotsPreview;
    const s = (vidId && state.dotsSummariesByVideo[vidId]?.data) || (dp.videoId === vidId ? dp.summary : null);
    if (!s) {
      const v = (state.index?.videos || []).find((x) => x.video_id === vidId);
      const msg = dp.videoId === vidId && dp.error
        ? `Could not load dot summary: ${escapeHtml(dp.error)}`
        : v?.dot_table_path ? "Loading summary…" : "No dot table saved for this clip yet.";
      const html = `<p class="ws-inline-note">${msg}</p>`;
      if (mount.dataset.sig !== html) {
        mount.dataset.sig = html;
        mount.innerHTML = html;
      }
      return;
    }
    const activeModel = (state.index?.models || []).find((m) => m.model_id === state.index?.active_pose_model_id) || null;
    const matchBadge = activeModel?.sha256 && s.pose_model_sha256
      ? (s.pose_model_sha256 === activeModel.sha256
          ? `<span class="badge ok">Matches active</span>`
          : `<span class="badge warn">Differs from active</span>`)
      : "";
    const html = `
      <div class="ws-verify-grid">
        <div class="ws-verify-item"><span>Frames saved</span><span class="mono">${s.frame_count ?? "--"}</span></div>
        <div class="ws-verify-item"><span>Frames with person</span><span class="mono">${s.frames_with_bbox != null ? `${s.frames_with_bbox} / ${s.frame_count ?? "--"}` : "--"}</span></div>
        <div class="ws-verify-item"><span>Mean keypoint score</span><span class="mono">${s.mean_keypoint_score != null ? `${Math.round(Number(s.mean_keypoint_score) * 100)}%` : "--"}</span></div>
        <div class="ws-verify-item"><span>Low-confidence frames</span><span class="mono">${s.low_confidence_frame_fraction != null ? `${(Number(s.low_confidence_frame_fraction) * 100).toFixed(1)}%` : "--"}</span></div>
        <div class="ws-verify-item"><span>Source fps</span><span class="mono">${s.source_fps != null ? Number(s.source_fps).toFixed(1) : "--"}</span></div>
        <div class="ws-verify-item"><span>Skeleton</span><span class="mono">${escapeHtml(s.skeleton_id || "--")}</span></div>
        <div class="ws-verify-item" style="grid-column:1 / -1"><span>Pose model</span><span class="mono">${escapeHtml(s.pose_model_id || "--")}</span></div>
        <div class="ws-verify-item" style="grid-column:1 / -1"><span>Pose SHA-256</span><span class="ws-badge-row"><span class="mono" title="${escapeHtml(s.pose_model_sha256 || "")}">${escapeHtml(String(s.pose_model_sha256 || "--").slice(0, 12))}…</span>${matchBadge}</span></div>
      </div>
      <p class="ws-inline-note" style="margin-top:8px">Solid dots = confident joints (&gt;30%) · hollow rings = low-confidence estimates · untracked joints hidden.</p>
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
        <div class="ws-split-visual" id="step4SplitVisual">
          <div class="ws-overview-collapse">
            <div class="ws-collapse-inner">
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
            </div>
          </div>
          <div class="ws-split-track" title="Train ${tr} · Val ${va} · Test ${te}">
            ${total > 0 ? `<span class="ws-seg-train" style="flex:${tr || 0.001}"></span><span class="ws-seg-val" style="flex:${va || 0.001}"></span><span class="ws-seg-test" style="flex:${te || 0.001}"></span>` : ""}
          </div>
          <div class="ws-overview-collapse">
            <div class="ws-collapse-inner">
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
          </div>
        </div>

        <div class="ws-section ws-sticky-controls" id="step4StickyControls">
          <div class="ws-section-head ws-sticky-controls-head">
            <div>
              <h3>Automatic person-level assignment</h3>
              <p class="ws-section-sub">Groups clips by <code>person_id</code> first, then assigns whole people to splits so a person can never straddle train and test.</p>
            </div>
            <button type="button" class="ws-sticky-collapse-btn" data-ws-action="toggle-sticky-controls" aria-expanded="true" aria-controls="step4StickyBody" title="Stays docked under the overview — collapses automatically as you scroll down and expands at the top">
              <span class="ws-sticky-collapse-label">Collapse</span>
              <svg class="ws-sticky-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
            </button>
          </div>
          <div class="ws-collapse-grid" id="step4StickyBody">
            <div class="ws-collapse-inner">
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
          </div>
        </div>

        <div class="ws-section flush ws-table-sticky-section">
          <div class="ws-section-head ws-table-sticky-head">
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

  function step5DotReadyVideos() {
    return [
      ...(state.index?.videos || []),
      ...(state.index?.testing_videos || []),
    ].filter((v) => Boolean(v.dot_table_path));
  }

  function buildStep5Body(stationId) {
    const videos = state.index?.videos || [];
    const dotReady = step5DotReadyVideos();
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const cards = state.repCards || [];
    const takeover = isStepTakenOver("reps");
    const filter = state.repGalleryFilter || "all";
    const filtered = filter === "all" ? cards : cards.filter((c) => c.exercise_id === filter);
    const shownCards = filtered.slice(-36).reverse();
    const processedClips = Math.max(videos.filter((v) => v.reps_proposed).length, new Set(cards.map((c) => c.video_id)).size);
    const scopeVideo = videos.find((v) => v.video_id === state.step5VideoScope)
      || dotReady[0]
      || null;
    const activeProfile = scopeVideo
      ? (state.exercises || []).find((e) => e.exercise_id === scopeVideo.exercise_id)
      : null;
    const draft = state.step5IntervalDraft;
    const draftVideoId = draft.video_id || scopeVideo?.video_id || "";

    const sig = [
      stationId, withDots, processedClips, takeover, filter,
      videos.filter((v) => v.dot_table_path).map((v) => v.video_id).join(","),
      shownCards.map((c) => c.rep_id).join(","),
      cards.length,
      state.step5VideoScope, activeProfile?.segmentation_mode || "",
      draftVideoId, draft.start_ms, draft.end_ms,
      state.step5IntervalResult ? "i1" : "i0", state.step5IntervalError || "",
      state.step5SignalPreset, state.step5CompareReference ? "1" : "0", state.step5SignalResult ? "s1" : "s0", state.step5SignalError || "",
      dotReady.map((v) => v.video_id).join(","),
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
                <span class="ws-rep-cap-title">${escapeHtml(formatExercise(c.exercise_id))} · Rep ${repIdx}${c.segment_kind ? `<span class="ws-rep-cap-badge badge accent mono">${escapeHtml(c.segment_kind)}</span>` : ""}</span>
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
          <div class="ws-section ws-sticky-controls" id="step5StickyControls">
            <div class="ws-section-head ws-sticky-controls-head">
              <div>
                <h3>Generate evidence cards</h3>
                <p class="ws-section-sub">Runs the deterministic Rust rep finder on saved dot tables — no AI model needed to propose reps.</p>
              </div>
              <button type="button" class="ws-sticky-collapse-btn" data-ws-action="toggle-sticky-controls" aria-expanded="true" aria-controls="step5StickyBody" title="Stays docked under the overview — collapses automatically as you scroll down and expands at the top">
                <span class="ws-sticky-collapse-label">Collapse</span>
                <svg class="ws-sticky-chevron" viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>
              </button>
            </div>
            <div class="ws-collapse-grid" id="step5StickyBody">
              <div class="ws-collapse-inner">
                <form id="wsRepOptionsForm" class="ws-form-grid">
                  <div class="field ws-col-5">
                    <label for="wsRepVideoScope">Clips to process</label>
                    <select id="wsRepVideoScope">
                      <option value="">All clips with dot tables (${withDots})</option>
                      ${videos.filter((v) => v.dot_table_path).map((v) => `<option value="${escapeHtml(v.video_id)}"${state.step5VideoScope === v.video_id ? " selected" : ""}>${escapeHtml(v.filename)} · ${escapeHtml(formatExercise(v.exercise_id))}</option>`).join("")}
                    </select>
                  </div>
                  <div class="field ws-col-2">
                    <label for="wsRepKeyframes">Keyframes (5–12)</label>
                    <input type="number" id="wsRepKeyframes" min="5" max="12" step="1" value="9" />
                  </div>
                  <div class="ws-col-5 ws-form-actions">
                    <span class="ws-inline-note">Active profile segmentation: <span class="badge accent mono">${escapeHtml(activeProfile?.segmentation_mode || "none")}</span>${activeProfile ? ` · ${escapeHtml(shortExerciseName(activeProfile.exercise_id))}` : ""}</span>
                  </div>
                </form>
              </div>
            </div>
          </div>
          <div class="ws-section">
            <div class="ws-section-head">
              <div>
                <h3>Inspector tools</h3>
                <p class="ws-section-sub">Inspect any custom time range or preview a body-angle signal curve from saved body dots.</p>
              </div>
            </div>
            <div class="ws-grid-2">
              <div class="ws-panel">
                <div class="ws-badge-row" style="justify-content:space-between;margin-bottom:6px">
                  <span class="ws-panel-title" style="margin:0">Inspect custom range</span>
                  <span class="badge neutral mono">intervals</span>
                </div>
                <form id="wsIntervalInspectForm" class="ws-form-grid">
                  <div class="field ws-col-6">
                    <label for="wsIntervalVideo">Clip</label>
                    <select id="wsIntervalVideo">
                      ${dotReady.length ? dotReady.map((v) => `<option value="${escapeHtml(v.video_id)}"${draftVideoId === v.video_id ? " selected" : ""}>${escapeHtml(v.filename)} · ${escapeHtml(formatExercise(v.exercise_id))}</option>`).join("") : `<option value="">No dot-ready clips</option>`}
                    </select>
                  </div>
                  <div class="field ws-col-3">
                    <label for="wsIntervalStartMs">Start (ms)</label>
                    <input type="number" id="wsIntervalStartMs" min="0" step="100" value="${escapeHtml(draft.start_ms || "0")}" />
                  </div>
                  <div class="field ws-col-3">
                    <label for="wsIntervalEndMs">End (ms)</label>
                    <input type="number" id="wsIntervalEndMs" min="1" step="100" value="${escapeHtml(draft.end_ms || "2000")}" />
                  </div>
                  <div class="ws-col-12 ws-form-actions">
                    <button type="submit" class="btn btn-primary btn-sm"${dotReady.length ? "" : " disabled"}>Inspect</button>
                    <span class="ws-inline-note">Builds a keyframe grid and metrics without writing cards.</span>
                  </div>
                </form>
                <div id="wsIntervalErrorMount">${state.step5IntervalError ? `<div class="inline-banner error" role="alert">${escapeHtml(state.step5IntervalError)}</div>` : ""}</div>
                <div id="wsIntervalResult" class="ws-inspect-result"></div>
              </div>
              <div class="ws-panel">
                <div class="ws-badge-row" style="justify-content:space-between;margin-bottom:6px">
                  <span class="ws-panel-title" style="margin:0">Signals</span>
                  <span class="badge neutral mono">curve</span>
                </div>
                <div class="ws-form-grid">
                  <div class="field ws-col-7">
                    <label for="wsSignalPreset">Preset</label>
                    <select id="wsSignalPreset">
                      ${Object.entries(SIGNAL_PRESETS).map(([key, p]) => `<option value="${key}"${state.step5SignalPreset === key ? " selected" : ""}>${escapeHtml(p.label)}</option>`).join("")}
                    </select>
                  </div>
                  <div class="field ws-col-5">
                    <label class="ws-check-label" for="wsSignalCompareRef">
                      <input type="checkbox" id="wsSignalCompareRef"${state.step5CompareReference ? " checked" : ""} />
                      <span>Compare reference</span>
                    </label>
                    <p class="field-help">Deviation vs reference clips</p>
                  </div>
                  <div class="ws-col-12 ws-form-actions">
                    <button type="button" class="btn btn-secondary btn-sm" data-ws-action="compute-signals"${dotReady.length ? "" : " disabled"}>Compute Curve</button>
                  </div>
                </div>
                <div id="wsSignalErrorMount">${state.step5SignalError ? `<div class="inline-banner error" role="alert">${escapeHtml(state.step5SignalError)}</div>` : ""}</div>
                <div id="wsSignalsResult" class="ws-inspect-result"></div>
              </div>
            </div>
          </div>
          <div class="ws-section">
            <div class="ws-section-head">
              <div>
                <h3>Rep card gallery</h3>
                <p class="ws-section-sub">${cards.length ? `Showing ${shownCards.length} of ${filtered.length} matching cards (${cards.length} total). Click any card to review it in Step 6.` : "Generated cards appear here with keyframe grids and angle summaries."}</p>
              </div>
              <div class="label-pill-strip">
                ${[["all", "All"], ...sortedExerciseEntries().map((e) => [e.exercise_id, shortExerciseName(e.exercise_id)])].map(([k, label]) => `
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
      afterRender: renderStep5InspectResults,
    };
  }

  function buildStep6GuideBody(stationId) {
    const lsum = state.labelQueueSummary || {};
    const total = Number(lsum.total || 0);
    const gold = Number(lsum.gold || 0);
    const envs = state.configuredApiKeyEnvs || [];
    const report = state.calibrationReport;
    const profiles = sortedExerciseEntries();
    const takeover = isStepTakenOver("labels");
    const sig = [
      "guide", stationId, total, gold, envs.join(","),
      report ? (report.applied ? "a" : "e") : "n",
      state.step6AutolabelOpen, takeover,
      profiles.map((p) => `${p.exercise_id}:${p.segmentation_mode || ""}:${p.profile_source || ""}`).join(","),
    ].join("|");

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
        <div class="ws-section">
          <div class="ws-section-head">
            <div>
              <h3>Exercise Profiles</h3>
              <p class="ws-section-sub">Layered exercise profiles on this device. Click a profile to view or edit its JSON (saving requires Step 6 takeover).</p>
            </div>
            <span class="badge ${takeover ? "accent" : "neutral"}">${takeover ? "Manual editing on" : "Takeover required"}</span>
          </div>
          <div class="ws-profile-list">
            ${profiles.map((p) => `
              <button type="button" class="ws-profile-row" data-ws-action="open-exercise-profile" data-exercise-id="${escapeHtml(p.exercise_id)}">
                <span class="ws-profile-id mono">${escapeHtml(p.exercise_id)}</span>
                <span class="ws-profile-title">${escapeHtml(p.title || shortExerciseName(p.exercise_id))}</span>
                <span class="badge accent mono">${escapeHtml(p.segmentation_mode || "none")}</span>
                <span class="badge neutral mono">${escapeHtml(p.profile_source || "none")}</span>
              </button>
            `).join("") || `<p class="empty-inline">No exercise profiles found.</p>`}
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
              ${exerciseOptionsHtml("")}
            </select>
          </div>
          <div class="field ws-col-12">
            <label for="wsAlTags">Tags filter (optional, CSV)</label>
            <input type="text" id="wsAlTags" class="ws-tag-filter" placeholder="e.g. session:am, camera:side" aria-label="Optional comma-separated tag filter for auto-labeling" />
            <p class="field-help">Only task cards whose video has all listed tags (AND match).</p>
          </div>
          <div class="field ws-col-4">
            <label for="wsAlBaseUrl">Base URL (optional, OpenAI-compatible)</label>
            <input type="text" id="wsAlBaseUrl" placeholder="https://api.example.com/v1" />
          </div>
          <div class="field ws-col-4">
            <label for="wsAlMaxRetries">Max retries (optional)</label>
            <input type="number" id="wsAlMaxRetries" min="0" max="10" placeholder="server default" />
          </div>
          <div class="field ws-col-4">
            <label for="wsAlDelayMs">Retry delay ms (optional)</label>
            <input type="number" id="wsAlDelayMs" min="0" max="60000" placeholder="server default" />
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

  function setProfileModalFeedback(message, tone = "error") {
    const el = $("profileModalFeedback");
    if (!el) return;
    if (!message) {
      el.className = "inline-banner hidden";
      el.textContent = "";
      return;
    }
    el.className = `inline-banner ${tone}`;
    el.textContent = message;
  }

  function closeExerciseProfileModal() {
    state.profileModal = { open: false, exerciseId: null, savedJson: "" };
    $("exerciseProfileModal")?.classList.add("hidden");
    setProfileModalFeedback("");
    const saveBtn = $("btnSaveProfileModal");
    if (saveBtn) {
      state.confirmActionKey = null;
      saveBtn.textContent = "Save Profile";
      saveBtn.classList.remove("is-confirming");
    }
  }

  function closeMethodPreviewModal() {
    state.methodPreview = { open: false, name: "", loading: false, detail: null, error: "" };
    $("methodPreviewModal")?.classList.add("hidden");
    const body = $("methodPreviewBody");
    if (body) {
      body.innerHTML = "";
      body.dataset.sig = "";
    }
  }

  function renderMethodPreviewModal() {
    const modal = $("methodPreviewModal");
    const body = $("methodPreviewBody");
    if (!modal || !body) return;
    const mp = state.methodPreview;
    modal.classList.toggle("hidden", !mp.open);
    if (!mp.open) return;
    $("methodPreviewTitle").textContent = `Training Method · ${mp.name}`;
    const meta = mp.detail?.metadata || null;
    $("methodPreviewSub").textContent = meta?.description || "Read-only snapshot of the saved method scripts.";
    const metaLine = meta?.method_sha256
      ? `sha256: ${String(meta.method_sha256).slice(0, 12)}… · contract ${meta.method_contract ?? 1}`
      : "";
    const sig = `${mp.name}:${mp.loading}:${mp.error || ""}:${metaLine}:${(mp.detail?.train_py || "").length}:${(mp.detail?.export_py || "").length}`;
    if (body.dataset.sig === sig) return;
    body.dataset.sig = sig;
    if (mp.loading) {
      body.innerHTML = `<p class="ws-inline-note"><span class="mini-spinner" aria-hidden="true"></span> Loading method scripts…</p>`;
    } else if (mp.error) {
      body.innerHTML = `<div class="inline-banner error" role="alert">${escapeHtml(mp.error)}</div>`;
    } else {
      body.innerHTML = `
        ${metaLine ? `<p class="ws-method-meta mono">${escapeHtml(metaLine)}</p>` : ""}
        <div class="field">
          <label for="methodPreviewTrain">train.py</label>
          <pre class="ws-modal-json" id="methodPreviewTrain">${escapeHtml(mp.detail?.train_py || "")}</pre>
        </div>
        <div class="field ws7-method-section">
          <label for="methodPreviewExport">export.py</label>
          <pre class="ws-modal-json" id="methodPreviewExport">${escapeHtml(mp.detail?.export_py || "")}</pre>
        </div>`;
    }
  }

  async function openMethodPreview(name) {
    if (!name) return;
    state.methodPreview = { open: true, name, loading: true, detail: null, error: "" };
    renderMethodPreviewModal();
    try {
      const detail = await api(`/api/methods/${encodeURIComponent(name)}`);
      if (!state.methodPreview.open || state.methodPreview.name !== name) return;
      state.methodPreview.loading = false;
      state.methodPreview.detail = detail || null;
      state.methodPreview.error = detail?.train_py == null ? "No scripts returned for this method." : "";
    } catch (err) {
      if (!state.methodPreview.open || state.methodPreview.name !== name) return;
      state.methodPreview.loading = false;
      state.methodPreview.error = err.message || "Could not load method scripts.";
    }
    renderMethodPreviewModal();
  }

  async function openExerciseProfileModal(exerciseId) {
    if (!exerciseId) return;
    state.profileModal = { open: true, exerciseId, savedJson: "" };
    $("exerciseProfileModal")?.classList.remove("hidden");
    $("profileModalTitle").textContent = `Exercise Profile · ${exerciseId}`;
    $("profileModalSub").textContent = "Layered profile stored on this device — repo rubrics are never modified.";
    $("profileModalHint").textContent = isStepTakenOver("labels")
      ? "Step 6 takeover is on — two-click confirm to save."
      : "Turn on 'Do this step myself' in Step 6 to save profile edits.";
    $("profileModalJson").value = "Loading profile...";
    $("profileModalJson").disabled = true;
    setProfileModalFeedback("");
    try {
      const profile = await api(`/api/exercises/${encodeURIComponent(exerciseId)}`);
      if (!state.profileModal.open || state.profileModal.exerciseId !== exerciseId) return;
      const json = JSON.stringify(profile, null, 2);
      state.profileModal.savedJson = json;
      $("profileModalJson").value = json;
      $("profileModalJson").disabled = false;
    } catch (err) {
      if (!state.profileModal.open) return;
      $("profileModalJson").disabled = false;
      $("profileModalJson").value = "";
      setProfileModalFeedback(`Could not load profile: ${err.message}`);
    }
  }

  async function saveExerciseProfileModal(btn) {
    const modal = state.profileModal;
    if (!modal.open || !modal.exerciseId) return;
    if (!isStepTakenOver("labels")) {
      setProfileModalFeedback("Turn on 'Do this step myself' in Step 6 before saving a profile.");
      return;
    }
    let parsed;
    try {
      parsed = JSON.parse($("profileModalJson").value || "");
    } catch (err) {
      setProfileModalFeedback(`Invalid profile JSON: ${err.message}`);
      return;
    }
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      setProfileModalFeedback("Profile JSON must be an object.");
      return;
    }
    const exerciseId = modal.exerciseId;
    confirmTwoStep(`profile-save:${exerciseId}`, btn, "Confirm Save", async () => {
      btn.disabled = true;
      setProfileModalFeedback("");
      try {
        const res = await api(`/api/exercises/${encodeURIComponent(exerciseId)}`, {
          method: "PUT",
          body: JSON.stringify(parsed),
        });
        const canonical = JSON.stringify(res.profile || parsed, null, 2);
        state.profileModal.savedJson = canonical;
        $("profileModalJson").value = canonical;
        const versionMsg = res.auto_bumped
          ? `auto_bumped: true — rubric version ${res.old_rubric_version || "?"} → ${res.new_rubric_version || "?"}`
          : `Rubric version ${res.new_rubric_version || res.profile?.rubric_version || "unchanged"}`;
        const older = Number(res.labels_on_older_version || 0);
        setProfileModalFeedback(
          `Saved ${exerciseId}. ${versionMsg}${older ? ` · ${older} label(s) on an older version.` : ""}`,
          "ok"
        );
        await Promise.all([fetchExercises(), fetchRubrics()]);
        renderTheater();
      } catch (err) {
        setProfileModalFeedback(`Could not save profile: ${err.message}`);
      } finally {
        if (document.body.contains(btn)) btn.disabled = false;
      }
    });
  }

  const WS7_CHECK_SVG = `<svg viewBox="0 0 16 16" width="10" height="10" fill="none" aria-hidden="true"><path d="m3.5 8.2 3 3 6-6.5" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>`;

  function step7ScoreOf(r) {
    return (Number(r?.phase_accuracy) || 0) + (Number(r?.quality_f1) || 0) + (Number(r?.fault_f1) || 0);
  }

  function step7UsableLabels(byEx, exId, split) {
    const cell = byEx?.[exId]?.[split] || {};
    return Number(cell.accepted || 0) + Number(cell.gold || 0);
  }

  function step7GateSnapshot() {
    const videos = state.index?.videos || [];
    const withDots = videos.filter((v) => Boolean(v.dot_table_path)).length;
    const lc = state.pipelineStatus?.label_counts || {};
    const trainLabels = Number(lc.accepted_train || 0);
    const testLabels = Number(lc.accepted_test || 0);
    const summary = state.pipelineStatus?.split_health?.summary || {};
    const recPer = summary.recordings_per_split || {};
    const trClips = Number(recPer.train || 0);
    const vaClips = Number(recPer.val || 0);
    const teClips = Number(recPer.test || 0);
    const tePeople = Number(summary.people_per_split?.test ?? teClips) || 0;
    const locked = Boolean(state.pipelineStatus?.test_split_locked);
    const pyReady = state.environment?.python_training_ready !== false;
    const pyIssue = state.environment?.python_issue || "";

    const gates = [
      {
        key: "dots",
        title: "Body dots extracted",
        sub: `${withDots} of ${videos.length} clips have dot tables`,
        ok: withDots > 0,
        action: "goto-step",
        step: "dots",
        fixLabel: "Open Body Dots",
      },
      {
        key: "train",
        title: "Train labels",
        sub: `${trainLabels} accepted/gold in train (${trClips} train clips)`,
        ok: trainLabels > 0,
        action: "goto-step",
        step: trClips === 0 && trainLabels === 0 ? "splits" : "labels",
        fixLabel: trClips === 0 && trainLabels === 0 ? "Open Person Splits" : "Open Rep Labels",
      },
      {
        key: "test",
        title: "Held-out test labels",
        sub: `${testLabels} accepted/gold in test (${teClips} test clip${teClips === 1 ? "" : "s"})`,
        ok: testLabels > 0,
        action: "goto-step",
        step: teClips === 0 ? "splits" : "labels",
        fixLabel: teClips === 0 ? "Open Person Splits" : "Open Rep Labels",
      },
      {
        key: "python",
        title: "Python training environment",
        sub: pyReady ? "PyTorch virtual environment and motions_py ready" : (pyIssue || "Missing Python training env"),
        ok: pyReady,
        action: "open-settings",
        pref: "pref-env",
        fixLabel: "Set Up Python in Settings",
      },
    ];
    const gatesReadyCount = gates.filter((g) => g.ok).length;
    return {
      videos, withDots, trainLabels, testLabels, trClips, vaClips, teClips, tePeople,
      locked, pyReady, pyIssue, gates, gatesReadyCount, canTrain: gatesReadyCount === 4,
    };
  }

  function formatRunStamp(ms) {
    const d = Number(ms) > 0 ? new Date(Number(ms)) : null;
    if (!d || Number.isNaN(d.getTime())) return "--";
    const mon = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"][d.getMonth()];
    const hh = String(d.getHours()).padStart(2, "0");
    const mm = String(d.getMinutes()).padStart(2, "0");
    return `${mon} ${d.getDate()}, ${hh}:${mm}`;
  }

  function syncStep7EpochPresets(val) {
    document.querySelectorAll("#wsTrainOptionsForm .ws7-preset").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.epochs) === Number(val));
    });
    const draft = adrStep7Draft();
    draft.epochs = String(val ?? draft.epochs ?? "");
  }

  function adrRunValScore(run) {
    const v = run?.val_combined_score ?? run?.metrics?.val_combined_score ?? run?.last_val_metrics?.val_combined_score ?? run?.last_val_metrics?.combined_score ?? run?.metrics?.combined_score;
    return v != null && Number.isFinite(Number(v)) ? Number(v) : null;
  }

  function adrRunOptionLabel(run) {
    const n = parseRunNumber(run?.run_id);
    const val = adrRunValScore(run);
    const model = run?.selected_model ? String(run.selected_model) : "";
    const epochs = run?.epochs ?? "";
    return `${n ? `Run ${n}` : String(run?.run_id || "")} · ${model}${val != null ? ` · val ${val.toFixed(2)}` : ""}${epochs !== "" && epochs != null ? ` · ${epochs} ep` : ""}`;
  }

  function adrNextRunNumberForCta() {
    const runCtx = getCurrentRunContext();
    return runCtx.isNextRun ? runCtx.currentNumber : runCtx.currentNumber + 1;
  }

  function adrStep7CtaLabel(draft) {
    const d = draft || adrStep7Draft();
    const nextNum = adrNextRunNumberForCta();
    const strategy = d.strategy || "from_scratch";
    if (strategy === "continue") {
      const n = parseRunNumber(d.parentRunId);
      return d.parentRunId ? `Continue ${n ? `Run ${n}` : d.parentRunId} into Run ${nextNum}` : `Continue a parent into Run ${nextNum}`;
    }
    if (strategy === "combine") {
      const method = d.combineStrategy || "distill";
      const k = Array.isArray(d.parentRunIds) ? d.parentRunIds.length : 0;
      if (method === "ensemble") return `Create ensemble as Run ${nextNum}`;
      if (method === "weight_average") return `Average weights into Run ${nextNum}`;
      return `Distill ${k} parent${k === 1 ? "" : "s"} into Run ${nextNum}`;
    }
    const runs = state.trainingRuns || [];
    return runs.length ? `Train Run ${nextNum} from scratch` : "Train & Benchmark";
  }

  function adrCombineNote(method) {
    if (method === "ensemble") return "All selected parent models stay in the derived bundle; live inference cost grows with each parent. Parents are compared on validation first.";
    if (method === "weight_average") return "Experimental soup: averaged weights need one shared architecture; Rust blocks incompatible parents before any job starts.";
    return "Teachers score train-only windows to train one student at normal live cost. Parent and baseline evidence stays on validation.";
  }

  function adrSyncStep7StrategyUi() {
    const draft = adrStep7Draft();
    const strategy = draft.strategy || "from_scratch";
    document.querySelectorAll("#wsTrainOptionsForm [data-adr-strategy]").forEach((btn) => {
      const active = btn.dataset.adrStrategy === strategy;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-pressed", String(active));
    });
    const scratchHelp = $("adrScratchHelp");
    if (scratchHelp) scratchHelp.classList.toggle("hidden", strategy !== "from_scratch");
    const contFields = $("adrContinueFields");
    if (contFields) contFields.classList.toggle("hidden", strategy !== "continue");
    const combFields = $("adrCombineFields");
    if (combFields) combFields.classList.toggle("hidden", strategy !== "combine");
    const parentSel = $("ws7ParentRun");
    if (parentSel && document.activeElement !== parentSel) {
      const wanted = draft.parentRunId || parentSel.value || "";
      if (wanted && [...parentSel.options].some((o) => o.value === wanted)) parentSel.value = wanted;
    }
    const inheritedEl = $("adrInheritedNote");
    if (inheritedEl) {
      const parent = (state.trainingRuns || []).find((r) => r.run_id === (draft.parentRunId || parentSel?.value || ""));
      inheritedEl.textContent = parent
        ? `${adrRunOptionLabel(parent)} — the child inherits its ${parent.epochs ?? "?"} epochs before the new training. Validation evidence stays with untouched people where the server requires it.`
        : "Pick a completed parent run. Incompatible choices are blocked by Rust before training starts.";
    }
    const countEl = $("adrParentCount");
    if (countEl) {
      const k = Array.isArray(draft.parentRunIds) ? draft.parentRunIds.length : 0;
      countEl.textContent = `${k} selected`;
    }
    const combSel = $("ws7CombineStrategy");
    if (combSel && document.activeElement !== combSel) combSel.value = draft.combineStrategy || "distill";
    const method = draft.combineStrategy || combSel?.value || "distill";
    const helpEl = $("adrCombinationHelp");
    if (helpEl) helpEl.textContent = strategy === "combine" ? adrCombineNote(method) : "";
    const summaryTextEl = $("adrParentSummaryText");
    if (summaryTextEl) {
      const ids = strategy === "continue"
        ? [draft.parentRunId || parentSel?.value || ""].filter(Boolean)
        : (Array.isArray(draft.parentRunIds) ? draft.parentRunIds : []);
      summaryTextEl.textContent = ids.length
        ? ids.map((id) => { const n = parseRunNumber(id); return n ? `Run ${n}` : id; }).join(" + ")
        : "Select at least one parent";
    }
    const cta = $("ws7TrainBtnLabel");
    const btn = $("ws7TrainBtn");
    if (btn) {
      const label = adrStep7CtaLabel({ ...draft, parentRunId: draft.parentRunId || parentSel?.value || "", combineStrategy: method });
      btn.dataset.baseLabel = label;
      if (cta) cta.textContent = label;
    }
  }

  function adrRunLineageBadgeHtml(run) {
    const strategy = String(run?.strategy || "from_scratch").toLowerCase();
    const parents = Array.isArray(run?.parent_run_ids) ? run.parent_run_ids.filter(Boolean) : [];
    let badge = "";
    if (strategy === "continue" || strategy === "fine_tune" || strategy === "continued_training") {
      badge = `<span class="adr-badge is-accent" title="Continued from a parent run">Continue</span>`;
    } else if (strategy === "ensemble") {
      badge = `<span class="adr-badge is-accent" title="Ensemble of parent models">Ensemble</span>`;
    } else if (strategy === "distill") {
      badge = `<span class="adr-badge is-accent" title="Distilled student from teacher parents">Distill</span>`;
    } else if (strategy === "weight_average") {
      badge = `<span class="adr-badge" title="Experimental weight-average (soup)">Soup · exp</span>`;
    }
    const fromText = parents.length
      ? ` <span class="adr-badge" title="Parent runs: ${escapeHtml(parents.join(", "))}">from ${parents.map((p) => { const n = parseRunNumber(p); return n ? `Run ${n}` : String(p); }).join(" + ")}</span>`
      : "";
    return `${badge}${fromText}`;
  }

  function adrRenderGuardrailMount() {
    const mount = $("adrGuardrailMount");
    if (!mount) return;
    const err = state.step7GuardrailError;
    if (!err) {
      mount.classList.add("hidden");
      mount.innerHTML = "";
      return;
    }
    mount.classList.remove("hidden");
    const tools = Array.isArray(err.suggested_tools) ? err.suggested_tools : [];
    const toolText = tools.map((t) => (typeof t === "string" ? t : (t.tool || JSON.stringify(t)))).filter(Boolean).join(", ");
    mount.innerHTML = `<strong>${escapeHtml(err.reason_code || "rejected")}</strong> — ${escapeHtml(err.error || "Pre-flight check rejected this run.")}${toolText ? `<br><span class="mono">Suggested: ${escapeHtml(toolText)}</span>` : ""}`;
  }

  function adrShowGuardrailError(err) {
    const data = (err && err.data && typeof err.data === "object") ? err.data : {};
    const nested = (data.error && typeof data.error === "object") ? data.error : null;
    state.step7GuardrailError = {
      error: String(nested?.error || data.error || err?.message || "Pre-flight check rejected this run."),
      reason_code: String(nested?.reason_code || data.reason_code || "rejected"),
      suggested_tools: Array.isArray(nested?.suggested_tools) ? nested.suggested_tools : (Array.isArray(data.suggested_tools) ? data.suggested_tools : []),
      details: nested?.details || data.details || null,
    };
    adrRenderGuardrailMount();
    const feedback = `${state.step7GuardrailError.reason_code}: ${state.step7GuardrailError.error}`;
    setStepFeedback("trained", `Could not start: ${feedback}`, "error");
    return state.step7GuardrailError;
  }

  function adrApplyStep7DraftToDom() {
    const draft = adrStep7Draft();
    const ep = $("wsTrainEpochs");
    if (ep && draft.epochs !== "" && draft.epochs != null && document.activeElement !== ep) ep.value = draft.epochs;
    const dev = $("wsTrainDevice");
    if (dev && draft.device && document.activeElement !== dev) dev.value = draft.device;
    const force = $("wsTrainForcePromote");
    if (force) force.checked = Boolean(draft.forcePromote);
    const ack = $("ws7AckTestReuse");
    if (ack) ack.checked = Boolean(draft.acknowledgeTestReuse);
    const rat = $("ws7Rationale");
    if (rat && draft.rationale != null && document.activeElement !== rat) rat.value = draft.rationale;
    const rat2 = $("ws7Rationale2");
    if (rat2 && draft.rationale != null && document.activeElement !== rat2) rat2.value = draft.rationale;
    const methodSel = $("ws7TrainMethod");
    if (methodSel && draft.method && document.activeElement !== methodSel) methodSel.value = draft.method;
    // Method + Config JSON are per-line drafts (ADR-038); restore them when
    // switching lines instead of showing the previously selected line's config.
    state.step7Method = draft.method || "builtin";
    state.step7MethodConfig = draft.methodConfig || "";
    state.step7MethodConfigError = "";
    const methodCfg = $("ws7MethodConfig");
    if (methodCfg && document.activeElement !== methodCfg) methodCfg.value = state.step7MethodConfig;
    const methodCfgErr = $("ws7MethodConfigError");
    if (methodCfgErr) {
      methodCfgErr.textContent = "";
      methodCfgErr.classList.add("hidden");
    }
    adrSyncStep7StrategyUi();
  }

  function syncStep7ForceNote() {
    const note = $("ws7RuleNote");
    if (!note) return;
    const force = Boolean($("wsTrainForcePromote")?.checked);
    const runs = state.trainingRuns || [];
    const liveRun = runs.find((r) => r.run_id === state.activeRunId) || runs.find((r) => r.status === "promoted") || runs[0] || null;
    const liveScore = liveRun?.metrics?.combined_score;
    const liveNum = liveRun ? (parseRunNumber(liveRun.run_id) || 1) : null;
    note.classList.toggle("is-caution", force);
    note.textContent = force
      ? "Force promote: live at any score."
      : liveScore != null
        ? `Score to beat: ≥ ${Number(liveScore).toFixed(3)} (Run ${liveNum}).`
        : "First run sets the champion.";
    const help = $("ws7ForceHelp");
    if (help) help.classList.toggle("is-caution", force);
  }

  async function loadStep7RunBenchmark(runId) {
    if (!runId) return;
    const existing = state.step7BenchByRunId[runId];
    if (existing && (existing.loading || existing.rows)) return;
    state.step7BenchByRunId[runId] = { loading: true, rows: null, selectedModel: null, error: null };
    if (getTheaterStationId() === "trained") renderStepWorkspace();
    try {
      const data = await api(`/api/runs/${encodeURIComponent(runId)}`);
      const rep = data?.benchmark_report || {};
      const rows = Array.isArray(rep.results) ? rep.results : [];
      state.step7BenchByRunId[runId] = {
        loading: false,
        rows,
        selectedModel: rep.selected_model || data?.run?.selected_model || null,
        selectedPerTag: rep.selected_per_tag || data?.run?.selected_per_tag || null,
        error: rows.length ? null : "No benchmark rows were stored for this run.",
      };
    } catch (err) {
      state.step7BenchByRunId[runId] = {
        loading: false,
        rows: null,
        selectedModel: null,
        error: err.message || "Could not load this run's benchmark report.",
      };
    }
    if (getTheaterStationId() === "trained") renderStepWorkspace();
  }

  function selectStep7BenchmarkSource(runId) {
    state.step7BenchSourceId = runId || null;
    if (runId) state.step7StageTab = "benchmark";
    renderStepWorkspace();
    if (runId) loadStep7RunBenchmark(runId);
  }

  function setStep7StageTab(tab) {
    const allowed = ["benchmark", "runs", "methods"];
    const next = allowed.includes(tab) ? tab : "benchmark";
    if (state.step7StageTab === next) return;
    state.step7StageTab = next;
    const stage = document.querySelector("#pipelineStage[data-station='trained'] .ws7-stage");
    if (!stage) return;
    stage.querySelectorAll("[data-ws7-stage-tab]").forEach((btn) => {
      const on = btn.dataset.ws7StageTab === next;
      btn.classList.toggle("active", on);
      btn.setAttribute("aria-selected", String(on));
      btn.tabIndex = on ? 0 : -1;
    });
    stage.querySelectorAll("[data-ws7-stage-panel]").forEach((panel) => {
      const on = panel.dataset.ws7StagePanel === next;
      panel.classList.toggle("hidden", !on);
    });
    const scroll = stage.querySelector(".ws7-stage-scroll");
    if (scroll) scroll.scrollTop = 0;
  }

  function syncStep7Live() {
    if (getTheaterStationId() !== "trained") return;
    const setupPanel = $("ws7SetupPanel");
    const livePanel = $("ws7LivePanel");
    if (!setupPanel || !livePanel) return;

    const runningJob = getRunningJobForStep("trained");
    setupPanel.classList.toggle("hidden", Boolean(runningJob));
    livePanel.classList.toggle("hidden", !runningJob);

    const runs = state.trainingRuns || [];
    const runCtx = getCurrentRunContext();
    const nextTrainNum = runCtx.isNextRun ? runCtx.currentNumber : runCtx.currentNumber + 1;
    const baseLabel = adrStep7CtaLabel();
    const snap = step7GateSnapshot();
    const btn = $("ws7TrainBtn");
    if (btn) {
      btn.dataset.baseLabel = baseLabel;
      btn.disabled = !snap.canTrain || Boolean(runningJob);
      btn.title = !snap.canTrain
        ? "Complete all 4 readiness gates before training"
        : "Train and compare models on locked person splits";
      const labelSpan = $("ws7TrainBtnLabel");
      if (labelSpan) {
        labelSpan.textContent = runningJob
          ? `Working… ${Math.round(Math.max(0, Math.min(1, Number(runningJob.progress) || 0)) * 100)}%`
          : baseLabel;
      }
    }
    syncStep7ForceNote();

    if (!runningJob) return;

    const job = runningJob;
    const progress = Math.max(0, Math.min(1, Number(job.progress) || 0));
    const pct = Math.round(progress * 100);
    setText($("ws7LivePct"), `${pct}%`);
    const fill = $("ws7LiveFill");
    if (fill) fill.style.transform = `scaleX(${Math.max(0.02, progress).toFixed(3)})`;

    const logs = Array.isArray(job.logs) ? job.logs : [];
    const liveGpuWarning = job.stats?.gpu_warning
      || (logs.find((l) => String(l).trim().startsWith("GPU warning:")) || "").replace(/^GPU warning:\s*/, "")
      || state.lastTrainGpuWarning || "";
    if (liveGpuWarning) state.lastTrainGpuWarning = String(liveGpuWarning);
    const liveWarnEl = $("ws7LiveGpuWarning");
    const liveWarnText = $("ws7LiveGpuWarningText");
    if (liveWarnEl) liveWarnEl.classList.toggle("hidden", !liveGpuWarning);
    if (liveWarnText && liveGpuWarning) {
      const shortLiveWarning = String(liveGpuWarning).replace(/^GPU warning:\s*/i, "").split(/\n/)[0];
      liveWarnText.textContent = shortLiveWarning;
      liveWarnText.title = String(liveGpuWarning);
    }
    const hasBench = logs.some((l) => String(l).includes("Running 3-way + MAE benchmark")) || Number(job.progress) >= 0.1;
    const hasExport = logs.some((l) => String(l).includes("Exporting ONNX shipping bundle")) || Number(job.progress) >= 0.78;
    const hasFinal = logs.some((l) => String(l).trim().startsWith("Promoting ")) || Number(job.progress) >= 0.92;
    const stageIdx = hasFinal ? 3 : hasExport ? 2 : hasBench ? 1 : 0;

    const listEl = $("ws7StageList");
    if (listEl) {
      listEl.querySelectorAll("[data-ws7-stage]").forEach((item) => {
        const i = Number(item.dataset.ws7Stage);
        const st = i < stageIdx ? "done" : i === stageIdx ? "active" : "pending";
        item.classList.toggle("is-done", st === "done");
        item.classList.toggle("is-active", st === "active");
        const node = item.querySelector(".ws7-stage-node");
        if (node && node.dataset.st !== st) {
          node.dataset.st = st;
          node.innerHTML = st === "done"
            ? WS7_CHECK_SVG
            : st === "active"
              ? `<span class="mini-spinner" aria-hidden="true"></span>`
              : String(i + 1);
        }
      });
    }

    const evalTags = new Set();
    for (const l of logs) {
      const m = /^\[(baseline_1_rust_angle_rules|supervised_tcn|jepa_sigreg|mae)([^\]]*)\]\s+phase_acc=/.exec(String(l).trim());
      if (m) evalTags.add(`${m[1]}${m[2]}`);
    }
    const doneEvals = stageIdx > 1 ? 10 : Math.min(10, evalTags.size);
    setText($("ws7LiveTitle"), `Training Run ${parseRunNumber(job.run_id) || runCtx.currentNumber} · ${adrConnectedSessionTitle()} · Line ${adrLineTitle(adrSelectedLineId())}`);
    setText($("ws7EvalCount"), `${doneEvals} / 10`);
    setText($("ws7LiveRunId"), job.run_id || "");
    setText($("ws7LiveSourceTag"), job.startedByUi ? "started here" : "agent / API");

    const consoleEl = $("ws7LiveLogs");
    if (consoleEl) {
      const text = logs.length ? logs.slice(-6).join("\n") : "Starting training job…";
      if (consoleEl.textContent !== text) {
        consoleEl.textContent = text;
        consoleEl.scrollTop = consoleEl.scrollHeight;
      }
    }

    const cancelBtn = $("ws7LiveCancelBtn");
    if (cancelBtn) {
      const canCancel = Boolean(job.startedByUi || isStepTakenOver("trained"));
      cancelBtn.classList.toggle("hidden", !canCancel);
      cancelBtn.dataset.jobId = job.job_id;
    }
  }

  function buildStep7Body(stationId) {
    const snap = step7GateSnapshot();
    const { videos, withDots, trainLabels, testLabels, trClips, vaClips, teClips, tePeople, locked, gates, gatesReadyCount, canTrain } = snap;
    const rows = state.benchmarkRows || [];
    const runs = state.trainingRuns || [];
    const budget = state.testBudget || state.pipelineStatus?.test_budget || null;
    const budgetExhausted = Boolean(budget && Number(budget.limit) > 0 && Number(budget.used) >= Number(budget.limit));
    const methods = state.methods || [];
    const methodName = state.step7Method || "builtin";
    const takeover = isStepTakenOver("trained");
    const defaultEpochs = state.settings?.default_train_epochs || 12;
    const runCtx = getCurrentRunContext();
    const nextTrainNum = runCtx.isNextRun ? runCtx.currentNumber : runCtx.currentNumber + 1;
    const step7Draft = adrStep7Draft();
    const trainBtnLabel = adrStep7CtaLabel(step7Draft);

    const liveRun = runs.find((r) => r.run_id === state.activeRunId) || runs.find((r) => r.status === "promoted") || runs[0] || null;
    const liveRunNum = liveRun ? (parseRunNumber(liveRun.run_id) || 1) : null;

    // ---------- Left dock: readiness gates (collapsible details) ----------
    const gateIconOk = `<svg viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true"><path d="m3.5 8.4 2.8 2.8L12.5 5" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
    const gateIconWarn = `<svg viewBox="0 0 16 16" width="14" height="14" fill="none" aria-hidden="true"><path d="M8 2.2 14.5 13.5H1.5L8 2.2Z" stroke="currentColor" stroke-width="1.3" stroke-linejoin="round"/><path d="M8 6.2v3.2" stroke="currentColor" stroke-width="1.4" stroke-linecap="round"/><circle cx="8" cy="11.4" r=".7" fill="currentColor"/></svg>`;

    const gatesListHtml = gates.map((g) => `
      <div class="ws7-gate-row ${g.ok ? "" : "is-fail"}">
        <span class="ws7-gate-ic">${g.ok ? gateIconOk : gateIconWarn}</span>
        <div class="ws7-gate-body">
          <strong>${escapeHtml(g.title)}</strong>
          <span>${escapeHtml(g.sub)}</span>
          ${!g.ok ? `<div class="ws7-gate-fix"><button type="button" class="btn btn-secondary btn-sm" data-ws-action="${g.action}" ${g.step ? `data-step="${g.step}"` : ""} ${g.pref ? `data-pref="${g.pref}"` : ""}>${escapeHtml(g.fixLabel)}</button></div>` : ""}
        </div>
      </div>`).join("");

    const firstFail = gates.find((g) => !g.ok) || null;

    // ---------- Left dock: labels by exercise ----------
    const byEx = state.pipelineStatus?.by_exercise || {};
    const exEntries = Object.keys(byEx)
      .map((exId) => {
        const vids = Number(byEx[exId]?.train?.videos || 0) + Number(byEx[exId]?.val?.videos || 0) + Number(byEx[exId]?.test?.videos || 0);
        const trL = step7UsableLabels(byEx, exId, "train");
        const teL = step7UsableLabels(byEx, exId, "test");
        return { exId, name: formatExercise(exId), trL, teL, vids };
      })
      .filter((e) => e.vids > 0 || e.trL > 0 || e.teL > 0)
      .sort((a, b) => (b.trL + b.teL) - (a.trL + a.teL) || a.name.localeCompare(b.name));

    const unlabeledEx = exEntries.filter((e) => e.vids > 0 && e.trL === 0);
    const shortExList = (names) => {
      if (names.length <= 2) return names.join(" & ");
      return `${names.slice(0, 2).join(", ")} +${names.length - 2} more`;
    };

    const exTableHtml = exEntries.length ? `
      <table class="ws7-ex-table">
        <thead><tr><th>Exercise</th><th class="num">Train</th><th class="num">Test</th></tr></thead>
        <tbody>
          ${exEntries.map((e) => `
            <tr>
              <td class="${e.trL === 0 ? "is-dim" : ""}">${escapeHtml(e.name)}</td>
              <td class="num ${e.trL === 0 ? "is-dim" : ""}">${e.trL}</td>
              <td class="num ${e.teL === 0 ? "is-dim" : ""}">${e.teL}</td>
            </tr>`).join("")}
        </tbody>
      </table>` : `<p class="ws7-micro">Import clips to see label coverage by exercise.</p>`;

    // ---------- Benchmark report source & budget-filtered contenders ----------
    let benchRows = rows;
    let benchSelectedModel = state.benchmarkSelectedModel || null;
    let benchLoading = false;
    let benchError = null;
    let sourceLabelText = "Live champion report";
    const srcRun = state.step7BenchSourceId ? (runs.find((r) => r.run_id === state.step7BenchSourceId) || null) : null;
    if (state.step7BenchSourceId) {
      const cache = state.step7BenchByRunId[state.step7BenchSourceId] || null;
      const srcNum = srcRun ? (parseRunNumber(srcRun.run_id) || "") : "";
      sourceLabelText = srcNum ? `Run ${srcNum} snapshot` : state.step7BenchSourceId;
      if (cache?.rows) {
        benchRows = cache.rows;
        benchSelectedModel = cache.selectedModel || benchSelectedModel;
      } else {
        benchRows = [];
        benchLoading = !cache || Boolean(cache.loading);
        benchError = cache?.error || null;
      }
    }

    const modelMeta = (id) => {
      const full = formatModelName(id);
      const shortMap = {
        baseline_1_rust_angle_rules: "Angle Rules",
        baseline_2_supervised_tcn: "TCN",
        candidate_3a_jepa_sigreg: "JEPA",
        candidate_3b_mae: "MAE",
      };
      return { full, short: shortMap[id] || full };
    };

    const normBudget = (r) => (r?.label_budget == null || !Number.isFinite(Number(r.label_budget)) ? 1 : Number(r.label_budget));
    const safeNum = (v, fallback = 0) => (v == null || !Number.isFinite(Number(v)) ? fallback : Number(v));

    const topLearnedModel = (() => {
      const learned1 = benchRows.filter((r) => normBudget(r) === 1 && r?.model !== "baseline_1_rust_angle_rules");
      learned1.sort((a, b) => step7ScoreOf(b) - step7ScoreOf(a));
      return learned1[0]?.model || null;
    })();

    const renderCandRow = (r, opts) => {
      const modelId = String(r?.model || "custom contender");
      const phase = safeNum(r?.phase_accuracy);
      const qual = safeNum(r?.quality_f1);
      const fault = safeNum(r?.fault_f1);
      const mae = safeNum(r?.rep_count_mae ?? r?.rep_mae);
      const score = step7ScoreOf(r);
      const bNum = normBudget(r);
      const isRef = Boolean(opts.isRef);
      const isSelected = !isRef && bNum === 1 && (benchSelectedModel ? modelId === benchSelectedModel : modelId === topLearnedModel);
      const isBestHere = !isRef && bNum !== 1 && opts.topId === modelId;
      const isLiveModel = !isRef && r?.label_budget != null && bNum === 1 && liveRun?.selected_model === modelId;
      const frac = Math.max(0, Math.min(1, score / 3));
      const fullName = modelMeta(modelId).full || modelId;
      return `
        <div class="ws7-cand ${isSelected ? "is-winner" : ""} ${isRef ? "is-ref" : ""}">
          <div class="ws7-cand-top">
            <div class="ws7-cand-id">
              <span class="ws7-rank">${escapeHtml(opts.rankLabel || "")}</span>
              <strong class="ws7-cand-name" title="${escapeHtml(fullName)}">${escapeHtml(fullName)}</strong>
              ${opts.budgetLabel ? `<span class="badge neutral mono">${escapeHtml(opts.budgetLabel)}</span>` : ""}
              ${isRef ? `<span class="badge neutral" title="Fixed angle rules — uses 0 training labels and is never exported as a judging model">Baseline · rules</span>` : ""}
              ${isSelected ? `<span class="badge accent" title="Highest combined score among learned models at 100% label budget">Selected</span>` : ""}
              ${isBestHere ? `<span class="badge neutral">Best here</span>` : ""}
              ${isLiveModel ? `<span class="badge ok">${isSelected ? "Live" : "Live model"}</span>` : ""}
            </div>
            <span class="ws7-cand-score">${score.toFixed(3)}</span>
          </div>
          <div class="ws7-meter" aria-hidden="true"><div class="ws7-meter-fill ${isRef ? "is-muted" : ""}" style="transform:scaleX(${frac.toFixed(4)})"></div></div>
          <div class="ws7-cand-metrics">
            <span>Phase <b>${(phase * 100).toFixed(1)}%</b></span>
            <span>Fault F1 <b>${(fault * 100).toFixed(1)}%</b></span>
            <span>Qual F1 <b>${(qual * 100).toFixed(1)}%</b></span>
            <span title="Average reps miscounted — lower is better. Not part of combined score.">Rep MAE <b>${mae.toFixed(2)}</b></span>
          </div>
        </div>`;
    };

    const renderBudgetGroup = (bNum, groupLabel) => {
      const learned = benchRows
        .filter((r) => normBudget(r) === bNum && r?.model !== "baseline_1_rust_angle_rules")
        .map((r) => ({ ...r }))
        .sort((a, b) => step7ScoreOf(b) - step7ScoreOf(a));
      const ref = benchRows.find((r) => normBudget(r) === 0 || r?.model === "baseline_1_rust_angle_rules");
      const list = ref ? [...learned, ref] : learned;
      const topId = learned[0]?.model || null;
      const rowsHtml = list.map((r, i) => renderCandRow(r, {
        bNum,
        isRef: r === ref,
        topId,
        rankLabel: r === ref ? "—" : `#${i + 1}`,
      })).join("");
      return `${groupLabel ? `<div class="ws7-group-label">${escapeHtml(groupLabel)}</div>` : ""}${rowsHtml}`;
    };

    const renderCustomBudgetGroup = (list, groupLabel) => {
      const sorted = [...list].sort((a, b) => step7ScoreOf(b) - step7ScoreOf(a));
      return `${groupLabel ? `<div class="ws7-group-label">${escapeHtml(groupLabel)}</div>` : ""}${sorted.map((r, i) => {
        const b = normBudget(r);
        const budgetLabel = b === 0 ? "Rules" : b === 1 ? "100%" : b === 0.5 ? "50%" : b === 0.25 ? "25%" : `${Math.round(b * 100)}%`;
        return renderCandRow(r, { bNum: b, rankLabel: `#${i + 1}`, budgetLabel });
      }).join("")}`;
    };

    let benchBodyHtml = "";
    if (benchLoading) {
      benchBodyHtml = `<div class="ws7-empty"><span class="mini-spinner" aria-hidden="true"></span><span>Loading run benchmark report…</span></div>`;
    } else if (benchError) {
      benchBodyHtml = `<div class="ws7-empty"><span>${escapeHtml(benchError)}</span><button type="button" class="btn btn-secondary btn-sm" data-ws-action="step7-bench-source" data-run-id="">Back to current report</button></div>`;
    } else if (benchRows.length > 0) {
      const budgets = [...new Set(benchRows.map(normBudget))];
      const standardBudgets = [1, 0.5, 0.25].filter((b) => budgets.includes(b));
      const customRows = benchRows.filter((r) => ![1, 0.5, 0.25].includes(normBudget(r)));
      if (state.step7Budget === "all") {
        const labels = {
          1: "100% labels — decides which learned model ships",
          0.5: "50% labels — half training labels (efficiency check)",
          0.25: "25% labels — quarter training labels (efficiency check)",
        };
        const groups = standardBudgets.map((b) => renderBudgetGroup(b, labels[b]));
        if (customRows.length) groups.push(renderCustomBudgetGroup(customRows, "Custom budget results"));
        benchBodyHtml = groups.join("");
      } else {
        const bNum = Number(state.step7Budget || "1");
        const matched = benchRows.filter((r) => normBudget(r) === bNum || (bNum === 1 && normBudget(r) === 0));
        benchBodyHtml = matched.length
          ? renderBudgetGroup(bNum, "")
          : renderCustomBudgetGroup(benchRows, `Benchmark results · ${benchRows.length} contender${benchRows.length === 1 ? "" : "s"}`);
      }
    } else {
      benchBodyHtml = `
        <div class="ws7-contender-intro">
          <div class="ws-contender-card">
            <span class="ws-contender-tag">Baseline 1 · Angle rules</span>
            <h4>Rust Angle Rules</h4>
            <p>Fixed joint-angle thresholds in code. Uses zero labels — the baseline any model must beat.</p>
          </div>
          <div class="ws-contender-card">
            <span class="ws-contender-tag">Baseline 2 · Supervised</span>
            <h4>Supervised TCN</h4>
            <p>Small temporal convolution network trained directly on labeled dot windows.</p>
          </div>
          <div class="ws-contender-card">
            <span class="ws-contender-tag">Self-supervised</span>
            <h4>JEPA (SIGReg) &amp; MAE</h4>
            <p>Learns from unlabeled dot windows first, then adapts with labels. Ships only if it wins.</p>
          </div>
        </div>`;
    }

    const t50 = benchRows.find((r) => r.model === "baseline_2_supervised_tcn" && Math.abs(normBudget(r) - 0.5) < 1e-6);
    const m50 = benchRows.find((r) => r.model === "candidate_3b_mae" && Math.abs(normBudget(r) - 0.5) < 1e-6);
    const efficiencyStrip = !benchLoading && !benchError && state.step7Budget === "1" && t50 && m50
      ? (() => {
          const ts = step7ScoreOf(t50);
          const ms = step7ScoreOf(m50);
          const leadText = ms >= ts
            ? `at 50% labels MAE (${ms.toFixed(3)}) leads TCN (${ts.toFixed(3)})`
            : `at 50% labels TCN (${ts.toFixed(3)}) leads MAE (${ms.toFixed(3)})`;
          return `
            <div class="ws7-eff-strip">
              <span><strong>Label efficiency:</strong> ${escapeHtml(leadText)}.</span>
              <button type="button" class="ws7-text-btn" data-ws-action="step7-budget" data-budget="0.5">Compare 50% →</button>
            </div>`;
        })()
      : "";

    // ---------- Run history ----------
    const ascRuns = [...runs].sort((a, b) => (Number(a.created_at_ms || 0) - Number(b.created_at_ms || 0)) || ((parseRunNumber(a.run_id) || 0) - (parseRunNumber(b.run_id) || 0)));
    const prevScoreMap = {};
    ascRuns.forEach((r, i) => {
      prevScoreMap[r.run_id] = i === 0 || ascRuns[i - 1].metrics?.combined_score == null ? null : r.metrics.combined_score - Number(ascRuns[i - 1].metrics.combined_score);
    });

    const lineFilter = state.step7RunLineFilter || "all";
    const filteredRuns = lineFilter === "all" ? runs : runs.filter((r) => adrRunLineId(r) === String(lineFilter));
    const displayRuns = [...filteredRuns].sort((a, b) => {
      const la = a.run_id === state.activeRunId || a.status === "promoted" ? 1 : 0;
      const lb = b.run_id === state.activeRunId || b.status === "promoted" ? 1 : 0;
      if (la !== lb) return lb - la;
      return Number(b.created_at_ms || 0) - Number(a.created_at_ms || 0);
    });

    const runCardsHtml = displayRuns.map((run) => {
      const isActive = run.run_id === state.activeRunId || run.status === "promoted";
      const runNum = parseRunNumber(run.run_id) || run.run_id;
      const score = Number(run.metrics?.combined_score ?? 0);
      const delta = prevScoreMap[run.run_id];
      const deltaHtml = delta == null
        ? `<span class="ws7-delta is-muted">baseline</span>`
        : `<span class="ws7-delta ${delta > 1e-6 ? "is-up" : delta < -1e-6 ? "is-down" : "is-muted"}">${delta >= 0 ? "+" : ""}${delta.toFixed(3)}</span>`;
      const statusLabel = isActive ? "Live" : run.status === "superseded" ? "Superseded" : "Archived";
      const busy = state.promotingRunId === run.run_id;
      const canDelete = takeover && !isActive;
      const expanded = state.step7OpenRunId === run.run_id;
      const stamp = formatRunStamp(run.created_at_ms);
      const shortStamp = stamp.split(",")[0];
      const valScore = [run.val_combined_score, run.metrics?.val_combined_score, run.last_val_metrics?.val_combined_score, run.last_val_metrics?.combined_score]
        .find((v) => v != null && Number.isFinite(Number(v)));
      const valText = valScore != null ? Number(valScore).toFixed(3) : null;
      const methodLabel = run.method || "builtin";
      return `
        <div class="ws7-run ${isActive ? "is-live" : ""}">
          <div class="ws7-run-main">
            <button type="button" class="ws7-run-toggle" data-ws-action="step7-toggle-run" data-run-id="${escapeHtml(run.run_id)}" aria-expanded="${expanded}" title="${expanded ? "Hide run details" : "Show run metrics and promotion note"}">
              <span class="ws7-run-title-line">
                <span class="ws7-run-id">${typeof runNum === "number" ? `Run ${runNum}` : escapeHtml(run.run_id)}</span>
                <span class="${isActive ? "badge ok" : "badge neutral"}">${statusLabel}</span>
                <span class="ws7-run-model">${escapeHtml(modelMeta(run.selected_model || "--").short)}</span>
                ${adrRunLineageBadgeHtml(run)}
                ${methodLabel !== "builtin" ? `<span class="badge accent mono" title="Custom training method">${escapeHtml(methodLabel)}</span>` : ""}
                ${run.test_adaptive_reuse ? `<span class="badge warn" title="Locked-test budget deliberately overridden for this run">Test reused</span>` : ""}
                ${run.external_dots_only ? `<span class="ws-research-badge" title="Trained on research-only external landmarks — cannot promote into a shipping bundle">Research only</span>` : ""}
                ${run.device ? `<span class="badge neutral mono" title="Device used for training">${escapeHtml(String(run.device))}</span>` : ""}
              </span>
              <span class="ws7-run-sub">${run.labels_used ?? 0} labels · ${run.videos_total ?? 0} clips · ${escapeHtml(shortStamp)}${valText ? ` · <span class="ws7-val-inline">val ${escapeHtml(valText)} vs test ${score.toFixed(3)}</span>` : ""}</span>
            </button>
            <div class="ws7-run-acts">
              <div class="ws7-run-score-block">
                <span class="ws7-run-score" title="Locked-test combined score">${score.toFixed(3)}</span>
                ${valText ? `<span class="ws7-val-chip mono" title="Validation combined score">val ${escapeHtml(valText)}</span>` : ""}
                ${deltaHtml}
              </div>
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="evaluate-run" data-run-id="${escapeHtml(run.run_id)}" title="Evaluate this run on the val split without spending locked-test budget">Validate on val</button>
              ${!isActive ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(run.run_id)}" ${busy ? "disabled" : ""}>${busy ? "Promoting…" : "Promote"}</button>` : ""}
              ${canDelete ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="delete-run" data-run-id="${escapeHtml(run.run_id)}">Delete</button>` : ""}
              <button type="button" class="btn btn-secondary btn-sm" data-ws-action="step7-toggle-run" data-run-id="${escapeHtml(run.run_id)}" aria-expanded="${expanded}">${expanded ? "Hide" : "Details"}</button>
            </div>
          </div>
          ${expanded ? `
            <div class="ws7-run-detail">
              <div class="ws7-kv-grid">
                <div class="ws7-kv"><span>Val / Test score</span><span class="mono">${escapeHtml(valText ?? "--")} / ${score.toFixed(3)}</span></div>
                <div class="ws7-kv"><span>Method</span><span class="mono">${escapeHtml(methodLabel)}</span></div>
                <div class="ws7-kv"><span>Device used</span><span class="mono">${escapeHtml(run.device || "—")}</span></div>
                <div class="ws7-kv"><span>Accelerator</span><span class="mono">${escapeHtml(run.accelerator?.name || run.accelerator?.kind || "—")}</span></div>
                ${run.method_sha256 ? `<div class="ws7-kv"><span>Method SHA</span><span class="mono">${escapeHtml(String(run.method_sha256).slice(0, 12))}…</span></div>` : ""}
                <div class="ws7-kv"><span>Phase acc</span><span>${((Number(run.metrics?.phase_accuracy) || 0) * 100).toFixed(1)}%</span></div>
                <div class="ws7-kv"><span>Quality F1</span><span>${((Number(run.metrics?.quality_f1) || 0) * 100).toFixed(1)}%</span></div>
                <div class="ws7-kv"><span>Fault F1</span><span>${((Number(run.metrics?.fault_f1) || 0) * 100).toFixed(1)}%</span></div>
                <div class="ws7-kv"><span>Rep MAE</span><span>${(Number(run.metrics?.rep_count_mae) || 0).toFixed(2)}</span></div>
                <div class="ws7-kv"><span>Epochs</span><span>${escapeHtml(String(run.epochs ?? "--"))}</span></div>
                <div class="ws7-kv"><span>Commit</span><span>${escapeHtml(run.git_commit || "--")}</span></div>
              </div>
              ${run.promotion_note ? `<p class="ws7-run-note">${escapeHtml(run.promotion_note)}</p>` : ""}
              <div class="ws7-run-detail-actions">
                <button type="button" class="ws7-text-btn" data-ws-action="step7-bench-source" data-run-id="${escapeHtml(run.run_id)}">View this run's 4-model benchmark above →</button>
                ${!isActive ? `<button type="button" class="btn btn-primary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(run.run_id)}" ${busy ? "disabled" : ""}>${busy ? "Promoting…" : "Promote to Testing"}</button>` : ""}
              </div>
            </div>` : ""}
        </div>`;
    }).join("");

    const tagData = state.step7BenchSourceId
      ? (state.step7BenchByRunId[state.step7BenchSourceId]?.selectedPerTag || srcRun?.selected_per_tag || null)
      : (state.benchmarkSelectedPerTag || liveRun?.selected_per_tag || null);
    const tagRows = Array.isArray(tagData)
      ? tagData
      : Object.entries(tagData && typeof tagData === "object" ? tagData : {})
          .map(([tag, m]) => ({ tag, ...(m && typeof m === "object" ? m : {}) }));
    const fmtTagPct = (v) => (v == null || !Number.isFinite(Number(v)) ? "—" : `${(Number(v) * 100).toFixed(1)}%`);
    const tagTableHtml = tagRows.length ? `
      <div class="table-wrap">
        <table class="ws7-tag-table">
          <thead><tr><th>Tag</th><th class="num">Labels</th><th class="num">Phase accuracy</th><th class="num">Quality F1</th><th class="num">Fault F1</th></tr></thead>
          <tbody>
            ${tagRows.map((t) => `
              <tr>
                <td class="mono">${escapeHtml(String(t.tag ?? "—"))}</td>
                <td class="num mono">${escapeHtml(String(t.labels ?? "—"))}</td>
                <td class="num mono">${fmtTagPct(t.phase_accuracy)}</td>
                <td class="num mono">${fmtTagPct(t.quality_f1)}</td>
                <td class="num mono">${fmtTagPct(t.fault_f1)}</td>
              </tr>`).join("")}
          </tbody>
        </table>
      </div>` : `<p class="ws7-micro">No per-tag benchmark slices recorded yet. They appear after a run with tagged test labels.</p>`;

    const methodChipList = methods.map((m) => `
      <button type="button" class="ws7-method-chip" data-ws-action="step7-preview-method" data-method-name="${escapeHtml(m.name)}" title="${escapeHtml(m.description || `Preview ${m.name} scripts`)}">
        <span class="mono">${escapeHtml(m.name)}</span>
        ${m.method_sha256 ? `<span class="ws7-method-sha mono">${escapeHtml(String(m.method_sha256).slice(0, 8))}…</span>` : ""}
      </button>`).join("");
    const methodChipsHtml = methods.length
      ? `<div class="ws7-method-chips">${methodChipList}</div>`
      : `<div class="ws7-empty-card"><strong>No custom methods saved</strong><span>Agents can save reusable train/export scripts with <code>methods_save</code>; saved methods appear here for preview.</span></div>`;

    const step7Acc = currentAccelerator();
    const step7Device = ["auto", "cpu", "cuda", "mps"].includes(state.step7Device) ? state.step7Device : "auto";
    const step7Jobs = Object.values(state.activeJobs || {}).filter((j) => j && (j.kind === "train_benchmark" || j.step_id === "trained"));
    const gpuWarningFromJob = step7Jobs.map((j) => j.stats?.gpu_warning || j.gpu_warning).find((v) => typeof v === "string" && v) || state.lastTrainGpuWarning || "";
    const step7AccFix = step7Acc && typeof step7Acc.fix === "object" && step7Acc.fix !== null && step7Acc.fix.action === "setup_python" ? step7Acc.fix : null;
    const step7AccLabel = step7Acc?.label ? String(step7Acc.label) : legacyAcceleratorLabel(state.environment || {});
    const accState = String(step7Acc?.state || "none");
    const accUsable = accState === "usable";
    const accKind = String(step7Acc?.kind || "").toLowerCase();
    const accKindLabel = accKind === "cuda" ? "CUDA" : accKind === "mps" ? "Apple GPU" : "GPU";
    const accTone = accUsable ? "ok" : accState === "detected_not_usable" ? "warn" : "neutral";
    const accFixLabel = step7AccFix?.recreate ? "Repair GPU setup" : "Fix GPU setup";
    const accShort = accUsable
      ? ""
      : accState === "detected_not_usable"
        ? `${accKindLabel}${step7Acc?.name ? ` (${step7Acc.name})` : ""} detected — ${step7AccFix ? "needs GPU-enabled PyTorch." : "PyTorch cannot use it yet."}`
        : "No training GPU detected — training will run on CPU.";
    const accTooltip = [step7Acc?.detail, step7Acc?.setup_warning, step7Acc?.selftest_error].filter(Boolean).join(" ");
    const accActions = accUsable ? "" : `
      <div class="ws7-accel-actions">
        <button type="button" class="btn btn-secondary btn-sm" data-ws-action="accelerator-recheck">Try again</button>
        ${step7AccFix ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="accelerator-fix">${escapeHtml(accFixLabel)}</button>` : ""}
      </div>`;
    const gpuWarningShort = gpuWarningFromJob ? String(gpuWarningFromJob).replace(/^GPU warning:\s*/i, "").split(/\n/)[0] : "";
    const step7AcceleratorHtml = `
      <div class="ws7-accel-card is-${accTone}" id="ws7AcceleratorWarning" role="note" title="${escapeHtml(accTooltip)}">
        <div class="ws7-accel-head">
          <span class="ws7-accel-dot ${accTone}" aria-hidden="true"></span>
          <span class="ws7-accel-label" id="ws7AccelLine">${escapeHtml(step7AccLabel)}</span>
        </div>
        ${!accUsable ? `<p class="ws7-accel-fix">${escapeHtml(accShort)}</p>${accActions}` : ""}
      </div>
      ${gpuWarningFromJob ? `
        <div class="ws7-accel-card is-warn" id="ws7GpuJobWarning" role="note">
          <div class="ws7-accel-head">
            <span class="ws7-accel-dot warn" aria-hidden="true"></span>
            <span class="ws7-accel-label">Last run used CPU</span>
          </div>
          <p class="ws7-accel-fix ws7-accel-truncate" title="${escapeHtml(gpuWarningFromJob)}">${escapeHtml(gpuWarningShort)}</p>
          <div class="ws7-accel-actions">
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="accelerator-recheck">Try again</button>
            ${step7AccFix ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="accelerator-fix">${escapeHtml(accFixLabel)}</button>` : ""}
          </div>
        </div>` : ""}`;

    const cacheSig = state.step7BenchSourceId
      ? JSON.stringify(state.step7BenchByRunId[state.step7BenchSourceId] || null)
      : "";
    const byExSig = exEntries.map((e) => `${e.exId}:${e.trL}:${e.teL}:${e.vids}`).join(",");
    const step7LinesSig = (state.experimentLines || []).map((l) => `${l.line_id}:${l.title}:${l.status}:${l.outcome || ""}`).join(",");
    const step7DraftSig = JSON.stringify(step7Draft);
    const step7GuardSig = state.step7GuardrailError ? JSON.stringify(state.step7GuardrailError) : "";
    const sig = [
      stationId, withDots, trainLabels, testLabels, trClips, teClips, locked, snap.pyReady, snap.pyIssue, takeover,
      state.activeRunId || "", state.promotingRunId || "",
      budget?.used ?? "", budget?.limit ?? "", state.step7AckTestReuse, methodName, state.step7MethodConfigError,
      methods.map((m) => `${m.name}:${m.method_sha256 || ""}:${m.description || ""}`).join(","),
      JSON.stringify(tagRows),
      state.step7Budget, state.step7BenchSourceId || "", state.step7OpenRunId || "", state.step7GuideOpen, state.step7StageTab || "benchmark", cacheSig,
      byExSig,
      rows.map((r) => `${r?.model}:${r?.label_budget}:${r?.phase_accuracy}:${r?.rep_count_mae}:${r?.quality_f1}:${r?.fault_f1}`).join(","),
      state.benchmarkSelectedModel || "",
      runs.map((r) => `${r.run_id}:${r.status}:${r.metrics?.combined_score}:${r.promotion_note || ""}:${r.method || ""}:${r.method_sha256 || ""}:${r.test_adaptive_reuse}:${r.external_dots_only}:${r.val_combined_score ?? ""}:${r.last_val_metrics?.combined_score ?? ""}:${r.device || ""}:${r.accelerator?.kind || ""}:${r.accelerator?.name || ""}:${r.strategy || ""}:${(r.parent_run_ids || []).join("+")}:${r.line_id || ""}:${r.session_id || ""}`).join(","),
      step7Device,
      adrSelectedLineId(), step7LinesSig, step7DraftSig, step7GuardSig, state.step7RunLineFilter || "all",
      step7Acc?.state || "", step7AccLabel, step7Acc?.detail || "", step7Acc?.setup_warning || "", step7Acc?.selftest || "", step7Acc?.kind || "", step7Acc?.name || "", JSON.stringify(step7AccFix || null),
      gpuWarningFromJob,
    ].join("|");

    const step7StageTab = ["benchmark", "runs", "methods"].includes(state.step7StageTab) ? state.step7StageTab : "benchmark";
    const sourceOptions = [
      `<option value="" ${!state.step7BenchSourceId ? "selected" : ""}>Live champion report</option>`,
      ...runs.map((r) => {
        const n = parseRunNumber(r.run_id);
        const isAct = r.run_id === state.activeRunId || r.status === "promoted";
        return `<option value="${escapeHtml(r.run_id)}" ${state.step7BenchSourceId === r.run_id ? "selected" : ""}>Run ${n || ""} (${escapeHtml(r.run_id)})${isAct ? " · Live" : ""}</option>`;
      }),
    ].join("");

    const microRuleText = locked
      ? `${trClips} train · ${vaClips} val · ${teClips} test clips. Same held-out test people as Run ${liveRunNum || 1}.`
      : `${trClips} train · ${vaClips} val · ${teClips} test clips. Test locks on first training start.`;

    return {
      sig,
      html: `
        <div class="ws7-split">
          <aside class="ws7-dock" aria-label="Training settings, readiness and run context">
            <div class="ws7-dock-sec" id="ws7SetupPanel">
              <form id="wsTrainOptionsForm">
                <div class="ws7-dock-title-row">
                  <h3>Run ${nextTrainNum} settings</h3>
                  <button type="button" class="ws7-text-btn" data-ws-action="open-settings" data-pref="pref-tracker">Defaults</button>
                </div>
                <div class="adr-strategy-row">
                  <span class="ws7-lbl">Starting point</span>
                  <div class="subview-switch" role="group" aria-label="Training starting point">
                    <button type="button" class="subview-btn${step7Draft.strategy === "from_scratch" ? " active" : ""}" data-adr-strategy="from_scratch" aria-pressed="${step7Draft.strategy === "from_scratch"}" title="Fresh weights (from scratch)">Fresh</button>
                    <button type="button" class="subview-btn${step7Draft.strategy === "continue" ? " active" : ""}" data-adr-strategy="continue" aria-pressed="${step7Draft.strategy === "continue"}">Continue</button>
                    <button type="button" class="subview-btn${step7Draft.strategy === "combine" ? " active" : ""}" data-adr-strategy="combine" aria-pressed="${step7Draft.strategy === "combine"}">Combine</button>
                  </div>
                </div>
                <p class="adr-strategy-help${step7Draft.strategy === "from_scratch" ? "" : " hidden"}" id="adrScratchHelp">Fresh weights · current session data · no parent.</p>
                <div class="adr-strategy-fields${step7Draft.strategy === "continue" ? "" : " hidden"}" id="adrContinueFields">
                  <label class="ws7-lbl" for="ws7ParentRun">Parent run</label>
                  <select id="ws7ParentRun" class="ws7-select">
                    ${runs.length ? runs.map((r) => `<option value="${escapeHtml(r.run_id)}"${step7Draft.parentRunId === r.run_id ? " selected" : ""}>${escapeHtml(adrRunOptionLabel(r))}</option>`).join("") : `<option value="">No runs yet — train one from scratch first</option>`}
                  </select>
                  <p class="adr-strategy-help" id="adrInheritedNote"></p>
                  <label class="ws7-lbl" for="ws7Rationale">Rationale (optional)</label>
                  <input type="text" id="ws7Rationale" placeholder="Why continue this parent?" value="${escapeHtml(step7Draft.rationale || "")}" />
                </div>
                <div class="adr-strategy-fields${step7Draft.strategy === "combine" ? "" : " hidden"}" id="adrCombineFields">
                  <span class="ws7-lbl">Parent runs <span class="adr-badge" id="adrParentCount">${(step7Draft.parentRunIds || []).length} selected</span></span>
                  <div class="adr-run-options" id="adrCombineRunOptions">
                    ${runs.length ? runs.map((r) => `
                      <label class="adr-run-option">
                        <input type="checkbox" name="ws7ParentRuns" value="${escapeHtml(r.run_id)}"${(step7Draft.parentRunIds || []).includes(r.run_id) ? " checked" : ""} />
                        <span><strong>${escapeHtml(adrRunOptionLabel(r))}</strong><small>${escapeHtml(String(r.status || ""))} · ${escapeHtml(String(r.line_id || ADR_MAIN_LINE_ID))}</small></span>
                      </label>`).join("") : `<p class="adr-strategy-help">No runs yet — train parents from scratch first.</p>`}
                  </div>
                  <label class="ws7-lbl" for="ws7CombineStrategy">Combination</label>
                  <select id="ws7CombineStrategy" class="ws7-select">
                    <option value="distill"${step7Draft.combineStrategy === "distill" ? " selected" : ""}>Distill into one new model</option>
                    <option value="ensemble"${step7Draft.combineStrategy === "ensemble" ? " selected" : ""}>Run models together as an ensemble</option>
                    <option value="weight_average"${step7Draft.combineStrategy === "weight_average" ? " selected" : ""}>Average weights · experimental</option>
                  </select>
                  <p class="adr-strategy-help" id="adrCombinationHelp"></p>
                  <label class="ws7-lbl" for="ws7Rationale2">Rationale (optional)</label>
                  <input type="text" id="ws7Rationale2" placeholder="Why combine these parents?" value="${escapeHtml(step7Draft.rationale || "")}" />
                </div>
                ${step7Draft.strategy !== "from_scratch" ? `<div class="adr-parent-summary" id="adrParentSummary"><strong>${step7Draft.strategy === "continue" ? "Continuation" : "Combination"} setup:</strong> <span id="adrParentSummaryText"></span><br><span>Parent and baseline evidence stays on validation. Only the final candidate uses one budgeted locked-test evaluation.</span></div>` : ""}
                <div class="adr-guardrail hidden" id="adrGuardrailMount" role="alert"></div>
                <label class="ws7-lbl" for="wsTrainEpochs">Training epochs</label>
                <div class="ws7-epoch-row">
                  <input type="number" id="wsTrainEpochs" min="1" max="200" step="1" value="${defaultEpochs}" />
                  <div class="ws7-presets" role="group" aria-label="Epoch presets">
                    ${[6, 12, 24].map((p) => `<button type="button" class="ws7-preset ${Number(defaultEpochs) === p ? "active" : ""}" data-ws-action="step7-epoch-preset" data-epochs="${p}">${p}</button>`).join("")}
                  </div>
                </div>
                <label class="ws7-lbl" for="wsTrainDevice">Training device</label>
                <select id="wsTrainDevice" class="ws7-select">
                  <option value="auto"${step7Device === "auto" ? " selected" : ""}>Auto (recommended)</option>
                  <option value="cpu"${step7Device === "cpu" ? " selected" : ""}>CPU only</option>
                  <option value="cuda"${step7Device === "cuda" ? " selected" : ""}>CUDA (NVIDIA GPU)</option>
                  <option value="mps"${step7Device === "mps" ? " selected" : ""}>Metal (Apple GPU)</option>
                </select>
                <label class="ws-check-label ws7-force-label" for="wsTrainForcePromote">
                  <input type="checkbox" id="wsTrainForcePromote" />
                  <span>Force promote to live Testing</span>
                </label>
                <p class="ws7-help" id="ws7ForceHelp">Replace live model even if score is lower.</p>
                <button type="button" class="btn btn-primary ws7-train-btn" id="ws7TrainBtn" data-ws-action="train-model" data-base-label="${escapeHtml(trainBtnLabel)}" ${canTrain ? "" : "disabled"}>
                  <svg viewBox="0 0 16 16" width="12" height="12" fill="currentColor" aria-hidden="true"><path d="M4.5 3.2 12.8 8l-8.3 4.8V3.2Z"/></svg>
                  <span id="ws7TrainBtnLabel">${escapeHtml(trainBtnLabel)}</span>
                </button>
                <p class="ws7-micro" id="ws7RuleNote"></p>
                ${!canTrain && firstFail ? `
                  <p class="ws7-micro is-caution">Blocked by ${4 - gatesReadyCount} unmet check(s) below.</p>` : ""}
              </form>
              <div id="ws7AcceleratorBox">${step7AcceleratorHtml}</div>
            </div>

            <div class="ws7-dock-sec">
              <div class="ws7-dock-title-row"><h3>Locked-test budget</h3><span class="ws7-muted-txt">ADR-035</span></div>
              <div class="ws7-kv-line">
                <span class="ws7-muted-txt">Test evaluations used</span>
                <span class="mono ${budgetExhausted ? "is-warn" : ""}" id="ws7TestBudgetReadout">${budget ? `${budget.used ?? 0} / ${budget.limit ?? 0}` : "— / —"}</span>
              </div>
              ${budgetExhausted ? `
                <div class="ws7-caution-box" role="note" id="ws7TestBudgetWarning">
                  <strong>Locked-test budget exhausted</strong>
                  <span>Validate on <code>val</code> to iterate without spending test evaluations, or acknowledge deliberate reuse before training again.</span>
                  <label class="ws-check-label" for="ws7AckTestReuse">
                    <input type="checkbox" id="ws7AckTestReuse" ${state.step7AckTestReuse ? "checked" : ""} />
                    <span>Acknowledge test reuse</span>
                  </label>
                </div>` : ""}
            </div>

            <details class="ws7-dock-sec ws7-method-details" id="ws7MethodDetails" ${state.step7MethodOpen ? "open" : ""}>
              <summary class="ws7-gates-summary">
                <span class="ws7-summary-left">
                  <strong>Training method</strong>
                </span>
                <span class="ws7-summary-right">
                  <span class="badge neutral mono" id="ws7MethodBadge">${escapeHtml(methodName)}</span>
                  <svg class="ws7-chev" viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
                </span>
              </summary>
              <div class="ws7-method-body">
                <label class="ws7-lbl" for="ws7TrainMethod">Method</label>
                <select id="ws7TrainMethod">
                  <option value="builtin"${methodName === "builtin" ? " selected" : ""}>builtin</option>
                  ${methods.map((m) => `<option value="${escapeHtml(m.name)}"${methodName === m.name ? " selected" : ""}>${escapeHtml(m.name)}</option>`).join("")}
                </select>
                <p class="ws7-help">Every method consumes the same canonical Rust bridge windows.</p>
                <label class="ws7-lbl" for="ws7MethodConfig">Config JSON (optional)</label>
                <textarea id="ws7MethodConfig" class="ws7-method-config mono" rows="4" spellcheck="false" placeholder="{}">${escapeHtml(state.step7MethodConfig)}</textarea>
                <p class="ws7-method-error ${state.step7MethodConfigError ? "" : "hidden"}" id="ws7MethodConfigError" role="alert">${escapeHtml(state.step7MethodConfigError)}</p>
              </div>
            </details>

            <div class="ws7-dock-sec hidden" id="ws7LivePanel" aria-live="polite">
              <div class="ws7-dock-title-row">
                <h3 id="ws7LiveTitle">Training Run</h3>
                <span class="badge working" id="ws7LiveBadge"><span class="mini-spinner" aria-hidden="true"></span><span id="ws7LivePct">0%</span></span>
              </div>
              <div class="progress-track ws7-live-track" aria-hidden="true"><div class="progress-fill" id="ws7LiveFill"></div></div>
              <div class="ws7-stage-list" id="ws7StageList">
                ${[
                  "Lock test & verify 0 leakage",
                  "Benchmark TCN, JEPA, MAE & rules",
                  "Export & verify ONNX bundle",
                  "Compare score & promote check",
                ].map((label, i) => `
                  <div class="ws7-stage-item" data-ws7-stage="${i}">
                    <span class="ws7-stage-node" data-st="pending">${i + 1}</span>
                    <span>${escapeHtml(label)}</span>
                  </div>`).join("")}
              </div>
              <div class="ws7-eval-row">
                <span class="ws7-muted-txt" title="Angle Rules once + TCN, JEPA and MAE at 100%, 50% and 25% label budgets">Evaluations logged</span>
                <span class="mono" id="ws7EvalCount">0 / 10</span>
              </div>
              <pre class="console ws7-console" id="ws7LiveLogs"></pre>
              <div class="ws7-accel-card is-warn hidden" id="ws7LiveGpuWarning" role="note">
                <div class="ws7-accel-head">
                  <span class="ws7-accel-dot warn" aria-hidden="true"></span>
                  <span class="ws7-accel-label">Training is using CPU</span>
                </div>
                <p class="ws7-accel-fix ws7-accel-truncate" id="ws7LiveGpuWarningText"></p>
                <div class="ws7-accel-actions">
                  <button type="button" class="btn btn-secondary btn-sm" data-ws-action="accelerator-recheck">Try again</button>
                </div>
              </div>
              <div class="ws7-live-foot">
                <span class="ws7-live-meta"><span class="mono" id="ws7LiveRunId"></span> <span id="ws7LiveSourceTag"></span></span>
                <div class="ws7-live-btns">
                  <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-activity" data-logs="1">Logs</button>
                  <button type="button" class="btn btn-secondary btn-sm hidden" id="ws7LiveCancelBtn" data-ws-action="cancel-job">Cancel</button>
                </div>
              </div>
            </div>

            <details class="ws7-dock-sec ws7-gates-details" ${gatesReadyCount < 4 ? "open" : ""}>
              <summary class="ws7-gates-summary">
                <span class="ws7-summary-left">
                  <span class="status-dot ${gatesReadyCount === 4 ? "ok" : "warn"}" aria-hidden="true"></span>
                  <strong>Readiness gates</strong>
                </span>
                <span class="ws7-summary-right">
                  <span class="ws7-gate-count ${gatesReadyCount === 4 ? "" : "is-warn"}">${gatesReadyCount}/4 ready</span>
                  <svg class="ws7-chev" viewBox="0 0 16 16" width="13" height="13" fill="none" aria-hidden="true"><path d="m4 6 4 4 4-4" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>
                </span>
              </summary>
              <div class="ws7-gate-list">${gatesListHtml}</div>
              <p class="ws7-micro">Checked in Rust on start — same rules as CLI &amp; MCP.</p>
            </details>

            <div class="ws7-dock-sec">
              ${liveRun ? `
                <div class="ws7-dock-title-row"><h3>Since Run ${liveRunNum}</h3><span class="ws7-muted-txt">Data delta</span></div>
                <div class="ws7-kv-line"><span class="ws7-muted-txt">Train labels</span><span class="mono">${liveRun.labels_used ?? 0} → ${trainLabels} ${trainLabels > Number(liveRun.labels_used || 0) ? `<span class="ws7-delta is-up">(+${trainLabels - Number(liveRun.labels_used || 0)})</span>` : `<span class="ws7-muted-txt">(same)</span>`}</span></div>
                <div class="ws7-kv-line"><span class="ws7-muted-txt">Clips in project</span><span class="mono">${liveRun.videos_total ?? 0} → ${videos.length}</span></div>
                <div class="ws7-kv-line"><span class="ws7-muted-txt">Test people</span><span class="mono">${tePeople} <span class="ws7-muted-txt">${locked ? "(locked)" : ""}</span></span></div>
                <p class="ws7-micro">${escapeHtml(microRuleText)}</p>
              ` : `
                <div class="ws7-dock-title-row"><h3>First training run</h3></div>
                <p class="ws7-micro is-tight">No saved runs yet. Run 1 becomes the initial champion in Testing and locks the test split for future comparisons.</p>
              `}
            </div>

            <div class="ws7-dock-sec">
              <div class="ws7-dock-title-row"><h3>Labels by exercise</h3><span class="ws7-muted-txt" title="Accepted/gold labels in Train + Test splits">${trainLabels + testLabels} labels</span></div>
              ${exTableHtml}
              ${unlabeledEx.length ? `
                <div class="ws7-caution-box" role="note">
                  <span><strong>${escapeHtml(shortExList(unlabeledEx.map((e) => e.name)))}</strong>: 0 labels</span>
                  <button type="button" class="ws7-text-btn" data-ws-action="goto-step" data-step="labels">Label in Step 6 →</button>
                </div>` : ""}
            </div>
          </aside>

          <div class="ws7-stage">
            <div class="ws7-stage-tabs">
              <div class="subview-switch" role="tablist" aria-label="Step 7 results views">
                <button type="button" id="ws7StageTabBenchmark" class="subview-btn ws7-stage-tab${step7StageTab === "benchmark" ? " active" : ""}" role="tab" aria-selected="${step7StageTab === "benchmark"}" aria-controls="ws7StagePanelBenchmark" tabindex="${step7StageTab === "benchmark" ? "0" : "-1"}" data-ws-action="step7-stage-tab" data-tab="benchmark" data-ws7-stage-tab="benchmark">Benchmark</button>
                <button type="button" id="ws7StageTabRuns" class="subview-btn ws7-stage-tab${step7StageTab === "runs" ? " active" : ""}" role="tab" aria-selected="${step7StageTab === "runs"}" aria-controls="ws7StagePanelRuns" tabindex="${step7StageTab === "runs" ? "0" : "-1"}" data-ws-action="step7-stage-tab" data-tab="runs" data-ws7-stage-tab="runs">Run history <span class="count-tag">${runs.length}</span></button>
                <button type="button" id="ws7StageTabMethods" class="subview-btn ws7-stage-tab${step7StageTab === "methods" ? " active" : ""}" role="tab" aria-selected="${step7StageTab === "methods"}" aria-controls="ws7StagePanelMethods" tabindex="${step7StageTab === "methods" ? "0" : "-1"}" data-ws-action="step7-stage-tab" data-tab="methods" data-ws7-stage-tab="methods">Methods &amp; tags</button>
              </div>
            </div>
            <div class="ws7-stage-scroll">
              <section class="ws7-stage-sec ws7-stage-panel${step7StageTab === "benchmark" ? "" : " hidden"}" id="ws7StagePanelBenchmark" role="tabpanel" aria-labelledby="ws7StageTabBenchmark" data-ws7-stage-panel="benchmark" aria-label="Benchmark comparison">
                <div class="ws7-sec-head">
                  <div class="ws7-sec-head-left">
                    <span class="ws7-source-label" title="${escapeHtml(sourceLabelText)}">${escapeHtml(sourceLabelText)}</span>
                  </div>
                  <div class="ws7-budget-wrap">
                    <span class="ws7-muted-txt">Labels</span>
                    <div class="subview-switch" role="group" aria-label="Label budget filter">
                      <button type="button" class="subview-btn ${state.step7Budget === "1" ? "active" : ""}" data-ws-action="step7-budget" data-budget="1">100%</button>
                      <button type="button" class="subview-btn ${state.step7Budget === "0.5" ? "active" : ""}" data-ws-action="step7-budget" data-budget="0.5">50%</button>
                      <button type="button" class="subview-btn ${state.step7Budget === "0.25" ? "active" : ""}" data-ws-action="step7-budget" data-budget="0.25">25%</button>
                      <button type="button" class="subview-btn ${state.step7Budget === "all" ? "active" : ""}" data-ws-action="step7-budget" data-budget="all">All</button>
                    </div>
                  </div>
                </div>
                <div class="ws7-legend-bar">
                  <span class="ws7-legend-text">Score = Phase + Quality F1 + Fault F1 (0–3) · <button type="button" class="ws7-text-btn" data-ws-action="step7-toggle-guide" aria-expanded="${state.step7GuideOpen}">${state.step7GuideOpen ? "Hide guide" : "Metric guide"}</button></span>
                  <div class="ws7-source-pick">
                    <label for="ws7BenchSource" class="ws7-muted-txt">Report</label>
                    <select id="ws7BenchSource">${sourceOptions}</select>
                  </div>
                </div>
                ${state.step7GuideOpen ? `
                  <div class="ws7-guide-box">
                    <p><strong>Combined score</strong> = Phase accuracy + Quality F1 + Fault F1 (0 to 3.00). Highest score among learned models (TCN, JEPA, MAE) at 100% label budget is exported as ONNX.</p>
                    <p><strong>Angle Rules</strong> is a fixed baseline with 0 labels and is never exported. <strong>Rep MAE</strong> is average reps miscounted (lower is better) and is not part of combined score.</p>
                    <p>Scores on the current report are evaluated on the locked test person split. <strong>Quality F1</strong> is 0% across models on this test split when no quality-label predictions match held-out labels, so Quality adds 0 to every score.</p>
                  </div>` : ""}
                ${!benchLoading && !benchError && benchRows.length > 0 ? `
                  <div class="ws7-cand-colhead">
                    <span>Contender</span>
                    <span>Combined score (0–3.00)</span>
                  </div>` : ""}
                ${benchBodyHtml}
                ${efficiencyStrip}
              </section>

              <section class="ws7-stage-sec ws7-stage-panel${step7StageTab === "runs" ? "" : " hidden"}" id="ws7StagePanelRuns" role="tabpanel" aria-labelledby="ws7StageTabRuns" data-ws7-stage-panel="runs" aria-label="Run history">
                <div class="ws7-sec-head">
                  <div class="ws7-sec-head-left">
                    <span class="ws7-muted-txt">Saved rollback snapshots</span>
                  </div>
                  <label class="adr-line-filter" for="ws7RunLineFilter">Line
                    <select id="ws7RunLineFilter">
                      <option value="all"${(state.step7RunLineFilter || "all") === "all" ? " selected" : ""}>All lines</option>
                      ${(state.experimentLines || []).map((l) => `<option value="${escapeHtml(String(l.line_id || ""))}"${(state.step7RunLineFilter || "all") === String(l.line_id || "") ? " selected" : ""}>${escapeHtml(l.title || String(l.line_id || ""))}</option>`).join("")}
                    </select>
                  </label>
                  <button type="button" class="btn btn-secondary btn-sm" data-ws-action="refresh-benchmark">Refresh</button>
                </div>
                ${runCardsHtml || `<div class="ws7-empty-runs">No training runs saved yet. Your first completed run appears here with its locked-test score and rollback snapshot.</div>`}
              </section>

              <section class="ws7-stage-sec ws7-stage-panel${step7StageTab === "methods" ? "" : " hidden"}" id="ws7StagePanelMethods" role="tabpanel" aria-labelledby="ws7StageTabMethods" data-ws7-stage-panel="methods" aria-label="Methods and tag slices">
                <div class="ws7-sec-head">
                  <div class="ws7-sec-head-left">
                    <span class="ws7-muted-txt">Read-only · saved methods and per-tag benchmark</span>
                  </div>
                </div>
                <div class="ws7-methods-grid">
                  <div class="ws7-subcard">
                    <div class="ws7-subcard-head">
                      <div>
                        <h4>Saved methods</h4>
                        <span class="ws7-muted-txt">${methods.length ? `${methods.length} custom method${methods.length === 1 ? "" : "s"}` : "No custom methods"}</span>
                      </div>
                      <span class="count-tag">${methods.length}</span>
                    </div>
                    ${methodChipsHtml}
                  </div>
                  <div class="ws7-subcard">
                    <div class="ws7-subcard-head">
                      <div>
                        <h4>Score by tag</h4>
                        <span class="ws7-muted-txt">Selected model · locked-test slices</span>
                      </div>
                      <span class="count-tag">${tagRows.length}</span>
                    </div>
                    ${tagRows.length ? tagTableHtml : `<div class="ws7-empty-card"><strong>No per-tag slices yet</strong><span>Slices appear after a run whose locked test labels carry tags.</span></div>`}
                  </div>
                </div>
              </section>
            </div>
          </div>
        </div>
      `,
      afterRender: () => {
        if (state.step7BenchSourceId && !state.step7BenchByRunId[state.step7BenchSourceId]) {
          loadStep7RunBenchmark(state.step7BenchSourceId);
        }
        adrApplyStep7DraftToDom();
        syncStep7ForceNote();
        syncStep7EpochPresets(Number($("wsTrainEpochs")?.value || 0));
        syncStep7Live();
        adrRenderGuardrailMount();
      },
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
              : `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained"${runs.length ? ` data-tab="runs"` : ""}>${runs.length ? "Open Training Runs" : "Go to Step 7 · Train"}</button>`}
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

        <div class="ws-section ws-bundle-switch-section">
          <div class="ws-bundle-switch-card">
            <div class="ws-bundle-switch-head">
              <div>
                <h3>Switch live model or roll back</h3>
                <p class="ws-section-sub">Promoting a saved run verifies its snapshot on disk, updates <code>bundle/</code>, and reloads Testing with zero downtime.</p>
              </div>
              <div class="ws-bundle-switch-actions">
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="trained" data-tab="runs">Open Run History</button>
                <button type="button" class="btn btn-secondary btn-sm" data-ws-action="open-settings" data-pref="pref-bundle">Bundle Folder Settings</button>
              </div>
            </div>
            ${rollbackRuns.length
              ? `<div class="ws-bundle-rollback-list">${rollbackRuns.map((r) => `
                  <div class="ws-bundle-rollback-row">
                    <div class="ws-bundle-rollback-main">
                      <strong class="mono">${escapeHtml(r.run_id)}</strong>
                      <span class="ws-bundle-rollback-meta">${escapeHtml(formatModelName(r.selected_model || "--"))} · score ${Number(r.metrics?.combined_score ?? 0).toFixed(3)}${r.device ? ` · ${escapeHtml(String(r.device))}` : ""}${r.accelerator?.name || r.accelerator?.kind ? ` · ${escapeHtml(r.accelerator.name || r.accelerator.kind)}` : ""}</span>
                    </div>
                    <button type="button" class="btn btn-secondary btn-sm" data-ws-action="promote-run" data-run-id="${escapeHtml(r.run_id)}" ${state.promotingRunId === r.run_id ? "disabled" : ""}>${state.promotingRunId === r.run_id ? "Switching…" : "Roll back"}</button>
                  </div>
                `).join("")}</div>`
              : `<div class="ws-bundle-empty">${runs.length === 0 ? "No training runs saved yet. Once you have multiple runs, earlier champions appear here for one-click rollback." : "Only one run exists so far — previous champions appear here for one-click rollback once you train additional runs."}</div>`}
          </div>
        </div>

        <div class="ws-section ws-bundle-contents-section">
          <div class="ws-section-head">
            <div>
              <h3>What's inside bundle/</h3>
              <p class="ws-section-sub">Self-contained files verified before the live model changes.</p>
            </div>
            <span class="badge neutral mono">3 files</span>
          </div>
          <div class="ws-bundle-files-grid">
            <div class="ws-bundle-file-card">
              <span class="ws-bundle-file-tag mono">JSON</span>
              <strong class="mono">manifest.json</strong>
              <span>Bundle version, skeleton ID &amp; joint names, bridge window settings, seeing-model SHA-256, and label summary.</span>
            </div>
            <div class="ws-bundle-file-card">
              <span class="ws-bundle-file-tag mono">ONNX</span>
              <strong class="mono">movement_encoder.onnx</strong>
              <span>The winning judging network exported to ONNX — runs on desktop or phone without Python.</span>
            </div>
            <div class="ws-bundle-file-card">
              <span class="ws-bundle-file-tag mono">ONNX</span>
              <strong class="mono">&lt;pose_model&gt;.onnx</strong>
              <span>Copy of the exact seeing-model weights so the app extracts dots with the same model training used.</span>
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
    if (step6FooterMount) {
      step6FooterMount.classList.toggle("hidden", !showStep6 || hideBodyForManualLabeler);
      if (showStep6 && !hideBodyForManualLabeler) {
        renderIntoIfChanged(step6FooterMount, `f6|${info.satisfied}|${state.bundleLoaded}`, footerNavHtml("labels", info));
      }
    }
    const keepTrainDraft = stationId === "trained";
    if (keepTrainDraft) adrSaveStep7DraftFromDom();
    const savedEpochs = keepTrainDraft ? $("wsTrainEpochs")?.value : undefined;
    const savedForce = keepTrainDraft ? $("wsTrainForcePromote")?.checked : undefined;
    const savedDevice = keepTrainDraft ? $("wsTrainDevice")?.value : undefined;
    if (keepTrainDraft && savedDevice) state.step7Device = savedDevice;
    renderIntoIfChanged(body, built.sig, fullHtml, (el) => {
      if (keepTrainDraft) {
        const epInput = $("wsTrainEpochs");
        const forceInput = $("wsTrainForcePromote");
        const devInput = $("wsTrainDevice");
        if (epInput && savedEpochs !== undefined) epInput.value = savedEpochs;
        if (forceInput && savedForce !== undefined) forceInput.checked = savedForce;
        if (devInput && savedDevice !== undefined) devInput.value = savedDevice;
      }
      if (built.afterRender) built.afterRender(el);
      if (stationId === "videos" && state.step2ImportOpen !== false) bindStep2DropZone();
    });

    if (stationId === "dots") {
      ensureDotsSummariesForVideos();
      syncDotsDynamic();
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
    setText($("wsDotsDoneKpi"), `${withDots} / ${videos.length}`);
    setText($("wsDotsRemKpi"), String(Math.max(0, videos.length - withDots)));
    if (state.clipInspector?.open && state.clipInspector.mode === "dots") {
      loadDotsPreviewForVideo($("wsDotsVideo"));
      renderDotsSummaryMount();
    }
  }

  function syncWorkspaceDynamic(stationId) {
    // Keep Step 3 summary and Step 8 report synced with live data.
    if (stationId === "dots") {
      syncDotsDynamic();
      renderDotsSummaryMount();
    }
    if (stationId === "bundle") renderBundleReportMount();
    if (stationId === "trained") syncStep7Live();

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
    renderTrainingWorkspace();
  }

  // Auto-collapsing sticky control section for Steps 4 & 5
  const STICKY_CONTROL_COLLAPSE_AT = 36;
  const STICKY_CONTROL_EXPAND_AT = 6;
  const STICKY_CONTROL_MANUAL_SCROLL_TOLERANCE = 100;
  let stickyOverviewResizeObserver = null;
  let stickyOffsetObservedEls = [];

  function computeAutoCollapsed(currentCollapsed, manual, y) {
    if (y <= STICKY_CONTROL_EXPAND_AT) return { collapsed: false, manual: null };
    if (manual && Math.abs(y - manual.scrollY) <= STICKY_CONTROL_MANUAL_SCROLL_TOLERANCE) {
      return { collapsed: Boolean(manual.collapsed), manual };
    }
    if (y >= STICKY_CONTROL_COLLAPSE_AT) return { collapsed: true, manual: null };
    return { collapsed: Boolean(currentCollapsed), manual: null };
  }

  function applyStickyControlState(ctrl, sc) {
    const setCollapsed = (collapsed) => {
      ctrl.classList.toggle("is-collapsed", collapsed);
      const btn = ctrl.querySelector('[data-ws-action="toggle-sticky-controls"]');
      const label = btn?.querySelector(".ws-sticky-collapse-label");
      if (btn) btn.setAttribute("aria-expanded", String(!collapsed));
      if (label) label.textContent = collapsed ? "Expand" : "Collapse";
    };

    if (window.innerWidth < 960) {
      state.stickyControlsManual = null;
      setCollapsed(false);
      return;
    }
    const next = computeAutoCollapsed(ctrl.classList.contains("is-collapsed"), state.stickyControlsManual, sc.scrollTop || 0);
    state.stickyControlsManual = next.manual;
    setCollapsed(next.collapsed);
  }

  function applySplitOverviewState(ov, sc) {
    if (window.innerWidth < 960) {
      state.splitOverviewManual = null;
      ov.classList.remove("is-collapsed");
      ov.title = "";
      return;
    }
    const next = computeAutoCollapsed(ov.classList.contains("is-collapsed"), state.splitOverviewManual, sc.scrollTop || 0);
    state.splitOverviewManual = next.manual;
    ov.classList.toggle("is-collapsed", next.collapsed);
    ov.title = next.collapsed
      ? "Click to expand Dataset split allocation"
      : "Click anywhere here to collapse to the color bar";
    const track = ov.querySelector(".ws-split-track");
    if (track) {
      if (!track.dataset.baseTitle) track.dataset.baseTitle = track.getAttribute("title") || "";
      track.title = `${track.dataset.baseTitle} · ${next.collapsed ? "Click to expand" : "Click to collapse"}`;
    }
  }

  function refreshStickyWorkspaceState() {
    const sc = $("stepWorkspaceScroll");
    const body = $("theaterBody");
    if (!sc || !body) return;
    const ctrl = body.querySelector(".ws-sticky-controls");
    if (ctrl) applyStickyControlState(ctrl, sc);
    if (getTheaterStationId() === "splits") {
      const ov = body.querySelector(".ws-split-visual");
      if (ov) applySplitOverviewState(ov, sc);
    }
  }

  function updateStickySectionOffsets(stage, body, station) {
    if (!stage || !body) return { overview: null, tableBar: null };
    const overview = station === "splits"
      ? body.querySelector(".ws-split-visual")
      : (station === "reps" || station === "videos" || station === "dots")
        ? body.querySelector(".ws-kpi-band")
        : null;
    const ctrl = body.querySelector(".ws-sticky-controls");
    const tableBar = (station === "videos" || station === "dots" || station === "splits")
      ? body.querySelector(".ws-table-sticky-head")
      : null;
    // Use fractional layout heights and overlap stacked sticky bars by 1px so browser
    // device-pixel rounding can never leave a hairline gap where scrolling rows peek through.
    const pxHeight = (el) => (el ? el.getBoundingClientRect().height : 0);
    const overviewH = pxHeight(overview);
    const ctrlH = station === "splits" ? pxHeight(ctrl) : 0;
    const tableBarH = pxHeight(tableBar);
    const overlap = 1;
    const overviewTop = overviewH > 0 ? Math.max(0, overviewH - overlap) : 0;
    const tableBarTop = overviewH + ctrlH > 0 ? Math.max(0, overviewH + ctrlH - overlap) : 0;
    const theadTop = overviewH + ctrlH + tableBarH > 0 ? Math.max(0, overviewH + ctrlH + tableBarH - overlap) : 0;
    stage.style.setProperty("--step-overview-h", `${overviewTop}px`);
    stage.style.setProperty("--step-table-bar-top", `${tableBarTop}px`);
    stage.style.setProperty("--step-thead-top", `${theadTop}px`);
    return { overview, ctrl, tableBar };
  }

  function syncStickyControls() {
    const stage = $("pipelineStage");
    const sc = $("stepWorkspaceScroll");
    const body = $("theaterBody");
    if (!stage || !sc || !body) return;

    const station = getTheaterStationId();
    const ctrl = body.querySelector(".ws-sticky-controls");
    const { overview, tableBar } = updateStickySectionOffsets(stage, body, station);

    if (typeof ResizeObserver !== "undefined") {
      if (!stickyOverviewResizeObserver) {
        stickyOverviewResizeObserver = new ResizeObserver(() => {
          const curStage = $("pipelineStage");
          const curScroll = $("stepWorkspaceScroll");
          const curBody = $("theaterBody");
          if (!curStage || !curScroll || !curBody) return;
          updateStickySectionOffsets(curStage, curBody, getTheaterStationId());
          refreshStickyWorkspaceState();
        });
      }
      const nextObs = [overview, ctrl, tableBar].filter(Boolean);
      const unchanged = nextObs.length === stickyOffsetObservedEls.length
        && nextObs.every((el, i) => el === stickyOffsetObservedEls[i]);
      if (!unchanged) {
        stickyOffsetObservedEls.forEach((el) => stickyOverviewResizeObserver.unobserve(el));
        stickyOffsetObservedEls = nextObs;
        nextObs.forEach((el) => stickyOverviewResizeObserver.observe(el));
      }
    }

    if (!ctrl) state.stickyControlsManual = null;
    if (station !== "splits") state.splitOverviewManual = null;
    refreshStickyWorkspaceState();
  }

  function renderStepWorkspace() {
    const body = $("theaterBody");
    const titleEl = $("outputNodeTitle");
    const actionsEl = $("theaterActions");
    if (!body || !titleEl || !actionsEl) return;

    const stationId = getTheaterStationId();
    const stageEl = $("pipelineStage");
    const prevStation = stageEl?.dataset.station || null;
    if (stageEl) stageEl.dataset.station = stationId;
    if (prevStation && prevStation !== stationId) {
      state.stickyControlsManual = null;
      state.splitOverviewManual = null;
      const sc = $("stepWorkspaceScroll");
      if (sc) sc.scrollTop = 0;
      if (stationId !== "labels" && state.labelPlaying) stopLabelPlayback();
    }

    const info = computeStepStatus(stationId);
    const meta = getStepMeta(stationId);
    const stepNum = Math.max(1, STEP_ORDER.indexOf(stationId) + 1);
    const runCtx = getCurrentRunContext();

    setText($("stageStepKicker"), `RUN ${runCtx.currentNumber} · STEP ${stepNum} OF ${STEP_ORDER.length} · ${groupLabelForStep(stationId).toUpperCase()}`);
    setText(titleEl, meta.title);
    setText($("stageStepSub"), meta.purpose);
    const stepSubEl = $("stageStepSub");
    if (stepSubEl) stepSubEl.title = String(meta.purpose || "");
    setText($("wsStepStatusText"), info.statusText);
    const wsStatusEl = $("wsStepStatusText");
    if (wsStatusEl) wsStatusEl.title = String(info.statusText || "");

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
      const dotCls = info.isWorking ? "warn" : info.isError ? "error" : info.runState === "done" ? "ok" : "";
      statusDot.classList.toggle("hidden", !dotCls);
      if (dotCls) statusDot.className = `status-dot ${dotCls}`;
    }

    const jumpWrap = $("wsPrereqJump");
    if (jumpWrap) {
      const prereqId = info.prereqStepId && !info.satisfied && stationId !== "bundle" ? info.prereqStepId : "";
      if (jumpWrap.dataset.sig !== prereqId) {
        jumpWrap.dataset.sig = prereqId;
        jumpWrap.innerHTML = prereqId
          ? `<button type="button" class="btn btn-secondary btn-sm" data-ws-action="goto-step" data-step="${prereqId}">Go to Step ${STEP_ORDER.indexOf(prereqId) + 1} · ${escapeHtml(SPINE_SHORT_TITLES[prereqId])} →</button>`
          : "";
      }
    }

    adrSyncLineButtons();
    const adrStepLineWrap = $("adrLineWrapStep");
    if (adrStepLineWrap) adrStepLineWrap.classList.toggle("hidden", stationId !== "trained");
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
    syncStickyControls();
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
    selectPipelineStep("videos", { followLive: false });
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
        if (target === "trained" && el.dataset.tab === "runs") {
          state.step7StageTab = "runs";
        }
        if (target) selectPipelineStep(target, { followLive: false });
        break;
      }
      case "toggle-takeover": {
        if (el.closest("#stepTakeoverDrawer")) {
          setStepTakeover(stationId, false);
          setStepTakeoverDrawerOpen(false);
        } else if (isStepTakenOver(stationId)) {
          setStepTakeoverDrawerOpen(true);
        } else {
          setStepTakeover(stationId, true);
          setStepTakeoverDrawerOpen(true);
        }
        break;
      }
      case "toggle-sticky-controls": {
        const sc = $("stepWorkspaceScroll");
        const ctrl = $("theaterBody")?.querySelector(".ws-sticky-controls");
        if (sc && ctrl) {
          const collapsed = !ctrl.classList.contains("is-collapsed");
          state.stickyControlsManual = { collapsed, scrollY: sc.scrollTop || 0 };
          applyStickyControlState(ctrl, sc);
        }
        break;
      }
      case "enable-takeover-focus": {
        setStepTakeover(stationId, true);
        setStepTakeoverDrawerOpen(true);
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
        setAgentHandoffDrawerOpen(!state.agentHandoffOpen);
        renderTheater();
        break;
      }
      case "copy-handoff-prompt": {
        await copyTextToClipboard(adrWithHandoffContext(getStepMeta(stationId).prompt, stationId), "Agent prompt copied — paste it into your AI chat.");
        break;
      }
      case "copy-step-prompt":
      case "copy-label-prompt": {
        await copyTextToClipboard(adrWithHandoffContext(getStepMeta(stationId === "labels" ? "labels" : stationId).prompt, stationId), "Agent labeling prompt copied.");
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
        state.step2ImportMode = ["upload", "path", "manifest"].includes(el.dataset.mode) ? el.dataset.mode : "upload";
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
      case "import-dots-json": {
        $("step3DotsImportInput")?.click();
        break;
      }
      case "import-gold-json": {
        if (!isStepTakenOver("labels")) setStepTakeover("labels", true);
        $("step6GoldImportInput")?.click();
        break;
      }
      case "extract-mismatches": {
        try {
          await triggerExtractDots(null, { reextractMismatched: true });
        } catch (err) {
          setStepFeedback("dots", `Could not re-extract SHA mismatches: ${err.message}`, "error");
          showToast(err.message, "error");
        }
        break;
      }
      case "label-tag-add": {
        const labelId = el.dataset.labelId || "";
        const tags = parseTagList($("wsLabelTagInput")?.value);
        if (!labelId || tags.length === 0) {
          const errEl = $("wsLabelTagError");
          if (errEl) {
            errEl.textContent = "Enter at least one tag to add (letters, digits, _, ., -, :).";
            errEl.classList.remove("hidden");
          }
          break;
        }
        await mutateLabelTags(labelId, { add: tags });
        break;
      }
      case "label-tag-remove": {
        const labelId = el.dataset.labelId || "";
        const tag = String(el.dataset.tag || "").trim().toLowerCase();
        if (labelId && tag) await mutateLabelTags(labelId, { remove: [tag] });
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
      case "compute-signals": {
        await runSignalCompute();
        break;
      }
      case "open-exercise-profile": {
        await openExerciseProfileModal(el.dataset.exerciseId || "");
        break;
      }
      case "open-rep": {
        const rid = el.dataset.repId;
        if (!rid) break;
        state.theaterRepId = rid;
        state.selectedRepKey = `rep:${rid}`;
        state.labelStatusFilter = "all";
        state.labelFollowLive = false;
        selectPipelineStep("labels", { followLive: false });
        break;
      }
      case "review-disputed": {
        state.labelStatusFilter = "disputed";
        state.labelFollowLive = false;
        state.selectedRepKey = null;
        selectPipelineStep("labels", { followLive: false });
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
        selectPipelineStep("labels", { followLive: false });
        syncStep6ManualView();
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
        const common = adrStep7TrainCommon();
        if (!common) break;
        const draft = adrStep7Draft();
        const strategy = common.strategy;
        if (strategy === "combine") {
          await triggerCombineRuns({
            ...common,
            strategy: draft.combineStrategy || "distill",
            parentRunIds: draft.parentRunIds || [],
          });
        } else if (strategy === "continue") {
          await triggerTrainModel({
            ...common,
            strategy: "continue",
            parentRunId: draft.parentRunId || $("ws7ParentRun")?.value || "",
            parentRunIds: draft.parentRunId ? [draft.parentRunId] : [],
          });
        } else {
          await triggerTrainModel({ ...common, strategy: "from_scratch" });
        }
        break;
      }
      case "accelerator-recheck": {
        try {
          const acc = await recheckAccelerator();
          showToast(acc?.label || "Accelerator re-checked", "ok");
        } catch (err) {
          showToast(`Accelerator check failed: ${err.message}`, "error");
        } finally {
          forceStep7Render();
        }
        break;
      }
      case "accelerator-fix": {
        const fix = currentAccelerator()?.fix && typeof currentAccelerator().fix === "object" ? currentAccelerator().fix : null;
        if (fix && fix.action === "setup_python") {
          await runPythonSetup({
            cuda: fix.cuda || "cuda",
            cuda_channel: fix.cuda_channel || "auto",
            recreate: Boolean(fix.recreate),
            allow_downgrade: Boolean(fix.allow_downgrade),
          });
        }
        forceStep7Render();
        break;
      }
      case "evaluate-run": {
        await triggerEvaluateRun(el.dataset.runId || "");
        break;
      }
      case "step7-preview-method": {
        await openMethodPreview(el.dataset.methodName || "");
        break;
      }
      case "refresh-benchmark": {
        state.step7BenchByRunId = {};
        await Promise.all([refreshBenchmark(), refreshRuns(), refreshMethods()]);
        renderStepWorkspace();
        showToast("Benchmark scores, methods and run history refreshed.", "ok");
        break;
      }
      case "step7-stage-tab": {
        setStep7StageTab(el.dataset.tab || "benchmark");
        break;
      }
      case "step7-budget": {
        const b = el.dataset.budget || "1";
        if (["1", "0.5", "0.25", "all"].includes(b)) {
          state.step7Budget = b;
          renderStepWorkspace();
        }
        break;
      }
      case "step7-epoch-preset": {
        const ep = Number(el.dataset.epochs) || 12;
        const input = $("wsTrainEpochs");
        if (input) input.value = String(ep);
        syncStep7EpochPresets(ep);
        break;
      }
      case "step7-bench-source": {
        selectStep7BenchmarkSource(el.dataset.runId || null);
        break;
      }
      case "step7-toggle-run": {
        const rid = el.dataset.runId || null;
        state.step7OpenRunId = state.step7OpenRunId === rid ? null : rid;
        renderStepWorkspace();
        break;
      }
      case "step7-toggle-guide": {
        state.step7GuideOpen = !state.step7GuideOpen;
        renderStepWorkspace();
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
            delete state.step7BenchByRunId[rid];
            if (state.step7BenchSourceId === rid) state.step7BenchSourceId = null;
            if (state.step7OpenRunId === rid) state.step7OpenRunId = null;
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
      case "inspect-video": {
        const vid = el.dataset.videoId;
        if (vid) openClipInspector(vid, "video");
        break;
      }
      case "inspect-dots": {
        const vid = el.dataset.videoId;
        if (vid) openClipInspector(vid, "dots");
        break;
      }
      case "dots-jump-best":
      case "dots-jump-worst": {
        const vid = $("wsDotsVideo");
        const table = state.dotsPreview.videoId === state.selectedDotsVideoId ? state.dotsPreview.table : null;
        if (!vid || !table || !Array.isArray(table.frames) || !table.frames.length) break;
        const { bestIdx, worstIdx } = findBestAndWorstDotFrames(table.frames);
        const targetIdx = action === "dots-jump-best" ? bestIdx : worstIdx;
        const targetMs = Number(table.frames[targetIdx]?.timestamp_ms || 0);
        state.autoSeekedForVideoId = state.selectedDotsVideoId;
        vid.currentTime = targetMs / 1000;
        break;
      }
      case "adr-toggle-new-session": {
        state.adrNewSessionOpen = !state.adrNewSessionOpen;
        adrRenderSessionPopover();
        break;
      }
      case "adr-toggle-new-line": {
        state.adrNewLineOpen = !state.adrNewLineOpen;
        const popId = state.linePopoverOpen === "line-overview" ? "adrLinePopoverOverview" : "adrLinePopoverStep";
        adrRenderLinePopover(popId);
        break;
      }
      case "adr-manage-line": {
        const lid = el.dataset.adrManageLine || adrSelectedLineId();
        state.adrLineManageId = lid;
        adrClosePopovers();
        adrSetLineDrawerOpen(true, lid);
        break;
      }
      case "adr-copy-line-handoff": {
        await adrCopyLineHandoff(el.dataset.adrCopyLineHandoff || adrSelectedLineId());
        break;
      }
      case "adr-line-archive": {
        const lid = el.dataset.adrLineArchive || "";
        if (lid) {
          try { await adrPatchLine(lid, { status: "archived" }); showToast("Experiment line archived.", "ok"); }
          catch (err) { showToast(`Could not archive line: ${err.message}`, "error"); }
        }
        break;
      }
      case "adr-line-restore": {
        const lid = el.dataset.adrLineRestore || "";
        if (lid) {
          try { await adrPatchLine(lid, { status: "active" }); showToast("Experiment line restored.", "ok"); }
          catch (err) { showToast(`Could not restore line: ${err.message}`, "error"); }
        }
        break;
      }
      case "adr-line-delete": {
        const lid = el.dataset.adrLineDelete || "";
        if (!lid) break;
        confirmTwoStep(`adr-line-delete:${lid}`, el, "Confirm delete?", async () => {
          try { await adrDeleteLine(lid); showToast("Experiment line deleted.", "ok"); }
          catch (err) { showToast(`Could not delete line: ${err.message}`, "error"); }
        });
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
    if (id === "wsIntervalInspectForm") {
      await runIntervalInspect();
      return;
    }
    if (id === "wsTrainOptionsForm") {
      const common = adrStep7TrainCommon();
      if (!common) return;
      const draft = adrStep7Draft();
      if (common.strategy === "combine") {
        await triggerCombineRuns({ ...common, strategy: draft.combineStrategy || "distill", parentRunIds: draft.parentRunIds || [] });
      } else if (common.strategy === "continue") {
        await triggerTrainModel({ ...common, strategy: "continue", parentRunId: draft.parentRunId || $("ws7ParentRun")?.value || "", parentRunIds: draft.parentRunId ? [draft.parentRunId] : [] });
      } else {
        await triggerTrainModel({ ...common, strategy: "from_scratch" });
      }
      return;
    }
    if (id === "adrNewSessionForm") {
      const title = $("adrNewSessionTitle")?.value.trim() || "";
      if (!title) { showToast("Enter a title for the new Training session.", "error"); return; }
      try { await adrCreateSession(title); } catch (err) { showToast(`Could not create session: ${err.message}`, "error"); }
      return;
    }
    if (form.dataset.adrSessionRenameForm) {
      const sid = form.dataset.adrSessionRenameForm;
      const title = $("adrSessionRenameTitle")?.value.trim() || "";
      if (!title) return;
      try {
        await adrPatchSession(sid, { title });
        state.adrSessionRenameId = null;
        adrRenderSessionPopover();
        adrRenderSessionButton();
        showToast("Training session renamed.", "ok");
      } catch (err) { showToast(`Could not rename session: ${err.message}`, "error"); }
      return;
    }
    if (id === "adrNewLineForm") {
      const baseRunIds = [...form.querySelectorAll("input[name='adrNewLineBase']:checked")].map((el) => el.value);
      const draft = {
        title: $("adrNewLineTitle")?.value.trim() || "",
        goal: $("adrNewLineGoal")?.value.trim() || "",
        baseRunIds,
        dataMode: $("adrNewLineDataMode")?.value === "pinned" ? "pinned" : "follow_session",
        rationale: $("adrNewLineRationale")?.value.trim() || "",
      };
      if (!draft.title) { showToast("Enter a title for the new experiment line.", "error"); $("adrNewLineTitle")?.focus(); return; }
      state.adrNewLineDraft = draft;
      try { await adrCreateLine(draft); } catch (err) { showToast(`Could not create line: ${err.message}`, "error"); }
      return;
    }
    if (id === "adrLineEditForm") {
      const lid = state.lineDrawerLineId || adrSelectedLineId();
      const outcomeVal = $("adrLineOutcome")?.value || "";
      const patch = {
        goal: $("adrLineGoal")?.value || "",
        status: $("adrLineStatus")?.value || "active",
        working_brief: $("adrLineBriefSummary")?.value || "",
        next_action: $("adrLineBriefNext")?.value || "",
        ...(outcomeVal ? { outcome: outcomeVal } : { clear_outcome: true }),
      };
      try {
        await adrPatchLine(lid, patch);
        showToast("Experiment line saved.", "ok");
      } catch (err) { showToast(`Could not save line: ${err.message}`, "error"); }
      return;
    }
    if (id === "adrLineDecisionForm") {
      const lid = state.lineDrawerLineId || adrSelectedLineId();
      const rationale = $("adrLineDecisionRationale")?.value.trim() || "";
      if (!rationale) return;
      try {
        await adrAppendDecision(lid, rationale);
        showToast("Decision recorded.", "ok");
      } catch (err) { showToast(`Could not record decision: ${err.message}`, "error"); }
      return;
    }
    if (id === "wsDatasetManifestForm") {
      if (state.importSubmitting) return;
      const manifestPath = $("wsImpManifestPath")?.value.trim() || "";
      if (!manifestPath) {
        setStepFeedback("videos", "Enter a dataset manifest path before importing.", "error");
        $("wsImpManifestPath")?.focus();
        return;
      }
      state.importSubmitting = true;
      const btn = $("wsImportSubmitBtn");
      if (btn) {
        btn.disabled = true;
        btn.textContent = "Importing…";
      }
      try {
        const body = {
          manifest_path: manifestPath,
          skip_missing: Boolean($("wsImpSkipMissing")?.checked),
        };
        const res = await api("/api/datasets/import", { method: "POST", body: JSON.stringify(body) });
        state.step2ImportOpen = false;
        const count = res?.imported?.length ?? res?.videos?.length ?? res?.count ?? null;
        setStepFeedback("videos", `Dataset manifest imported${count != null ? ` (${count} clip${count === 1 ? "" : "s"})` : ""}.`, "ok");
        await refreshIndex();
        fetchPipelineStatus();
        fetchAgentLog();
      } catch (err) {
        setStepFeedback("videos", `Could not import manifest: ${err.message}`, "error");
      } finally {
        state.importSubmitting = false;
        if (btn && document.body.contains(btn)) {
          btn.disabled = false;
          btn.textContent = "Import Dataset Manifest";
        }
      }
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
      const remap = parseModelRemapping($("reg_ws_joint_map")?.value, $("reg_ws_kp_count")?.value);
      if (remap.error) {
        setStepFeedback("seeing_model", remap.error, "error");
        return;
      }
      try {
        await api("/api/models/register", {
          method: "POST",
          body: JSON.stringify({ model_id, name, local_path, skeleton_id, licence, commercial_ok, ...remap.fields }),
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
        const tags = parseTagList($("wsAlTags")?.value);
        if (tags.length) body.tags = tags;
        const baseUrl = String($("wsAlBaseUrl")?.value || "").trim();
        if (baseUrl) body.base_url = baseUrl;
        const maxRetries = $("wsAlMaxRetries")?.value;
        if (maxRetries !== "" && maxRetries != null) body.max_retries = Math.max(0, Math.round(Number(maxRetries)));
        const delayMs = $("wsAlDelayMs")?.value;
        if (delayMs !== "" && delayMs != null) body.delay_ms = Math.max(0, Math.round(Number(delayMs)));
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
  let stickyControlScrollRaf = 0;
  function setupWorkspaceDelegation() {
    if (workspaceDelegationBound) return;
    const root = $("panel-training");
    if (!root) return;
    workspaceDelegationBound = true;

    const wsScroll = $("stepWorkspaceScroll");
    if (wsScroll) {
      wsScroll.addEventListener("scroll", () => {
        if (stickyControlScrollRaf) return;
        stickyControlScrollRaf = requestAnimationFrame(() => {
          stickyControlScrollRaf = 0;
          refreshStickyWorkspaceState();
        });
      }, { passive: true });
    }
    window.addEventListener("resize", () => {
      if (state.activeTab === "training" && state.trainingSubTab === "step") syncStickyControls();
    });

    root.addEventListener("click", (e) => {
      const splitVisual = e.target.closest(".ws-split-visual");
      if (splitVisual && root.contains(splitVisual) && getTheaterStationId() === "splits" && window.innerWidth >= 960) {
        const sc = $("stepWorkspaceScroll");
        if (sc) {
          e.preventDefault();
          const collapsed = !splitVisual.classList.contains("is-collapsed");
          state.splitOverviewManual = { collapsed, scrollY: sc.scrollTop || 0 };
          applySplitOverviewState(splitVisual, sc);
          return;
        }
      }
      if (e.target.closest("#trBackOverviewBtn")) {
        e.preventDefault();
        setTrainingSubTab("overview");
        return;
      }
      if (e.target.closest("#trPrevStepBtn")) {
        e.preventDefault();
        const curIdx = STEP_ORDER.indexOf(getTheaterStationId());
        if (curIdx > 0) selectPipelineStep(STEP_ORDER[curIdx - 1], { followLive: false });
        return;
      }
      if (e.target.closest("#trNextStepBtn")) {
        e.preventDefault();
        const curIdx = STEP_ORDER.indexOf(getTheaterStationId());
        if (curIdx >= 0 && curIdx < STEP_ORDER.length - 1) selectPipelineStep(STEP_ORDER[curIdx + 1], { followLive: false });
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
        copyTextToClipboard($("trPromptText")?.textContent || adrWithHandoffContext(buildFullPipelinePrompt(), "pipeline"), "Agent prompt copied — paste it into your AI chat.");
        return;
      }
      // ADR-038 popovers/drawer (Training panel): intercept before generic ws-action handling.
      const adrToggle = e.target.closest("[data-adr-pop-toggle]");
      if (adrToggle && root.contains(adrToggle)) {
        e.preventDefault();
        adrSaveStep7DraftFromDom();
        adrTogglePopover(adrToggle.dataset.adrPopToggle);
        return;
      }
      const adrSessionSelect = e.target.closest("[data-adr-session-select]");
      if (adrSessionSelect && root.contains(adrSessionSelect)) {
        e.preventDefault();
        showToast("This browser stays connected to the current session. Open another session via `motions sessions open <id>` (see the create result / session context) — switching never interrupts active jobs.", "info");
        return;
      }
      const adrSessionRename = e.target.closest("[data-adr-session-rename]");
      if (adrSessionRename && root.contains(adrSessionRename)) {
        e.preventDefault();
        state.adrSessionRenameId = state.adrSessionRenameId === adrSessionRename.dataset.adrSessionRename ? null : adrSessionRename.dataset.adrSessionRename;
        adrRenderSessionPopover();
        return;
      }
      const adrSessionArchive = e.target.closest("[data-adr-session-archive]");
      if (adrSessionArchive && root.contains(adrSessionArchive)) {
        e.preventDefault();
        const sid2 = adrSessionArchive.dataset.adrSessionArchive;
        const st2 = adrSessionArchive.dataset.adrSessionStatus || "archived";
        adrPatchSession(sid2, { status: st2 }).then(() => showToast(st2 === "archived" ? "Training session archived." : "Training session restored.", "ok")).catch((err) => showToast(`Could not update session: ${err.message}`, "error"));
        return;
      }
      const adrPurgeAction = e.target.closest("[data-adr-purge-action]");
      if (adrPurgeAction && root.contains(adrPurgeAction)) {
        e.preventDefault();
        e.stopPropagation();
        adrHandlePurgeActionEl(adrPurgeAction);
        return;
      }
      const adrGcAction = e.target.closest("[data-adr-gc-action]");
      if (adrGcAction && root.contains(adrGcAction)) {
        e.preventDefault();
        e.stopPropagation();
        adrHandleGcActionEl(adrGcAction);
        return;
      }
      const adrToggleNewSession = e.target.closest("[data-adr-toggle-new-session]");
      if (adrToggleNewSession) { e.preventDefault(); state.adrNewSessionOpen = !state.adrNewSessionOpen; adrRenderSessionPopover(); return; }
      const adrToggleNewLine = e.target.closest("[data-adr-toggle-new-line]");
      if (adrToggleNewLine) { e.preventDefault(); state.adrNewLineOpen = !state.adrNewLineOpen; adrRenderLinePopover(state.linePopoverOpen === "line-overview" ? "adrLinePopoverOverview" : "adrLinePopoverStep"); return; }
      const adrManageLine = e.target.closest("[data-adr-manage-line]");
      if (adrManageLine && root.contains(adrManageLine)) {
        e.preventDefault();
        const lid3 = adrManageLine.dataset.adrManageLine || adrSelectedLineId();
        adrClosePopovers();
        adrSetLineDrawerOpen(true, lid3);
        return;
      }
      const adrLineSelect = e.target.closest("[data-adr-line-select]");
      if (adrLineSelect && root.contains(adrLineSelect)) {
        e.preventDefault();
        adrSelectLine(adrLineSelect.dataset.adrLineSelect);
        return;
      }
      const adrStrategyBtn = e.target.closest("[data-adr-strategy]");
      if (adrStrategyBtn && root.contains(adrStrategyBtn)) {
        e.preventDefault();
        adrSaveStep7DraftFromDom();
        adrStep7Draft().strategy = adrStrategyBtn.dataset.adrStrategy;
        adrSyncStep7StrategyUi();
        return;
      }
      const adrInPopover = e.target.closest(".adr-popover");
      if (!adrInPopover && (state.sessionPopoverOpen || state.linePopoverOpen)) {
        if (!e.target.closest("[data-adr-pop-toggle]")) adrClosePopovers();
      }
      if (e.target.closest("#trAgentStatusBtn")) {
        e.preventDefault();
        if (!state.showTechDetails) {
          state.showTechDetails = true;
          applyTechDetailsToggle();
        }
        return;
      }
      const adrCopyHandoff = e.target.closest("[data-adr-copy-line-handoff]");
      if (adrCopyHandoff && root.contains(adrCopyHandoff)) { e.preventDefault(); adrCopyLineHandoff(adrCopyHandoff.dataset.adrCopyLineHandoff); return; }
      const adrLineArchive = e.target.closest("[data-adr-line-archive]");
      if (adrLineArchive && root.contains(adrLineArchive)) {
        e.preventDefault();
        adrPatchLine(adrLineArchive.dataset.adrLineArchive, { status: "archived" }).then(() => showToast("Experiment line archived.", "ok")).catch((err) => showToast(`Could not archive line: ${err.message}`, "error"));
        return;
      }
      const adrLineRestore = e.target.closest("[data-adr-line-restore]");
      if (adrLineRestore && root.contains(adrLineRestore)) {
        e.preventDefault();
        adrPatchLine(adrLineRestore.dataset.adrLineRestore, { status: "active" }).then(() => showToast("Experiment line restored.", "ok")).catch((err) => showToast(`Could not restore line: ${err.message}`, "error"));
        return;
      }
      const adrLineDelete = e.target.closest("[data-adr-line-delete]");
      if (adrLineDelete && root.contains(adrLineDelete)) {
        e.preventDefault();
        const lidDel = adrLineDelete.dataset.adrLineDelete;
        confirmTwoStep(`adr-line-delete:${lidDel}`, adrLineDelete, "Confirm delete?", async () => {
          try { await adrDeleteLine(lidDel); showToast("Experiment line deleted.", "ok"); }
          catch (err) { showToast(`Could not delete line: ${err.message}`, "error"); }
        });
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
        openClipInspector(vid, kind === "dots" ? "dots" : "video");
      }
    });

    root.addEventListener("keydown", (e) => {
      const stageTab = e.target.closest(".ws7-stage-tab");
      if (stageTab && root.contains(stageTab)) {
        const tabs = Array.from(stageTab.closest(".ws7-stage-tabs").querySelectorAll(".ws7-stage-tab"));
        const idx = tabs.indexOf(stageTab);
        if (idx < 0 || tabs.length === 0) return;
        let nextIdx = -1;
        if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
        else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
        else if (e.key === "Home") nextIdx = 0;
        else if (e.key === "End") nextIdx = tabs.length - 1;
        if (nextIdx >= 0) {
          e.preventDefault();
          const nextBtn = tabs[nextIdx];
          setStep7StageTab(nextBtn.dataset.tab || "benchmark");
          nextBtn.focus();
        }
        return;
      }
      const tabBar = e.target.closest("#trainingTabBar");
      if (!tabBar || !root.contains(tabBar)) return;
      const tabs = Array.from(tabBar.querySelectorAll("[data-tr-tab]"));
      const idx = tabs.indexOf(e.target.closest("[data-tr-tab]"));
      if (idx < 0 || tabs.length === 0) return;
      let nextIdx = -1;
      if (e.key === "ArrowRight") nextIdx = (idx + 1) % tabs.length;
      else if (e.key === "ArrowLeft") nextIdx = (idx - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") nextIdx = 0;
      else if (e.key === "End") nextIdx = tabs.length - 1;
      if (nextIdx >= 0) {
        e.preventDefault();
        const nextBtn = tabs[nextIdx];
        setTrainingSubTab(nextBtn.dataset.trTab);
        nextBtn.focus();
      }
    });

    root.addEventListener("submit", (e) => {
      if (e.target?.dataset?.adrPurgeApplyForm) {
        e.preventDefault();
        const sid = e.target.dataset.adrPurgeApplyForm;
        adrSyncPurgeConfirmFromDom(sid);
        adrSubmitPurgeApply(sid);
        return;
      }
      if (e.target && (e.target.id || e.target.dataset.adrSessionRenameForm)) {
        e.preventDefault();
        handleWorkspaceSubmit(e.target);
      }
    });

    root.addEventListener("input", (e) => {
      if (e.target?.id === "ws7MethodConfig") {
        state.step7MethodConfig = e.target.value || "";
        adrStep7Draft().methodConfig = e.target.value || "";
      }
      if (e.target?.id === "ws7Rationale" || e.target?.id === "ws7Rationale2") {
        adrStep7Draft().rationale = e.target.value || "";
      }
      if (e.target?.id === "adrNewSessionTitle") state.adrNewSessionTitle = e.target.value || "";
      if (e.target?.dataset?.adrPurgeConfirmInput !== undefined) adrHandlePurgeConfirmInput(e.target);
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
      if (el.id === "wsStep2ExFilter") {
        state.step2ExerciseFilter = el.value || "all";
        renderStepWorkspace();
        return;
      }
      if (el.id === "wsStep2SpFilter") {
        state.step2SplitFilter = el.value || "all";
        renderStepWorkspace();
        return;
      }
      if (el.id === "wsStep2TagFilter") {
        state.step2TagFilter = el.value || "";
        renderStepWorkspace();
        return;
      }
      if (el.id === "ws7BenchSource") {
        selectStep7BenchmarkSource(el.value || null);
        return;
      }
      if (el.id === "ws7TrainMethod") {
        state.step7Method = el.value || "builtin";
        adrStep7Draft().method = el.value || "builtin";
        return;
      }
      if (el.id === "ws7MethodConfig") {
        state.step7MethodConfig = el.value || "";
        adrStep7Draft().methodConfig = el.value || "";
        return;
      }
      if (el.id === "ws7AckTestReuse") {
        state.step7AckTestReuse = Boolean(el.checked);
        adrStep7Draft().acknowledgeTestReuse = Boolean(el.checked);
        return;
      }
      if (el.id === "wsTrainForcePromote") {
        adrStep7Draft().forcePromote = Boolean(el.checked);
        syncStep7ForceNote();
        return;
      }
      if (el.id === "wsTrainDevice") {
        state.step7Device = ["auto", "cpu", "cuda", "mps"].includes(el.value) ? el.value : "auto";
        adrStep7Draft().device = state.step7Device;
        return;
      }
      if (el.id === "ws7ParentRun") {
        adrStep7Draft().parentRunId = el.value || "";
        adrSyncStep7StrategyUi();
        return;
      }
      if (el.id === "ws7CombineStrategy") {
        adrStep7Draft().combineStrategy = el.value || "distill";
        adrSyncStep7StrategyUi();
        return;
      }
      if (el.id === "ws7RunLineFilter") {
        state.step7RunLineFilter = el.value || "all";
        renderStepWorkspace();
        return;
      }
      if (el.name === "ws7ParentRuns") {
        const draft = adrStep7Draft();
        draft.parentRunIds = [...document.querySelectorAll("#wsTrainOptionsForm input[name='ws7ParentRuns']:checked")].map((c) => c.value);
        adrSyncStep7StrategyUi();
        return;
      }
      if (el.id === "wsRepVideoScope") {
        state.step5VideoScope = el.value || "";
        renderTheater();
        return;
      }
      if (el.id === "wsIntervalVideo" || el.id === "wsIntervalStartMs" || el.id === "wsIntervalEndMs") {
        state.step5IntervalDraft = {
          video_id: $("wsIntervalVideo")?.value || "",
          start_ms: $("wsIntervalStartMs")?.value ?? "",
          end_ms: $("wsIntervalEndMs")?.value ?? "",
        };
        return;
      }
      if (el.id === "wsSignalPreset") {
        state.step5SignalPreset = el.value || "knee_bend";
        return;
      }
      if (el.id === "wsSignalCompareRef") {
        state.step5CompareReference = Boolean(el.checked);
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

    root.addEventListener("input", (e) => {
      const el = e.target;
      if (!el || (el.id !== "wsIntervalStartMs" && el.id !== "wsIntervalEndMs")) return;
      state.step5IntervalDraft = {
        video_id: $("wsIntervalVideo")?.value || "",
        start_ms: $("wsIntervalStartMs")?.value ?? "",
        end_ms: $("wsIntervalEndMs")?.value ?? "",
      };
    });

    // Catch broken image loads in capture phase without noisy broken-image icons.
    root.addEventListener("error", (e) => {
      if (e.target && e.target.tagName === "IMG") {
        e.target.style.opacity = "0";
      }
    }, true);

    root.addEventListener("input", (e) => {
      const el = e.target;
      if (!el) return;
      if (el.id === "wsTrainEpochs") {
        syncStep7EpochPresets(Number(el.value));
        adrStep7Draft().epochs = el.value || "";
      }
    });

    root.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && e.target && e.target.tagName === "INPUT" && (e.target.type === "number" || e.target.type === "text")) {
        const optForm = e.target.closest("form#wsSplitOptionsForm, form#wsRepOptionsForm, form#wsTrainOptionsForm");
        if (optForm) {
          e.preventDefault();
          handleWorkspaceSubmit(optForm);
          return;
        }
      }
      if (e.key === "Enter" && e.target && e.target.id === "wsLabelTagInput") {
        e.preventDefault();
        document.querySelector('[data-ws-action="label-tag-add"]')?.click();
        return;
      }
      if (e.key === "Enter" && e.target && e.target.id === "wsStep2TagFilter") {
        e.preventDefault();
        e.target.blur();
        return;
      }
      if ((e.key === "Enter" || e.key === " ") && e.target && e.target.dataset && e.target.dataset.wsSelectKind === "dots") {
        e.preventDefault();
        openClipInspector(e.target.dataset.wsSelectVideo, "dots");
      }
    });
  }

  $("sidebarTrainingSteps")?.addEventListener("click", (e) => {
    const btn = e.target.closest("[data-sidebar-step]");
    if (!btn) return;
    e.preventDefault();
    selectPipelineStep(btn.dataset.sidebarStep, { followLive: false });
  });

  $("sidebarTrainingSteps")?.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowDown" && e.key !== "ArrowUp") return;
    const btns = [...document.querySelectorAll("#sidebarTrainingSteps [data-sidebar-step]")];
    const idx = btns.indexOf(document.activeElement);
    if (idx === -1) return;
    e.preventDefault();
    const nextIdx = (idx + (e.key === "ArrowDown" ? 1 : -1) + btns.length) % btns.length;
    btns[nextIdx].focus();
    selectPipelineStep(btns[nextIdx].dataset.sidebarStep, { followLive: false });
  });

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
    copyTextToClipboard(adrWithHandoffContext(buildFullPipelinePrompt(), "pipeline"), "Full pipeline prompt copied — paste into your AI agent.");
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
      case "train_benchmark":
      case "run_eval": return "trained";
      case "dots_import": return "dots";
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
      const isTrainKind = job.kind === "train_benchmark" || job.kind === "combine_runs";
      const ctxTag = isTrainKind ? ` · ${adrConnectedSessionTitle()} · Line ${adrLineTitle(adrSelectedLineId())}` : "";
      if (isRunning) {
        sumEl.textContent = `${label} — ${pct}%${ctxTag}`;
      } else if (job.status === "succeeded") {
        sumEl.textContent = `Last job finished: ${label}${ctxTag}.`;
      } else if (job.status === "cancelled") {
        sumEl.textContent = `Last job cancelled: ${label}${ctxTag}.`;
      } else {
        sumEl.textContent = `Last job failed: ${label}${ctxTag}. Click Logs to inspect details.`;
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
        run_id: j.stats?.run_id || j.run_id || null,
        status: j.status || "queued",
        progress: Number(j.progress) || 0,
        logs: Array.isArray(j.logs) ? j.logs.slice(-200) : [],
        error: j.error || null,
        stats: j.stats && typeof j.stats === "object" ? j.stats : null,
        created_at_ms: j.created_at_ms || 0,
        startedByUi: Boolean(prevUiFlags[j.job_id]),
      };
      if (j.stats?.gpu_warning) state.lastTrainGpuWarning = String(j.stats.gpu_warning);
      else if (j.kind === "train_benchmark" && j.stats && typeof j.stats === "object") state.lastTrainGpuWarning = "";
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
    if (state.lastTrainGpuWarning && typeof getTheaterStationId === "function" && getTheaterStationId() === "trained") {
      renderStepWorkspace();
    }
  }

  function applyJobEvent(msg) {
    const evt = msg?.event;
    if (!evt?.job_id) return;
    const prev = state.activeJobs[evt.job_id];
    const wasRunning = prev ? !isTerminalJobStatus(prev.status) : true;
    const kind = msg.kind || prev?.kind || "";
    const stepId = msg.step_id || prev?.step_id || jobKindToStepId(kind);
    const runId = msg.run_id || prev?.run_id || null;
    const logs = prev?.logs ? prev.logs.slice(-199) : [];
    if (evt.line) logs.push(evt.line);

    const evtStats = evt.stats && typeof evt.stats === "object" ? evt.stats : (prev?.stats || null);
    if (evtStats?.gpu_warning) state.lastTrainGpuWarning = String(evtStats.gpu_warning);
    else if (kind === "train_benchmark" && evt.stats && typeof evt.stats === "object") state.lastTrainGpuWarning = "";
    if (evt.line && String(evt.line).trim().startsWith("GPU warning:")) {
      state.lastTrainGpuWarning = String(evt.line).trim().replace(/^GPU warning:\s*/, "");
    }
    state.activeJobs[evt.job_id] = {
      job_id: evt.job_id,
      kind,
      step_id: stepId,
      run_id: runId,
      status: evt.status || "running",
      progress: Number(evt.progress) || 0,
      logs,
      error: prev?.error || null,
      stats: evtStats,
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
    if (typeof getTheaterStationId === "function" && getTheaterStationId() === "trained") {
      syncStep7Live();
    }

    if (kind === "update_install" || state.activeUpdateJobId === evt.job_id) {
      renderUpdateProgress(evt.progress, evt.line || "Updating…", !isNowTerminal);
      if (isNowTerminal && wasRunning) {
        state.activeUpdateJobId = null;
        api(`/api/jobs/${encodeURIComponent(evt.job_id)}`)
          .then((job) => {
            if (job.status === "succeeded") {
              const step = job.stats?.next_step || "Update finished.";
              const restarting = Boolean(job.stats?.server_shutdown_required);
              if (restarting) {
                state.updateRestartPending = true;
              }
              showInlineBanner("updateActionBanner", step, "ok");
              showToast(step, "ok");
              if (restarting) {
                return;
              }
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
      if (kind === "extract_dots" || kind === "dots_import") {
        state.dotsPreview = { videoId: null, table: null, summary: null };
        Object.keys(state.dotsSummariesByVideo).forEach((k) => {
          state.dotsSummariesByVideo[k].stale = true;
        });
        state.autoSeekedForVideoId = null;
      }
      if (kind === "extract_dots" || kind === "reps") {
        delete state.stepFeedback[kind === "extract_dots" ? "dots" : "reps"];
        renderStepFeedbackBanner();
      } else if (kind === "train_benchmark" && ok) {
        setStepFeedback("trained", "Training run finished — compare benchmark scores and run history in the right stage.", "ok");
      } else if (kind === "run_eval" && ok) {
        setStepFeedback("trained", "Validation evaluation finished — updated val score appears on the run card.", "ok");
      } else if (kind === "dots_import" && ok) {
        setStepFeedback("dots", "Landmarks imported — dot tables refreshed.", "ok");
      } else if (kind === "train_benchmark" && evt.status === "cancelled") {
        setStepFeedback("trained", "Training cancelled — live champion in Testing is unchanged.", "info");
      } else if (!ok && (kind === "extract_dots" || kind === "reps" || kind === "train_benchmark" || kind === "autolabel")) {
        const stepForKind = jobKindToStepId(kind);
        const lastLog = (state.activeJobs[evt.job_id]?.logs || []).slice(-1)[0] || "Job failed — open Activity for full logs.";
        if (stepForKind) setStepFeedback(stepForKind, `${label} failed: ${lastLog}`, "error");
      }
      scheduleRefresh("index", refreshIndex, 150);
      scheduleRefresh("pipeline", fetchPipelineStatus, 180);
      scheduleRefresh("health", refreshHealth, 250);
      if (kind === "train_benchmark" || kind === "run_eval") {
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
      state.updateRestartPending = false;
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
      if (state.updateRestartPending) {
        syncAgentFeedConnectionPill("Updating motions-lab…", "accent");
      } else {
        syncAgentFeedConnectionPill("Reconnecting (4s poll)", "warn");
      }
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
    const requestedLineId = adrSelectedLineId();
    try {
      const data = await api(`/api/pipeline/status?line_id=${encodeURIComponent(requestedLineId)}`);
      if (requestedLineId !== adrSelectedLineId()) return;
      state.pipelineStatus = data;
      if (data?.test_budget) state.testBudget = data.test_budget;
      renderPipelineStatus();
      updateWorkflowState();
    } catch (err) {
      if (requestedLineId !== adrSelectedLineId()) return;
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
    syncLabelTransportControls();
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

  function renderStep6QualityHints(lq) {
    const mount = $("step6QualityHints");
    if (!mount) return;
    if (!lq || typeof lq !== "object") {
      mount.classList.add("hidden");
      mount.innerHTML = "";
      return;
    }
    const single = Number(lq.single_model_consensus_labels || 0);
    const multi = Number(lq.multi_model_consensus_labels || 0);
    const direct = Number(lq.direct_create_labels || 0);
    const noSubs = Number(lq.labels_without_submissions || 0);
    const yesCounts = lq.fault_yes_counts && typeof lq.fault_yes_counts === "object" ? lq.fault_yes_counts : {};
    const topFaults = Object.entries(yesCounts)
      .map(([fid, n]) => [fid, Number(n) || 0])
      .filter(([, n]) => n > 0)
      .sort((a, b) => b[1] - a[1])
      .slice(0, 3);
    if (!single && !multi && !direct && !noSubs && topFaults.length === 0) {
      mount.classList.add("hidden");
      mount.innerHTML = "";
      return;
    }
    mount.classList.remove("hidden");
    mount.innerHTML = `
      <div class="step6-quality-hint-row">
        <span class="ws-kpi-label">Label quality</span>
        <span class="badge neutral mono" title="Accepted labels with votes from only one distinct model">single-model ${single}</span>
        <span class="badge accent mono" title="Accepted labels with votes from two or more distinct models">multi-model ${multi}</span>
        <span class="badge neutral mono" title="Labels created directly without a task-card submission">direct-create ${direct}</span>
        ${noSubs ? `<span class="badge neutral mono" title="Accepted labels with no LLM submissions">no votes ${noSubs}</span>` : ""}
      </div>
      ${topFaults.length ? `
        <div class="step6-quality-hint-row">
          <span class="ws-kpi-label">Top flagged faults</span>
          ${topFaults.map(([fid, n]) => `<span class="tag-pill">${escapeHtml(fid)} <span class="mono">${n}</span></span>`).join("")}
        </div>
      ` : ""}
    `;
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
      renderStep6QualityHints(s.label_quality);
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
      JSON.stringify(label?.tags || []),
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

    if (label?.label_id) {
      const labelTags = parseTagList(label.tags || []);
      html += `
        <div class="ws-label-tags" aria-label="Label tags (non-destructive metadata)">
          <span class="ws-kpi-label">Tags</span>
          <div class="ws-tag-pills">
            ${labelTags.length
              ? labelTags.map((t) => `<span class="tag-pill tag-pill-editable">${escapeHtml(t)}<button type="button" class="tag-pill-remove" data-ws-action="label-tag-remove" data-label-id="${escapeHtml(label.label_id)}" data-tag="${escapeHtml(t)}" aria-label="Remove tag ${escapeHtml(t)}" title="Remove tag">×</button></span>`).join("")
              : `<span class="ws-inline-note">None</span>`}
          </div>
          <div class="ws-label-tag-editor">
            <input type="text" id="wsLabelTagInput" class="ws-tag-filter" placeholder="Add tag (CSV)" aria-label="Add tags to this label" />
            <button type="button" class="btn btn-secondary btn-sm" data-ws-action="label-tag-add" data-label-id="${escapeHtml(label.label_id)}">Add Tag</button>
          </div>
        </div>
        <div id="wsLabelTagError" class="inline-banner error hidden" role="alert"></div>
      `;
    }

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
            <div class="field field-full">
              <label for="resolveFaultVerdicts">Per-fault verdicts JSON (optional, same as CLI/TUI/MCP)</label>
              <textarea id="resolveFaultVerdicts" rows="3" class="mono" spellcheck="false" placeholder='[{"fault_id":"knee_valgus","verdict":"no","confidence":1.0}]'>${escapeHtml(label.fault_verdicts?.length ? JSON.stringify(label.fault_verdicts, null, 2) : "")}</textarea>
              <p class="field-help">Leave blank to keep existing fault votes; supply an array to set per-fault Yes/No/can't tell verdicts for the exercise rubric.</p>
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

  async function mutateLabelTags(labelId, patch) {
    if (!labelId || state.labelTagBusy) return;
    const errEl = $("wsLabelTagError");
    if (errEl) errEl.classList.add("hidden");
    state.labelTagBusy = true;
    try {
      const updated = await api(`/api/labels/${encodeURIComponent(labelId)}/tags`, {
        method: "PATCH",
        body: JSON.stringify(patch),
      });
      const idx = state.labelMonitorLabels.findIndex((l) => l.label_id === labelId);
      if (idx >= 0) state.labelMonitorLabels[idx] = updated;
      renderRepDetail();
    } catch (err) {
      if (errEl) {
        errEl.textContent = err.message;
        errEl.classList.remove("hidden");
      } else {
        showToast(`Could not update label tags: ${err.message}`, "error");
      }
    } finally {
      state.labelTagBusy = false;
    }
  }

  async function resolveSelectedLabel(label, canResolve = false) {
    if (!canResolve || state.resolvingLabel || !label) return;
    const overall = $("resolveOverall")?.value || "good";
    const status = $("resolveStatus")?.value || "accepted";
    const notes = $("resolveNotes")?.value.trim() || "";
    const verdictsRaw = ($("resolveFaultVerdicts")?.value || "").trim();
    let faultVerdicts = null;
    if (verdictsRaw) {
      try {
        faultVerdicts = JSON.parse(verdictsRaw);
        if (!Array.isArray(faultVerdicts)) throw new Error("must be a JSON array");
      } catch (err) {
        showInlineBanner("resolveError", `Invalid per-fault verdicts JSON: ${err.message}`, "error");
        return;
      }
    }
    const btn = $("btnResolveLabel");
    const origText = btn?.textContent || "Save Verdict";
    showInlineBanner("resolveError", "");
    state.resolvingLabel = true;
    if (btn) {
      btn.disabled = true;
      btn.textContent = "Saving…";
    }
    try {
      const body = { overall, status, notes };
      if (faultVerdicts) body.fault_verdicts = faultVerdicts;
      await api(`/api/labels/${encodeURIComponent(label.label_id)}/resolve`, {
        method: "POST",
        body: JSON.stringify(body),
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

  // Comma-separated tag filter/editor input -> normalized tags matching Rust parse_tags_filter.
  function parseTagList(raw) {
    const items = Array.isArray(raw) ? raw : String(raw || "").split(",");
    const seen = new Set();
    for (const part of items) {
      const tag = String(part ?? "").trim().toLowerCase();
      if (tag) seen.add(tag);
    }
    return [...seen].sort();
  }

  function tagPillsHtml(tags, max = 3) {
    const list = parseTagList(tags || []);
    if (list.length === 0) return `<span class="ws-inline-note">—</span>`;
    const shown = list.slice(0, max);
    const more = list.length - shown.length;
    return `<span class="ws-tag-pills">${shown.map((t) => `<span class="tag-pill">${escapeHtml(t)}</span>`).join("")}${more > 0 ? `<span class="tag-pill tag-pill-more">+${more}</span>` : ""}</span>`;
  }

  function formatExercise(id) {
    const map = { squat: "Squat", glute_bridge: "Glute Bridge", bird_dog: "Bird-Dog" };
    if (map[id]) return map[id];
    if (!id) return "Unknown exercise";
    return humanizeExerciseId(id);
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
    } else if (state.activeTab === "training" && state.trainingSubTab === "step" && getTheaterStationId() === "labels" && state.step6ManualClipOpen && state.labelManualOverride) {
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
  refreshMethods();
  adrRenderSessionButton();
  adrSyncLineButtons();
  adrFetchSessions();
  adrFetchLines().then(() => adrSyncLineButtons());
  loadSettings();
  fetchPipelineStatus();
  fetchAgentLog();
  fetchRubrics();
  fetchExercises();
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
