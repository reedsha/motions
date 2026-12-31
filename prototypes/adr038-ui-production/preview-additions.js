/* ADR-038 controls layered onto the unmodified production UI controller. */
(() => {
  const preview = window.__adr038Preview;
  if (!preview) return;
  let strategy = "scratch";
  let combineMethod = "distill";
  let parentIds = ["run_0002", "run_0004"];
  let continueParentId = "run_0004";
  let stageMode = "benchmark";
  let scheduled = false;
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
  const runNumber = id => Number(String(id).replace(/\D/g, "")) || id;
  const runName = id => `Run ${runNumber(id)}`;
  const runs = () => preview.runs || [];

  function sessionMenu() {
    if ($("previewSessionWrap")) return;
    const sidebar = $("appSidebar");
    const header = sidebar?.querySelector(".sidebar-header");
    if (!sidebar || !header) return;
    const wrap = document.createElement("div");
    wrap.className = "preview-session-wrap";
    wrap.id = "previewSessionWrap";
    wrap.innerHTML = `
      <button type="button" class="preview-session-button" id="previewSessionButton" aria-expanded="false">
        <span><strong>${esc(preview.session.title)}</strong><small>Training session · ${esc(preview.session.session_id)}</small></span><span class="preview-session-caret">▾</span>
      </button>`;
    header.insertAdjacentElement("afterend", wrap);
    $("previewSessionButton").addEventListener("click", () => {
      if ($("previewSessionMenu")) {
        $("previewSessionMenu").remove();
        $("previewSessionButton").setAttribute("aria-expanded", "false");
        return;
      }
      const menu = document.createElement("div");
      menu.className = "preview-popover";
      menu.id = "previewSessionMenu";
      menu.innerHTML = `
        <div class="preview-popover-title">Independent Steps 1–8 workspaces</div>
        ${preview.empty ? `<button class="preview-menu-option" data-preview-session="main"><strong>Public squat study</strong><small>Return to the populated example session</small></button>` : ""}
        <button class="preview-menu-option ${preview.empty ? "" : "current"}"><strong>${esc(preview.empty ? "Public squat study" : preview.session.title)}</strong><small>${preview.empty ? "session_0001" : "Current session · Step 7 · 4 runs"}</small></button>
        <button class="preview-menu-option"><strong>Pilates reformer pilot</strong><small>Another session · Step 6 · job active</small></button>
        <button class="preview-menu-option"><strong>Archived camera comparison</strong><small>Read-only history · 4 runs</small></button>
        <div class="preview-empty-session"><button class="btn btn-secondary btn-sm" id="previewNewSession">${preview.empty ? "Return to Public squat study" : "+ New empty Training session"}</button><p>${preview.empty ? "This preview already shows a separate empty workspace." : "Starts at Step 1 in a separate data directory. No runs or labels are copied."}</p></div>
        <div class="preview-menu-help">Trying another model idea with this dataset? Use <strong>Line → Fork from run</strong> instead.</div>`;
      wrap.appendChild(menu);
      $("previewSessionButton").setAttribute("aria-expanded", "true");
      $("previewNewSession").addEventListener("click", () => { location.search = preview.empty ? "" : "?empty=1"; });
      menu.querySelector('[data-preview-session="main"]')?.addEventListener("click", () => { location.search = ""; });
    });
  }

  function lineControl() {
    const eyebrow = document.querySelector("#pipelineStage[data-station='trained'] .step-ws-eyebrow-row");
    if (!eyebrow || $("previewLineWrap")) return;
    const wrap = document.createElement("span");
    wrap.className = "preview-line-wrap";
    wrap.id = "previewLineWrap";
    wrap.innerHTML = `<button type="button" class="preview-line-button" id="previewLineButton" aria-expanded="false">Line: <strong>${esc(preview.selectedLineId === "line_0002" ? "Combine early teachers" : "Main")}</strong> ▾</button>`;
    eyebrow.insertBefore(wrap, $("outputNodePill"));
    $("previewLineButton").addEventListener("click", () => {
      if ($("previewLineMenu")) { $("previewLineMenu").remove(); return; }
      const menu = document.createElement("span");
      menu.className = "preview-popover";
      menu.id = "previewLineMenu";
      menu.innerHTML = `
        <span class="preview-popover-title" style="display:block">Experiment lines · shared Steps 1–6</span>
        ${preview.lines.map(line => `<button class="preview-menu-option ${line.line_id === preview.selectedLineId ? "current" : ""}" data-line="${line.line_id}"><strong>${esc(line.title)}</strong><small>${line.line_id === "line_0001" ? "Runs 1–4 · from-scratch history" : "Forked from Run 2 · parents are chosen from any eligible run"}</small></button>`).join("")}
        <button class="preview-menu-option"><strong>+ Fork a new line from a run</strong><small>Stays in this Training session and opens Step 7</small></button>
        <span class="preview-menu-help" style="display:block">A new line never resets this session’s test lock or budget.</span>`;
      wrap.appendChild(menu);
      menu.querySelectorAll("[data-line]").forEach(button => button.addEventListener("click", () => {
        preview.selectedLineId = button.dataset.line;
        strategy = preview.selectedLineId === "line_0002" ? "combine" : "scratch";
        menu.remove();
        refreshDynamicControls();
      }));
    });
  }

  function parentOptions() {
    return runs().map(run => {
      const val = run.last_val_metrics?.combined_score ?? run.metrics?.combined_score;
      return { id: run.run_id, title: `${runName(run.run_id)} · ${String(run.selected_model).includes("tcn") ? "TCN" : run.selected_model}`, score: Number(val).toFixed(2), status: run.status, epochs: run.epochs };
    });
  }

  function strategyPanel() {
    const form = $("wsTrainOptionsForm");
    if (!form || $("previewStrategyPanel")) return;
    const panel = document.createElement("div");
    panel.id = "previewStrategyPanel";
    panel.innerHTML = `
      <div class="preview-strategy-row"><span class="ws7-lbl">Starting point</span><div class="subview-switch" role="group" aria-label="Training starting point">
        <button type="button" class="subview-btn" data-preview-strategy="scratch">From scratch</button>
        <button type="button" class="subview-btn" data-preview-strategy="continue">Continue</button>
        <button type="button" class="subview-btn" data-preview-strategy="combine">Combine</button>
      </div></div>
      <div id="previewContinueFields" class="preview-parent-fields hidden"><label class="ws7-lbl" for="previewContinueParent">Parent run</label><select id="previewContinueParent"></select><p class="preview-parent-help">Every same-session run from <code>runs_list</code> can be inspected; incompatible choices are blocked by Rust.</p><p class="preview-parent-help" id="previewInherited"></p></div>
      <div id="previewCombineFields" class="preview-parent-fields hidden"><span class="ws7-lbl">Parent runs <span class="badge neutral" id="previewParentCount">0 selected</span></span><div class="preview-run-options" id="previewRunOptions"></div><p class="preview-parent-help">Dynamic run choices from this session — no hardcoded parents.</p><label class="ws7-lbl" for="previewCombineMethod">Combination</label><select id="previewCombineMethod"><option value="distill">Distill into one new model</option><option value="ensemble">Run models together as an ensemble</option><option value="average">Average weights · experimental</option></select><p class="preview-parent-help" id="previewCombinationHelp"></p></div>
      <p class="preview-parent-help" id="previewScratchHelp">Fresh weights · current session data · no parent selection.</p>
      <p class="preview-parent-help" id="previewActionNote" role="status"></p>`;
    const firstLabel = form.querySelector("label[for='wsTrainEpochs']");
    form.insertBefore(panel, firstLabel);
    panel.querySelectorAll("[data-preview-strategy]").forEach(button => button.addEventListener("click", () => { strategy = button.dataset.previewStrategy; refreshDynamicControls(); }));
    $("previewContinueParent").addEventListener("change", event => { continueParentId = event.target.value; refreshDynamicControls(); });
    $("previewCombineMethod").addEventListener("change", event => { combineMethod = event.target.value; refreshDynamicControls(); });
    $("ws7TrainBtn")?.addEventListener("click", event => {
      event.preventDefault();
      event.stopImmediatePropagation();
      $("previewActionNote").textContent = "Static preview only — no training job was started.";
    }, true);
  }

  function refreshDynamicControls() {
    const panel = $("previewStrategyPanel");
    if (!panel) return;
    panel.querySelectorAll("[data-preview-strategy]").forEach(button => button.classList.toggle("active", button.dataset.previewStrategy === strategy));
    $("previewContinueFields").classList.toggle("hidden", strategy !== "continue");
    $("previewCombineFields").classList.toggle("hidden", strategy !== "combine");
    $("previewScratchHelp").classList.toggle("hidden", strategy !== "scratch");
    $("previewActionNote").textContent = "";
    const options = parentOptions();
    const continueSelect = $("previewContinueParent");
    continueSelect.innerHTML = options.map(run => `<option value="${run.id}" ${run.id === continueParentId ? "selected" : ""}>${esc(run.title)} · val ${run.score}</option>`).join("");
    const inherited = options.find(run => run.id === continueParentId);
    $("previewInherited").textContent = inherited ? `${inherited.title} is compatible. This child inherits its ${inherited.epochs} epochs before the new training.` : "No completed parent runs are available yet.";
    $("previewRunOptions").innerHTML = options.map(run => `<label class="preview-run-option"><input type="checkbox" value="${run.id}" ${parentIds.includes(run.id) ? "checked" : ""}><span><strong>${esc(run.title)}</strong><small>val ${run.score} · ${run.status.replaceAll("_", " ")}</small></span></label>`).join("");
    $("previewRunOptions").querySelectorAll("input").forEach(input => input.addEventListener("change", () => {
      parentIds = [...$("previewRunOptions").querySelectorAll("input:checked")].map(el => el.value);
      refreshDynamicControls();
    }));
    $("previewParentCount").textContent = `${parentIds.length} selected`;
    $("previewCombineMethod").value = combineMethod;
    $("previewCombinationHelp").textContent = combineMethod === "ensemble" ? "All selected parent models remain in the derived bundle; live inference cost increases." : combineMethod === "average" ? "Experimental. Tensor compatibility and unrelated-ancestor warnings are shown before a job can start." : "Teachers use train-only data to produce one student with normal live inference cost.";
    const line = preview.selectedLineId === "line_0002" ? "Combine early teachers" : "Main";
    if ($("previewLineButton")) $("previewLineButton").innerHTML = `Line: <strong>${esc(line)}</strong> ▾`;
    const cta = $("ws7TrainBtnLabel");
    if (cta) cta.textContent = strategy === "scratch" ? `Train Run ${5} from scratch` : strategy === "continue" ? `Continue ${runName(continueParentId)} into Run 5` : combineMethod === "ensemble" ? "Create ensemble as Run 5" : combineMethod === "average" ? "Average weights into Run 5" : `Distill ${parentIds.length} parents into Run 5`;
    updateParentSummary();
  }

  function updateParentSummary() {
    const benchmark = document.querySelector("#pipelineStage[data-station='trained'] .ws7-stage-scroll > section.ws7-stage-sec:first-child");
    if (!benchmark) return;
    let summary = $("previewParentSummary");
    if (strategy === "scratch" || stageMode !== "benchmark") {
      summary?.remove();
      return;
    }
    if (!summary) {
      summary = document.createElement("div");
      summary.id = "previewParentSummary";
      summary.className = "preview-parent-summary";
      benchmark.insertBefore(summary, benchmark.children[1] || null);
    }
    const selected = strategy === "continue" ? [continueParentId] : parentIds;
    summary.innerHTML = `<strong>${strategy === "continue" ? "Continuation" : "Combination"} setup:</strong> ${selected.length ? selected.map(runName).join(" + ") : "Select at least one parent"}<br><span>Parent and baseline evidence stays on validation. Only the final candidate uses one budgeted locked-test evaluation.</span>`;
  }

  function stageTabs() {
    const scroll = document.querySelector("#pipelineStage[data-station='trained'] .ws7-stage-scroll");
    if (!scroll || $("previewStageTabs")) return;
    const nav = document.createElement("div");
    nav.className = "preview-stage-nav";
    nav.id = "previewStageTabs";
    nav.innerHTML = `<span class="ws7-muted-txt">Workspace section</span><div class="subview-switch" role="group" aria-label="Step 7 section"><button type="button" class="subview-btn" data-preview-stage="benchmark">Benchmark</button><button type="button" class="subview-btn" data-preview-stage="history">Run history</button><button type="button" class="subview-btn" data-preview-stage="details">Details</button></div>`;
    scroll.insertBefore(nav, scroll.firstChild);
    nav.querySelectorAll("[data-preview-stage]").forEach(button => button.addEventListener("click", () => { stageMode = button.dataset.previewStage; updateStageTabs(); }));
  }

  function updateStageTabs() {
    const stage = $("pipelineStage");
    if (!stage) return;
    stage.dataset.previewStage = stageMode;
    const nav = $("previewStageTabs");
    nav?.querySelectorAll("[data-preview-stage]").forEach(button => button.classList.toggle("active", button.dataset.previewStage === stageMode));
    updateParentSummary();
  }

  function previewBadge() {
    if ($("previewStatusBadge")) return;
    const bar = document.querySelector(".statusbar-left");
    if (!bar) return;
    const badge = document.createElement("span");
    badge.id = "previewStatusBadge";
    badge.className = "preview-badge";
    badge.textContent = "Static production-UI preview · mock data · no backend";
    bar.appendChild(badge);
  }

  function ensure() {
    scheduled = false;
    observer.disconnect();
    previewBadge();
    sessionMenu();
    lineControl();
    strategyPanel();
    stageTabs();
    if ($("previewStrategyPanel")) refreshDynamicControls();
    updateStageTabs();
    observer.observe($("appShell"), { childList: true, subtree: true });
  }
  function schedule() {
    if (scheduled) return;
    scheduled = true;
    requestAnimationFrame(ensure);
  }
  const observer = new MutationObserver(schedule);
  observer.observe($("appShell"), { childList: true, subtree: true });
  ensure();
})();
