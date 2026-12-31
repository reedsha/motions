---
name: motions Local Workbench
description: Dark-only native desktop clinical gait studio with burnt amber accents, a collapsible 224px/56px app rail with an expandable 8-step Training submenu, a three-view hierarchy (Testing, Training, Settings), trained-ONNX-first movement evaluation, downloadable Apache-2.0 seeing models, and a transparent 4-stage / 8-step Training Overview drilling into 8 dedicated step screens (`← Overview / <Stage> · Step N of 8 · <Name>`).
colors:
  stage-charcoal: "#0c0b0a"
  stage-ink: "#eee9e2"
  stage-muted: "#aba49a"
  shell-rail: "#121110"
  ground-canvas: "#171614"
  surface-panel: "#1e1c1a"
  surface-well: "#262421"
  surface-hover: "#302d29"
  border-subtle: "#332f2a"
  border-strong: "#4d4740"
  ink-primary: "#f2ede6"
  ink-secondary: "#b5aea4"
  ink-on-accent: "#ffffff"
  accent-primary: "#8B4000"
  accent-hover: "#a65000"
  accent-deep: "#6b3100"
  accent-bright: "#df822c"
  accent-tint: "#2d1908"
  accent-ink: "#f4b272"
  pass-border: "#2f855a"
  pass-tint: "#13291e"
  pass-ink: "#72e3a8"
  caution-border: "#d69e2e"
  caution-tint: "#2e230b"
  caution-ink: "#f8d477"
  alert-border: "#c53d34"
  alert-tint: "#331614"
  alert-ink: "#fca5a0"
typography:
  heading:
    fontFamily: "IBM Plex Sans, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 600
    lineHeight: 1.3
  section:
    fontFamily: "IBM Plex Sans, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 600
    lineHeight: 1.3
  body:
    fontFamily: "IBM Plex Sans, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  label:
    fontFamily: "IBM Plex Sans, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 500
    lineHeight: 1.35
  caption:
    fontFamily: "IBM Plex Sans, system-ui, sans-serif"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.4
  telemetry:
    fontFamily: "IBM Plex Mono, ui-monospace, monospace"
    fontSize: "24px"
    fontWeight: 600
    lineHeight: 1.15
    fontFeature: "tnum"
  mono:
    fontFamily: "IBM Plex Mono, ui-monospace, monospace"
    fontSize: "12px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "tnum"
rounded:
  xs: "4px"
  sm: "6px"
  md: "8px"
  pill: "999px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "16px"
  lg: "24px"
  xl: "32px"
components:
  button-primary:
    backgroundColor: "{colors.accent-primary}"
    textColor: "{colors.ink-on-accent}"
    rounded: "{rounded.xs}"
    padding: "5px 12px"
  button-primary-hover:
    backgroundColor: "{colors.accent-hover}"
    textColor: "{colors.ink-on-accent}"
  button-primary-active:
    backgroundColor: "{colors.accent-deep}"
    textColor: "{colors.ink-on-accent}"
  button-secondary:
    backgroundColor: "{colors.surface-well}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.xs}"
    padding: "5px 12px"
  input-field:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.ink-primary}"
    rounded: "{rounded.xs}"
    padding: "5px 10px"
  docked-pane:
    backgroundColor: "{colors.surface-panel}"
    textColor: "{colors.ink-primary}"
    rounded: "0px"
    padding: "16px"
  status-banner-caution:
    backgroundColor: "{colors.caution-tint}"
    textColor: "{colors.caution-ink}"
    rounded: "{rounded.sm}"
    padding: "9px 12px"
  sidebar-tab-active:
    backgroundColor: "{colors.accent-primary}"
    textColor: "{colors.ink-on-accent}"
    rounded: "{rounded.xs}"
    padding: "7px 10px"
  sidebar-tab-selected-subtle:
    backgroundColor: "{colors.accent-tint}"
    textColor: "{colors.accent-ink}"
    rounded: "{rounded.xs}"
    padding: "7px 10px"
---

# Design System: motions Local Workbench — The Dark Clinical Gait Studio

## Overview
**Creative North Star: "The Dark Clinical Gait Studio"**

The `motions` workbench is a native-feeling desktop instrument for clinicians, researchers, and engineers inspecting physiotherapy and Pilates footage strictly on-device. The workbench is **dark-only**: a deep studio shell with docked split panes separated by crisp `1px` hairlines, a matte charcoal video stage, and a single warm burnt amber accent (`#8B4000` and its close shades). There are no floating rounded cards in the main workspaces — every tool, inspector, workflow step, and settings group belongs to a bounded split-pane surface.

**Key Characteristics:**
- Three-view navigation hierarchy: **Testing** (`#testing`, `Alt+1`) evaluates movement with the trained ONNX model by default, **Training** (`#training`, `Alt+2`; `#labeling` routes directly to Step 6 and `#training/<stepId>` deep-links any of the 8 steps) has a collapsible 8-step submenu directly under **Training** in the left rail, opens on the **Overview** supervisor hub showing all 4 stages with all 8 numbered steps inline, and drills into each of the **8 dedicated step screens** via `← Overview / <Stage> · Step N of 8 · <Name>` with `‹`/`›` step paging, and **Settings** (`#settings`, `Alt+3`) owns preferences, MCP setup, and model registration.
- Bounded `100dvh` desktop workstation at `>= 960px` (`html, body { height: 100%; overflow: hidden; margin: 0; }`) with graceful vertical scroll fallback below `960px`.
- Dark-only chrome (`#121110` rail, `#171614` canvas/status bar, `#1e1c1a` docked panes/inputs, `#262421` wells/secondary buttons, `#302d29` hover); there is no theme toggle or alternate palette.
- Collapsible left rail: full `224px` navigation at desktop widths, collapsing to a `56px` icon-only rail via `#btnToggleSidebar` or `Ctrl+B` / `Cmd+B` with persisted state.
- Burnt amber accent family centered on `#8B4000`, with `#a65000` hover, `#6b3100` pressed/borders, `#df822c` bright telemetry/focus accents, `#2d1908` selection tint, and `#f4b272` text on tint.
- Stage charcoal `#0c0b0a` reserved strictly for the video/skeleton viewport and the live job log console.
- Two self-hosted typefaces only (`IBM Plex Sans` and `IBM Plex Mono`), loaded from `ui/fonts/` with zero external requests, and tabular numerals on all numeric readouts.

## Colors
Every hex literal used in `ui/styles.css` is declared both in frontmatter `colors:` above and as a semantic `--color-*` custom property in `:root`. Components reference `var(--color-*)` tokens exclusively — never raw hex values outside token definitions. The workbench is dark-only; there is no theme toggle or alternate palette.

### Dark-Only Palette (`:root`)
| Token | Hex | Role |
|---|---|---|
| `--color-stage-charcoal` | `#0c0b0a` | Video stages (`#stageViewport`, `#labelStageViewport`) and job log console (`#jobLogs`) only |
| `--color-stage-ink` | `#eee9e2` | Primary text on dark stage/rail and rail wordmark text |
| `--color-stage-muted` | `#aba49a` | Muted text/icons on dark stage and rail |
| `--color-shell-rail` | `#121110` | Left `224px` app sidebar background |
| `--color-ground-canvas` | `#171614` | Workspace ground, secondary docked rails (`.settings-nav`), status bar |
| `--color-surface-panel` | `#1e1c1a` | Window toolbar, docked inspector/workflow/settings panes, inputs |
| `--color-surface-well` | `#262421` | Recessed wells, phase track base, angle cells, table headers, secondary buttons, saved rows |
| `--color-surface-hover` | `#302d29` | Control and row hover background |
| `--color-border-subtle` | `#332f2a` | `1px` hairline pane dividers and control borders |
| `--color-border-strong` | `#4d4740` | Hover borders and scrollbar thumbs |
| `--color-ink-primary` | `#f2ede6` | Headings, labels, values, primary body copy |
| `--color-ink-secondary` | `#b5aea4` | Secondary labels, field help, and input placeholders |
| `--color-ink-on-accent` | `#ffffff` | Text and icons on solid `--color-accent-primary` fills |
| `--color-accent-primary` | `#8B4000` | Primary buttons and active sidebar tab fill |
| `--color-accent-hover` | `#a65000` | Primary button hover fill |
| `--color-accent-deep` | `#6b3100` | Primary button `:active` press fill and accent border |
| `--color-accent-bright` | `#df822c` | Links, focus rings, input caret, active phase border, best-value numbers, progress/meter fill |
| `--color-accent-tint` | `#2d1908` | Selected/active phase, current step, selected nav item bg, and `::selection` |
| `--color-accent-ink` | `#f4b272` | High-contrast amber text placed on `--color-accent-tint` |
| `--color-pass-border` / `--color-pass-tint` / `--color-pass-ink` | `#2f855a` / `#13291e` / `#72e3a8` | Healthy splits, verified bundles, Good rep quality, ok badges |
| `--color-caution-border` / `--color-caution-tint` / `--color-caution-ink` | `#d69e2e` / `#2e230b` / `#f8d477` | Deterministic `NOT SURE` banner, Needs Work quality, research disclaimer |
| `--color-alert-border` / `--color-alert-tint` / `--color-alert-ink` | `#c53d34` / `#331614` / `#fca5a0` | Inline validation errors, split leakage alerts, job failures, error toasts |

### Named Color Rules
**The Bounded Stage Rule.** `--color-stage-charcoal` (`#0c0b0a`) appears only on the video stages (`#stageViewport`, `#labelStageViewport`) and `#jobLogs` console. Inspector, workflow, and settings surfaces always use panel/well/canvas tokens. The app rail always uses `--color-shell-rail` and stage-ink text tokens.

**The One Accent Family Rule.** Brand emphasis comes from burnt amber (`#8B4000` fill, `#a65000` hover, `#6b3100` press/border, `#df822c` bright highlights). Pass/caution/alert tokens are strictly reserved for clinical, validation, and job status states.

**The Suppressed Uncertainty Rule.** When deterministic bridge checks raise `"NOT SURE"`, `.not-sure-banner` becomes visible (`.visible`) over the stage while the judging layer suppresses the quality figure (`--`). Never pair active `"NOT SURE"` flags with a confident numeric score.

## Typography
Only two self-hosted families are loaded from `ui/fonts/` (latin and latin-ext subsets):
- **`IBM Plex Sans`** (weight range `400 600`): wordmark, headings, body copy, labels, buttons, tabs, inputs, table cells.
- **`IBM Plex Mono`** (weights `400`, `500`, `600`): telemetry KPIs, rep counters, joint angles, file paths (`#importPath`, `#regModelPath`, `#setBundleDir`), model IDs, keyboard hints, shortcut bar, and logs — always with `font-variant-numeric: tabular-nums`.

### The Five-Size Scale
`ui/styles.css` uses **only** these five `font-size` values:
- **`24px`**: KPI telemetry values (`#statReps`, `#statScore`), `IBM Plex Mono` 600 with tabular numerals.
- **`15px`**: Window toolbar `<h1>`, section `<h2>` titles, step titles, wordmark, and angle values.
- **`14px`**: Section headers inside inspector (`h2`), metadata values, body prose where larger reading size helps.
- **`13px`**: Default UI text, sidebar tabs, buttons, form inputs, `.pref-row` labels, step descriptions, tables.
- **`12px`**: Field labels, `.field-help` explanations, badges, tags, chips, telemetry labels, status bar, keyboard hints, and log console text.

Line heights are unitless (`1.15`–`1.5`). Never introduce `rem`/`em` font sizes or off-scale pixel sizes. Font weights stay within `400`, `500`, and `600` so the browser never synthesizes faux bold from missing weights.

## Layout
### Bounded Desktop Shell (`min-width: 960px`)
- `html, body` lock to `height: 100%; overflow: hidden; margin: 0;`.
- Root `.app-shell` (`#appShell`) is a two-dimensional grid:
  `grid-template-columns: 224px minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) 26px; height: 100dvh; width: 100vw; overflow: hidden;` with `transition: grid-template-columns 180ms var(--ease-out);`.
- **Left rail (`.app-sidebar`, `#appSidebar`, `224px`)**:
  - Top `44px` brand header (`.sidebar-header`) with `1px` bottom hairline: `.sidebar-brand-text` (`motions` wordmark + small `Workbench` label) and `#btnToggleSidebar.sidebar-collapse-btn` carrying an authored `16px` sidebar-panel SVG icon (`aria-expanded`, `aria-controls="appSidebar"`, `aria-label`/`title` synced with state).
  - Vertical `.sidebar-nav` (`overflow-y: auto` for short viewports): three top-level `.tab` buttons (`role="tab"`) with authored `16px` SVG icons and `title` tooltips. Each label is wrapped in `.tab-label` so it hides cleanly when collapsed: `#tab-btn-testing` (`Testing`, `<kbd class="nav-kbd">1</kbd>`), a `.sidebar-nav-group` holding `#tab-btn-training` (`Training`, `#sidebarTrainingLiveDot`, `<span class="nav-badge" id="sidebarTrainingBadge">0/8</span>`) beside sibling chevron `#btnToggleTrainingSteps` (`aria-expanded`) and collapsible `#sidebarTrainingSteps.sidebar-subnav` listing all 8 real steps (`1. Seeing Model`–`8. Load Bundle`, clickable directly, with `.has-active-child` on `#tab-btn-training` when viewing a step screen), and `#tab-btn-settings` (`Settings`, `#sidebarSettingsDot.nav-dirty-dot.hidden`). Active tabs use solid `--color-accent-primary` with `--color-ink-on-accent` text and `--radius-xs` (`4px`). There is no sliding pill indicator element.
  - Middle `.sidebar-summary` with top hairline: Workspace Summary rows for Videos (`#sidebarVideoCount`), Rep Labels (`#sidebarLabelCount`), Seeing Model (`#sidebarModelName.summary-truncate`), and Trained Model (`#sidebarBundleState.summary-truncate`, `"Ready"` when `state.bundleLoaded` else `"Not trained"`).
  - Pinned `.sidebar-footer` (`margin-top: auto`, top hairline): lock icon + `Local only` label (`.privacy-badge`, `.privacy-label`) with `title="Local only · Zero uploads"`. There is no theme toggle.
  - **Collapsed rail (`.app-shell.sidebar-collapsed`, `@media (min-width: 960px)`):** toggled by `#btnToggleSidebar` or global `Ctrl+B` / `Cmd+B` and persisted in `localStorage` under `motions-sidebar-collapsed`. The shell grid becomes `56px minmax(0, 1fr)` (`.app-sidebar` width `56px`); `.sidebar-brand-text`, `.sidebar-summary`, `.tab-label`, `.nav-kbd`, `.nav-badge`, `.privacy-label`, `#btnToggleTrainingSteps`, and `#sidebarTrainingSteps` are hidden, and `#tab-btn-testing`, `#tab-btn-training`, and `#tab-btn-settings` remain as centered `36px × 36px` icon buttons; when the collapsed rail is on `Training` (`[data-view="training"]`) `#tab-btn-training` takes the solid active fill. `.sidebar-header` and `.sidebar-footer` center their remaining icon/button, and `#sidebarSettingsDot` sits as a `6px` dot at `top: 6px; right: 6px;` so unsaved settings remain visible.
- **Main area (`.app-main`)**: `display: flex; flex-direction: column; min-width: 0; min-height: 0; overflow: hidden;`.
  - `.page` is `display: none` when inactive. `.page.active` is `display: flex; flex-direction: column; flex: 1; min-height: 0; min-width: 0; overflow: hidden;`.
  - Each page begins with a pinned `44px` `.window-toolbar` (`--color-surface-panel` fill, bottom hairline, `padding: 6px 16px; min-height: 44px;`, `flex-shrink: 0`). Between `960px` and `1200px` the testing, training, and labeling toolbars wrap cleanly to two rows (`height: auto; min-height: 44px`) so labeled selects and sub-view switches never crush.
- **Bottom `.statusbar`**: `grid-column: 1 / -1; grid-row: 2; height: 26px;` on `--color-ground-canvas` with top hairline. Left holds `#healthIndicator` (`#healthDot` + `#healthText`), a hairline divider, and `Local only · On-device processing`. Right holds `Alt+1–4 Views · Ctrl+B Sidebar · Space Play/Stop · [ ] Mark Rep` in tabular mono.

### Four Docked Split-Pane Views (`Testing`, `Training › Pipeline`, `Training › Labeling`, `Settings`)
Zero floating rounded cards, zero drop shadows on docked panes, `border-radius: 0` on panes. Internal grouping uses `1px solid var(--color-border-subtle)` hairlines and tonal shifts (`panel` → `well`).

1. **Testing (`#panel-testing`)** — `.testing-workbench` (`minmax(0, 1fr) 356px`), trained-ONNX-first with streamlined playback and quick local upload:
   - Toolbar: `<h1>Testing</h1>` + `#trainedModelPill` (`No trained model` / `Trained model ready` / `Angle Rules`) + `#sessionPill` left; `Video` (`#sourceSelect`, auto-matching `#testExercise`), `Exercise` (`#testExercise`, populated dynamically from `GET /api/exercises` plus loaded bundle exercises so any profile/bundle exercise works with ONNX), `#btnQuickUploadVideo` (`Add Video`), and `#btnTogglePlay` (`Start` / `Stop`) right.
   - Left `.stage-pane`: full-bleed `#stageViewport` (with drag-and-drop `#stageDropHint`, `#localVideo`, `#overlayCanvas`, `#stageIdle` with `#btnStagePickFile`, `#btnTestingTryBaseline`, `#btnTestingGoTraining`, `#stageLoading`, `#notSureBanner`), docked `#stageError`, docked `#testingTransportBar` (`#btnTestPausePlay`, `#testScrubber`, `#testTimeReadout`, `#btnTestSpeed` `1×`/`0.5×`, `#btnTestLoop`, `#btnTestSkeleton`), and docked `.telemetry-dock` (4-step `.phase-rail` + 5-cell `.angles-row`).
   - Right `.inspector-pane` (`border-left` hairline, `overflow-y: auto`, `--color-surface-panel`): **Live Evaluation** (`#activeEngineTag`, KPIs, meter, phase/reference metadata, joint feedback, `#rubricCodeChecks` live code-fault verdicts, research disclaimer) plus a collapsible `<details id="testModelDetails">` **Model & Bundle** footer housing `#testEngine` (`Trained Model (ONNX)` / `Angle Rules (Baseline)`), read-only bundle `.env-list` rows, `#btnInspectorReloadBundle`, and `#btnInspectorGoTraining`.
2. **Training (`#panel-training`) — Transparent 8-Step Sidebar + 4-Stage/8-Step Overview (`ADR-029`) + Run-Aware Progress (`ADR-030`):**
   - **Overview (`#trViewOverview`, home screen):** Toolbar displays only `<h1>Training</h1>` left (plus `#wsTakeoverPill`, `#trAgentStatusBtn`, `#activityPillBtn`, `#btnToggleTechDetails` right). Top strip (`Training Pipeline · 4 Stages · 8 Steps`, `#trRunPill` showing `Run N`, `#trOverallPill` showing progress/remaining steps or completion, `#trPipelineHint` surfacing change reasons and live Testing run) renders 4 connected horizontal stage cards (`01 · Inputs · Steps 1–2` → `02 · Prep · Steps 3–5` → `03 · Review · Step 6` → `04 · Model · Steps 7–8`) with vertical-tick percentage meters (`scaleX`) and every numbered step listed inline as a clickable row with mutually exclusive `working` / `error` / `done` / `reused` / `warn` / `target` states so carried-over steps visually recede instead of staying stuck bright green in Run 2+. Lower split pairs two dynamic `Agent Reports` cards (pointing directly to exact numbered steps and active run number) and a 5-row `Recent Agent Activity` ledger (`Stage / Step`) with the docked right-hand `Instruct Your AI Agent` rail (copyable MCP prompt, 5 preset chips — full-row First-time setup, Import dataset, Prep dots & splits, Label pending reps, Train & export — and 2 direct step shortcuts; no hidden 8-check accordion). Empty workspaces auto-select First-time setup. Every Overview, per-step, full-pipeline, and Experiment-line handoff uses one capped (1,400-character) session/line/next-action context with task-specific facts; full reports stay on demand (`ADR-046`).
   - **8 dedicated step screens (`#trViewStep`):** Clicking any step in the left sidebar `#sidebarTrainingSteps` or in Overview swaps the toolbar to `← Overview / <Stage> · Step N of 8 · <Name>` with `‹`/`›` step pager buttons (`#trPrevStepBtn`, `#trNextStepBtn`). Inside `#pipelineStage` sit the pinned `.step-ws-head` (`#stageStepKicker`, `#outputNodePill`, `#outputNodeTitle`, `#theaterActions`, `#stageStepSub`, `.step-ws-status-row`), pinned `#stepJobStrip` (above `#trViewOverview`/`#trViewStep`) & `#wsFeedbackRow`, and one scrolling `.step-ws-scroll` holding `#theaterBody` (`buildStep1Body`–`buildStep8Body`) plus verbatim `#step6LabelingStage` and un-hidden `#step6FooterNavMount` on Step 6. `Ask AI agent` opens the slide-over `#agentHandoffDrawer` with the same lean, line-scoped context as Overview; `Do this step myself` / `Manual controls` opens the slide-over `#stepTakeoverDrawer`, so neither pushes the step workspace down. The Experiment line selector beside the step kicker/Overview header is a quiet inline control with muted `Line` caption, truncated line title, small colored status dot and rotating chevron (`#adrLineButtonOverview` / `#adrLineButtonStep`). Clicking another Training session in the sidebar popover opens that session's own sibling engine (`POST /api/training-sessions/{id}/open`) and navigates the same tab to it without stopping the current engine. The Experiment line drawer (`#experimentLineDrawer`) is organized into an accent summary hero, compact Goal & working brief card, structured Data drift card, Runs cards, Decisions cards and Lifecycle card. Step 7 uses compact accelerator status cards (dot + label + one short fix line + `Try again`/`Fix GPU setup`, full detail in tooltip), a `Fresh` / `Continue` / `Combine` strategy toggle, and a pinned right-stage segmented tab bar (`Benchmark` default | `Run history` with count | `Methods & tags` holding the two-card grid) so the right-stage sections are no longer stacked. Step 8 places the full-width rollback card first, then a 3-column "What's inside bundle/" file-card grid; `Open Run History` deep-links to Step 7's Run history tab. Step 6's header marks manual scoring as `Mark Rep on Raw Clip` (no duplicate button inside the takeover drawer). Step 1 merges installed and downloadable models into one deduplicated grid with one `Register Custom ONNX` button; Steps 2 (`Videos`) and 3 (`Body Dots`) are table-first (with Step 3 showing per-clip frame count, mean confidence bar, low-confidence frame %, and active SHA-256 match) and open the shared slide-over `#clipInspectorDrawer` (`Video` mode or `Skeleton` mode with clickable frame-confidence timeline strip, `Best frame`/`Worst frame` jump buttons, and auto-seek past blank intro frames) on row click.
   - **Step 7 Instrument Split (`#pipelineStage[data-station="trained"]`, `ADR-031`):** Toolbar stays one `44px` row (`#panel-training[data-station="trained"]`); `.step-ws-head` compacts to a 2-row grid (~71px) with `#outputNodePill` + `#outputNodeTitle` left and `#theaterActions` (`Ask AI agent`, `Do this step myself` only) right, concise `#stageStepSub` + `.step-ws-status-row` on row 2; `Ask AI agent` opens the slide-over `#agentHandoffDrawer` and takeover controls open `#stepTakeoverDrawer`. `#theaterBody` hosts `.ws7-split`: on desktop (`>=960px`) a `288px minmax(0, 1fr)` grid of independently scrolling `.ws7-dock` and `.ws7-stage-scroll` under a pinned `.ws-footer-nav` (stacks vertically below `960px`). Left dock: `#wsTrainOptionsForm` (`#wsTrainEpochs` + `.ws7-preset` chips `6`/`12`/`24`, `Training device` `#wsTrainDevice` select — `Auto (recommended)` / `CPU only` / `CUDA (NVIDIA GPU)` / `Metal (Apple GPU)`, persisted in `state.step7Device` and sent as `device` on `POST /api/jobs/train`, `#wsTrainForcePromote` with live `#ws7RuleNote`, full-width `#ws7TrainBtn` primary CTA next to settings), an accelerator status line (`#ws7AcceleratorBox` / `#ws7AccelLine` rendering the server `accelerator.label` verbatim) with `#ws7AcceleratorWarning` + `Try again` / `Fix GPU setup` when the accelerator is detected but not usable and `#ws7GpuJobWarning` when a train job carries `stats.gpu_warning`, collapsible `<details>` readiness gates (`4/4 ready` summary; auto-open with Fix buttons when failing), live champion data deltas + `Labels by exercise` table/coverage caution, and during active `train_benchmark` jobs swaps to `#ws7LivePanel` (4-stage checklist, `scaleX` progress bar, evaluations counter, `.console.ws7-console` log tail, `Logs` and takeover/ownership-gated `Cancel`; generic `#stepJobStrip` stays hidden for running Step 7 jobs and appears for failures). Right stage: `Benchmark` section with `.subview-switch` label-budget filter (`100%`/`50%`/`25%`/`All` grouped) and `#ws7BenchSource` per-run report `<select>` (uses existing `GET /api/runs/{id}`), contender rows (`.ws7-cand`) with `scaleX` meter bars (`--color-accent-bright` on `Selected` winner only, `--color-border-strong` on others), `Baseline · rules` Angle Rules reference, 4 sub-metrics (`Rep MAE` muted, never in score), a dynamic 50%-label efficiency strip, and `Run history` cards (live pinned first, `Live`/`Superseded`/`Archived` badges, run `device` badge in the title line when present, `Device used` / `Accelerator` rows in expanded details, deltas, `Promote` rollback, `Details` expand, and takeover-only two-click `Delete`).
   - Drawers (`#activityDrawer`, `#techDetailsPanel` titled **Agent Tools**, `#calibrationDrawer`, `#clipInspectorDrawer`) slide from the right edge over `#studioDrawerBackdrop` (dismissed on click-outside or `Escape`). Step 6's **Exercise Profiles** list opens the centered `#exerciseProfileModal` JSON editor (Esc / backdrop / Close to dismiss).
3. **Settings (`#panel-settings`)** — `.settings-workbench` (`216px minmax(0, 1fr)`), single-category tabbed navigation:
   - Toolbar: `<h1>Settings</h1>` + contextual `#settingsDirtyBadge` left; contextual `#btnSettingsManualEdit` (`Manual Edit`), `#btnResetSettings`, and `#btnSaveSettings` right (hidden on `AI Agents & System` unless unsaved edits exist on another tab).
   - Left `.settings-nav` (`role="tablist"`): single-category tabs ordered human-first — `AI Agents & System` (`#pref-env`, default active), `Seeing Models` (`#pref-models`), `Trained Bundle` (`#pref-bundle`), `Detection & Safety` (`#pref-bridge`), and `Training & Labeling` (`#pref-tracker`), with `.pref-dirty-dot` indicators on form tabs.
   - Right `.settings-detail` (`overflow-y: auto`): contextual `#settingsLockBanner` (hidden on `AI Agents & System`), `#settingsBanner`, and `.settings-detail-inner` (`max-width: 820px`) displaying only the active category.
   - **Form topology (strict):** `#pref-env` and `#pref-models` (containing `<form id="registerModelForm">`) live **outside** `<form id="settingsForm">`; `#pref-bundle`, `#pref-bridge`, and `#pref-tracker` (with low-level tracker settings folded inside `<details class="pref-advanced">`) live inside `<form id="settingsForm">`. A `<form>` is never nested inside another `<form>`.

### Zero-Overflow Scrolling Rule
Every flex or grid ancestor between `.app-shell` (`100dvh`) and an independently scrolling pane (`.inspector-pane`, `.workflow-pane`, `.labeling-workbench`, `.settings-detail`, `#jobLogs`, `.training-stepper` on short viewports) **must** carry both `min-height: 0` and `min-width: 0`. Omitting either allows content to blow out the bounded viewport.

### Below `960px` Fallback
Below `960px` the shell reverts to a vertical document flow: `.app-shell` becomes a column flex container with natural height, `.sidebar-nav` becomes a wrapping horizontal row of `36px`-high tabs, and `#pipelineSpine` becomes a single compact horizontal scrolling strip of 8 step cards (group labels and spine connectors hidden, agent footer hidden) directly above the step workspace (declared at the end of `styles.css` so base `.sidebar-nav` rules cannot override `flex-direction: row`), `.testing-workbench`, `.training-workbench`, `.labeling-workbench`, `.settings-workbench`, and `.pipeline-studio-shell` collapse to a single column (`minmax(0, 1fr)`), inner panes stop independently scrolling (`overflow: visible`), and the video stages retain a `4 / 3` aspect ratio. Below `600px`, `.pref-row` rows stack their `136px` controls to full width and Training `.ws-col-*` grid fields stack to full width.

## Elevation & Depth
Depth is expressed through tonal steps (`ground-canvas` `#171614` → `surface-panel` `#1e1c1a` → `surface-well` `#262421` → `surface-hover` `#302d29`) and `1px` hairline borders (`#332f2a` subtle, `#4d4740` strong), not card shadows or outer margins between cards.

- **Docked surfaces:** `box-shadow: none`, `border-radius: 0`, hairline `1px` dividers.
- **Transient toasts only:** `.toast` may use a soft ambient shadow (`--toast-shadow` built with `color-mix` from `--color-stage-charcoal`) and `--radius-md` (`8px`) floating above the bottom-right corner (`bottom: 38px`, clearing the `26px` status bar).
- **Borders:** Banners and status pills use complete `1px` borders on all four sides. Never use a one-sided colored stripe on a rounded box.

## Shapes
Only these radii exist in the system:
- **`4px` (`--radius-xs`)**: tabs, buttons, inputs/selects, phase steps, angle cells, KPI wells, chips inside segmented groups, small banners, table frames, icon buttons.
- **`6px` (`--radius-sm`)**: segmented quality container, toolbar `.subview-switch`, `"NOT SURE"` banner.
- **`8px` (`--radius-md`)**: floating toast notifications.
- **`999px` (`--radius-pill`)**: status/session pills, count badges, nav badges, chips, meter/progress tracks, scrollbar thumbs.
- **`0`**: docked panes, section dividers, docked progress track, docked `#stageError` / `#labelStageError` strips, `.label-transport-dock` timeline bar, and `#jobLogs` console.
- **`50%`**: circular dots only (`#healthDot`, `#sidebarSettingsDot`, `.stepper-dot`, `.spinner`).

## Components
- **Primary Button (`button-primary`):** `--color-accent-primary` fill and border, `--color-ink-on-accent` text, `4px` radius. Hover `--color-accent-hover`; `:active:not(:disabled)` `--color-accent-deep`. Disabled state uses `opacity: 0.45` and `cursor: not-allowed` — never shrink transforms on press.
- **Secondary Button (`button-secondary`):** `--color-surface-well` fill, `--color-border-subtle` border, `--color-ink-primary` text; hover `--color-surface-hover` fill with `--color-border-strong` border.
- **Input / Select (`input-field`):** Always paired with a `<label>`, `--color-surface-panel` background, `1px solid var(--color-border-subtle)` border, `--color-ink-secondary` placeholder, `--color-accent-bright` caret, and `2px` `--color-accent-bright` focus ring. Checkboxes use `accent-color: var(--color-accent-primary)`. Native popups honor dark mode via `color-scheme`.
- **Sidebar Tabs:** Non-active top-level tabs (`Testing`, `Training`, `Settings`) use `--color-stage-muted` icons/text on transparent background over the dark rail. Active `.tab.active` uses solid `--color-accent-primary` and `--color-ink-on-accent` text, `4px` radius, and compact keycap/badge children styled in `--color-accent-deep`. Collapsing hides `.nav-badge` children and keeps Testing, Training, and Settings centered as `36px × 36px` icon buttons.
- **Training Step Status Badges (honest, non-alarmist):** `Done` uses `.badge.ok`; `Working`/`Reviewing`/`Queued` uses `.badge.working` with `.mini-spinner`; `Up next` uses `.badge.accent` (current pipeline target only); `Ready` and `Not started` use quiet `.badge.neutral` (never yellow `warn` for future prerequisites); `.badge.warn` is reserved for genuine human-attention states (`Needs review` on disputed labels, `No reps found` after rep detection ran); `.badge.error` is reserved for actual failed background jobs (`Run failed`) or split leakage (`Leakage`), not failed precondition clicks.
- **Per-Step Takeover & Two-Click Confirm:** `.takeover-btn[aria-pressed="true"]` switches to `--color-accent-tint` fill with `--color-accent-deep` border and `--color-accent-ink` text (never yellow caution). Inline destructive confirmations (`Lock Test Split`, `Delete` clip/run) swap button text and apply `.btn.is-confirming` (alert tint/border/ink) for 4.5s on first click and execute only on second click. Toasts never use browser dialogs and are capped at 3 stacked items in `#toastRegion`.
- **Sidebar Collapse Button (`#btnToggleSidebar.sidebar-collapse-btn`):** Quiet `28px` icon button in `.sidebar-header`, kept `display: inline-flex` at `>= 960px` so it stays visible on the desktop rail and is never overridden by `display: none`. Shows an authored sidebar-panel SVG; `aria-expanded`, `aria-label`, and `title` update between `Collapse sidebar (Ctrl+B)` and `Expand sidebar (Ctrl+B)`. Hover is gated to fine pointers; `:active` uses `--color-surface-hover` fill and `--color-border-strong` border.
- **Trained Model Gate & Bundle Inspector:** `#trainedModelPill` and `#sidebarBundleState` mirror `GET /api/health` (`bundle_loaded`, `bundle_info`). In `#panel-testing`, `#testingGateActions` (`#btnTestingGoTraining`, `#btnTestingReloadBundle`) appears inside `#stageIdle` only when `!state.bundleLoaded && testEngine === "onnx"`, and Start Session shows the explicit "No trained ONNX judging bundle is loaded…" `#stageError` instead of silently falling back. The **Trained Model Bundle** inspector section uses read-only `.env-list` rows (`#testBundleStatus`, `#testBundleVersion`, `#testBundleFile`, `#testBundleSkeleton`) and `#btnInspectorReloadBundle` / `#btnInspectorGoTraining`; bundle reload reuses `POST /api/bundle/load`, refreshes health, and reports a toast.
- **Label Clip Timeline & Overlay:** `#labelStageViewport` mirrors the video stage with `#labelVideo`, `#labelOverlayCanvas`, `#labelStageIdle`, and `#labelStageLoading`. The docked `.label-transport-dock` holds `#btnLabelTogglePlay`, the timeline wrap (`#labelTimelineTrack` with `#labelTimelineSaved` good/needs-work segments, `#labelTimelineMarked` marked-range band, `#labelTimelinePlayhead`, plus `#labelScrubber` `input[type="range"]` on `accent-color: var(--color-accent-bright)`), `#labelTimeReadout`, and `.transport-toggles` (`#btnLabelSpeed` 1×/0.5×/0.25×, `#btnLabelLoop`, `#btnLabelSkeleton` overlay toggle, both `.is-following` when active). The header `#labelExercise` is a free-text `<input>` with `<datalist id="labelExerciseOptions">` populated from `GET /api/exercises` (never forcing a clip's exercise to `squat`). The right inspector holds the large `#btnMarkStart`/`#btnMarkEnd` buttons with a live `#markRangeState` hint, `#btnGood`/`#btnNeedsWork`, rubric-optional fault checklist (`#labelRubricFaults` with `#labelRubricVersion`/`#labelFaultCount` answered counter and `#labelRubricHint`), `#labelNotes`, and `#btnSaveLabel`. A `Saved reps on this clip` list (`#clipSavedLabels`) seeks on click and deletes in place. `[ ]` and Space mirror `#btnMarkStart`, `#btnMarkEnd`, and `#btnLabelTogglePlay`. Any imported clip streams even without a dot table, while extracted dots draw skeleton overlays on the canvas (hidden while `#btnLabelSkeleton` is off). `#labelStageError` docks below the stage like `#stageError`.
  - **Downloadable Seeing Models (`#downloadableModelsList`):** Each `.model-row.model-download-row` shows name, `Apache-2.0` badge (`.badge.ok`), mono size badge, `.model-desc` description, and either a `Downloaded` badge or a primary `Download` button (`Downloading...`, disabled while that download runs; other download buttons disable while a download job is active). Active installed models get `#activeModelRow` selector styling `.model-select` (`200px` control) and a `.badge.accent` Active badge (or a secondary `Use` button) in `#modelsList`. `#modelDownloadWrap` is a recessed `.download-progress-wrap` with `.download-progress-head` and a docked `.progress-track`/`.progress-fill` (`scaleX`) mirrored into the Activity Log (`#jobLogs`, `#jobProgress`, `#jobStatusBadge`). Training Step 1 renders its own full-width `.ws-model-option` cards (`data-ws-action="download-model"` and `use-model`) and mirrors live download progress in `#stepJobStrip`.
- **Telemetry Dock:** Four `.phase-step` cells in `--color-surface-well`; `.phase-step.active` switches to `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text. Five `.angle-cell` wells display mono tabular angles.
- **Segmented Quality & Fault Checklist:** `.seg-btn.active[data-q="good"]` uses pass tint/border/ink; `[data-q="needs_work"]` uses caution tint/border/ink. The Step 6 manual rubric checklist renders `.manual-fault` cards showing each rubric fault title and its `code`/`llm` decider badge above a 3-way `.manual-fault-seg` segmented control (`—` Unanswered by default, `Yes`, `No`); answered `Yes`/`No` `.seg-btn` buttons use `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text (while active `—` stays neutral `--color-surface-hover`), and answered cards gain `.is-answered` (`--color-border-strong` border). Only answered faults are saved. When the exercise has no rubric, `#labelRubricFaults` renders `.manual-no-rubric` explaining that Good/Needs Work + notes are saved without per-fault verdicts.
- **Tables:** Full-width collapsed hairline tables with `--color-surface-well` `th` headers, `--color-surface-hover` row hover (gated by hover capability), mono tabular `.num` columns, and `.best-val` cells in `--color-accent-bright`.
- **Inline Banners & Toasts:** Full `1px` borders in info/well or semantic pass/caution/alert tint+ink pairs. Toasts appear bottom-right above the status bar, transition opacity/transform/visibility smoothly, and never use blocking dialogs.
- **ADR-035 Slice 1A Inspector Components:** `.rubric-code-checks` / `.code-check-row` render Testing live `rubric_code_faults` with fault title/id, reason, and a verdict badge (`pass` `.badge.ok`, `flagged` `.badge.error`, `cant_tell` `.badge.warn`). Step 5 adds `.ws-rep-cap-badge` for `segment_kind` cards, `.ws-inspect-grid` / `.ws-inspect-img` / `.ws-inspect-metrics` for custom-range keyframes and metrics, and `.ws-signal-svg` (`.ws-signal-axis`, `.ws-signal-line` in `--color-accent-bright`) with `.ws-signal-stats` for signal previews. Step 6 adds `.ws-profile-list` / `.ws-profile-row` (exercise id, title, segmentation mode and profile source badges) and the reusable `.ws-modal-backdrop` / `.ws-modal` / `.ws-modal-head` / `.ws-modal-body` / `.ws-modal-foot` / `.ws-modal-json` JSON editor dialog (non-blocking, Step 6 takeover-gated with two-click confirm). All use `--color-*` tokens and the five-size type scale.
- **Local Machine Readiness Accelerator & Python Setup (Settings › AI Agents & System):** The always-visible GPU accelerator row (`#envGpuRow`) renders the server-built `accelerator.label` verbatim in `#envGpuState` (never claiming usable unless `accelerator.state` is `"usable"`), plain `accelerator.detail` / `setup_warning` / self-test + torch build info in `#envGpuDetail`, a `Try again` button (`#btnAcceleratorRecheck`, `POST /api/environment/accelerator/check`) and an `Apply GPU fix` button (`#btnAcceleratorFix`, shown only for a `setup_python` fix). Compact `.python-setup-options` selectors (`#envSetupCuda`, `#envSetupCudaChannel`, `#envSetupRecreate`, `#envSetupAllowDowngrade`) drive the shared `runPythonSetup` helper used by every setup/fix path (polling `#pythonSetupProgress*`, then automatic accelerator re-check + health refresh on success). A downgrade stop shows inline `#pythonDowngradeConfirmWrap` (`#pythonDowngradeConfirmText`, `Install older GPU build anyway` / `Keep CPU`) — never a browser dialog.
- **ADR-035 Slice 2 + 3 Components:** `.named-faults-list` / `.named-fault-card` (`named-fault-head`, `named-fault-id`, `named-fault-meter`, `named-fault-prob`) render custom ONNX `named_faults` in Testing; the calm `.ws-research-badge` marks `external:` dot tables and research-only runs. Step 7 adds `.ws7-method-details` / `.ws7-method-body` / `.ws7-method-config` (`ws7-method-error`, `ws7-val-chip`, `ws7-val-inline`), `.ws7-method-chips` / `.ws7-method-chip` (`ws7-method-sha`) for the read-only method preview modal, and `.ws7-subhead-row` / `.ws7-tag-table` for the Score-by-tag table. `.reg-json-input` styles optional `joint_map` JSON inputs in advanced registration `<details>`. All use `--color-*` tokens and the five-size type scale.

## Motion, Interaction & Accessibility
- **Hover gating:** Every `:hover` rule in `ui/styles.css` lives inside `@media (hover: hover) and (pointer: fine)`. Touch and coarse-pointer devices never receive stuck hover fills.
- **Easing:** Only compositor-friendly properties transition (`background-color`, `border-color`, `color`, `opacity`, `transform`, `visibility`) with `var(--ease-out)` (`cubic-bezier(0.23, 1, 0.32, 1)`) or `linear` for progress bars. Progress bars animate `transform: scaleX(...)` (`transform-origin: left center`), never width.
- **Reduced motion:** `@media (prefers-reduced-motion: reduce)` strips non-essential transforms and movement, disables `.app-shell` grid-template-columns transition (and spinner/skeleton animations), reduces `.subview-btn` and other controls to `100ms` color transitions, and reduces notices/toasts to brief `100ms` opacity/visibility transitions. Progress fill `scaleX` values remain intact (`transition: none`).
- **Selection behavior:** Window chrome (`.app-sidebar`, `.sidebar-nav`, `.window-toolbar`, `.statusbar`, buttons, tabs, chips, labels, badges) has `user-select: none` (plus `-webkit-user-select: none`). Inputs, selects, tables, log/pre blocks, and prose paragraphs explicitly have `user-select: text`.
- **DOM stability & preserved hooks for `app.js`:** Dynamic Training panels use `data-sig` signatures so `innerHTML` is replaced only when structural data changes; job/activity events update text, `disabled`, and `scaleX` transforms in place (`#jobProgress`, `#wsJobStripFill`, `.spine-progress-fill`, `#trainingProgressSegments` classes, `.hidden`, `.spine-item.is-selected/.is-done/.is-working/.is-target`, `aria-current="step"`, `aria-pressed` on `.takeover-btn` and `#btnFollowLive`). Step 6 DOM hooks keep `#step6LabelingStage`, `#step6QueueView`, `#labelStatusFilters`, `qsTotal`–`qsGold`, `#labelQueueProgress`, `#labelQueuePct`, `#repBrowserList`, `#repDetailContent`, `#labelManualOverridePanel`, `#labelVideo`, `#labelOverlayCanvas`, `#labelScrubber`/`#labelTimeReadout`, `#labelTimelineTrack`/`#labelTimelineSaved`/`#labelTimelineMarked`/`#labelTimelinePlayhead`, `#btnLabelSpeed`/`#btnLabelLoop`/`#btnLabelSkeleton`, `#btnMarkStart`/`#btnMarkEnd`, `#btnGood`/`#btnNeedsWork` `.active[data-q]`, `#labelExercise`/`#labelExerciseOptions`, `#labelRubricFaults`/`#labelRubricHint`, `#clipSavedLabels`, and the hidden legacy anchor block at the bottom of `#panel-training`. Playback isolation stops Testing playback when leaving `#testing` and stops label playback when leaving `#training` or switching away from Step 6.
- **Keyboard shortcuts and hashes:** `Alt+1` Testing, `Alt+2` Training, `Alt+3`/`Alt+4` Settings; `Ctrl+B` / `Cmd+B` toggles the sidebar; `Space` toggles `#btnTogglePlay` on Testing and `#btnLabelTogglePlay` when viewing Step 6's manual clip scorer; `[` / `]` mark rep start/end in that scorer; `Enter` submits option forms (`wsSplitOptionsForm`, `wsRepOptionsForm`, `wsTrainOptionsForm`); ArrowUp/ArrowDown on the spine navigates steps; `Escape` closes open Training drawers; `Ctrl+S` / `Cmd+S` saves on Settings. Supported hashes: `#testing`, `#training`, `#training/<stepId>` (`seeing_model`, `videos`, `dots`, `splits`, `reps`, `labels`, `trained`, `bundle`), `#labeling` and `#training/labeling` (both open Step 6), and `#settings`.

## Do's and Don'ts
### Do:
- **Do** keep `:root` as the single dark-only palette; never add alternate theme palettes or a theme toggle.
- **Do** declare every hex value in both `DESIGN.md` frontmatter `colors:` and CSS custom properties, using `var(--color-*)` everywhere else.
- **Do** restrict `font-size` to `12px`, `13px`, `14px`, `15px`, `24px` and `border-radius` to the four radius tokens plus `0` and `50%`.
- **Do** self-host `IBM Plex Sans` and `IBM Plex Mono` from `ui/fonts/` with zero network requests and tabular numerals on measurements.
- **Do** author crisp inline `<svg>` icons (`stroke="currentColor"` or `fill="currentColor"`, `aria-hidden="true"`) for every icon, and put text labels beside or inside buttons where helpful.
- **Do** give every independently scrolling pane's flex/grid ancestors `min-height: 0; min-width: 0;`.

### Don't:
- **Don't** load any typeface other than self-hosted IBM Plex Sans and IBM Plex Mono, or introduce off-scale font sizes.
- **Don't** use catch-all property transitions, accelerating entrance curves, zero-scale pop-in entrances, or press-shrink transforms on buttons.
- **Don't** use browser blocking alert dialogs; use inline error banners (`#labelError`, `#importError`, `#modelError`, `#stageError`, `#labelStageError`) and the `#toastRegion` stack.
- **Don't** place clinician rep-scoring controls inside Testing, and never silently fall back from ONNX to Angle Rules when the trained bundle is missing.
- **Don't** substitute emoji or Unicode symbols for icons; use authored inline SVG geometry.
- **Don't** nest `<form>` elements or place `#registerModelForm` inside `#settingsForm`.
- **Do** keep `Testing`, `Training`, and `Settings` as consistent docked hairline split panes on `--color-ground-canvas` / `--color-surface-panel` (reserving `--color-stage-charcoal` strictly for `<video>` stages and `#jobLogs`).
- **Don't** add one-sided colored bars on rounded cards or restore a sliding tab indicator span.
- **Don't** display a numeric quality score while deterministic `"NOT SURE"` flags are active.
