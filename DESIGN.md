---
name: motions Local Workbench
description: Dark-only native desktop clinical gait studio with burnt amber accents, a collapsible 224px/56px app rail, a three-view hierarchy (Testing, Training, Settings), trained-ONNX-first movement evaluation, downloadable Apache-2.0 seeing models, and a Hub + Drill-Down Training Supervisor Hub (Overview home with a 4-stage flowing pipeline strip & vertical-tick meters, drilling into Dataset, Review, and Models via `← Overview / [Dataset · Review · Models]`).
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
- Three-view navigation hierarchy: **Testing** (`#testing`, `Alt+1`) evaluates movement with the trained ONNX model by default, **Training** (`#training`, `Alt+2`; `#labeling` routes directly to Review and `#training/<stepId>` deep-links any step) opens on the **Overview** supervisor hub and drills into **Dataset**, **Review**, or **Models** via a two-tier `← Overview / [Dataset · Review · Models]` workspace bar, and **Settings** (`#settings`, `Alt+3`) owns preferences, MCP setup, and model registration.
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
  - Vertical `role="tablist"` `.sidebar-nav` (`aria-orientation="vertical"`): three top-level `.tab` buttons with authored `16px` SVG icons and `title` tooltips. Each label is wrapped in `.tab-label` so it hides cleanly when collapsed: `#tab-btn-testing` (`Testing`, `<kbd class="nav-kbd">1</kbd>`), `#tab-btn-training` (`Training`, `#sidebarTrainingLiveDot`, `<span class="nav-badge" id="sidebarTrainingBadge">0/8</span>`), and `#tab-btn-settings` (`Settings`, `#sidebarSettingsDot.nav-dirty-dot.hidden`). Active tabs use solid `--color-accent-primary` with `--color-ink-on-accent` text and `--radius-xs` (`4px`). There is no sliding pill indicator element and no nested sidebar subnav.
  - Middle `.sidebar-summary` with top hairline: Workspace Summary rows for Videos (`#sidebarVideoCount`), Rep Labels (`#sidebarLabelCount`), Seeing Model (`#sidebarModelName.summary-truncate`), and Trained Model (`#sidebarBundleState.summary-truncate`, `"Ready"` when `state.bundleLoaded` else `"Not trained"`).
  - Pinned `.sidebar-footer` (`margin-top: auto`, top hairline): lock icon + `Local only` label (`.privacy-badge`, `.privacy-label`) with `title="Local only · Zero uploads"`. There is no theme toggle.
  - **Collapsed rail (`.app-shell.sidebar-collapsed`, `@media (min-width: 960px)`):** toggled by `#btnToggleSidebar` or global `Ctrl+B` / `Cmd+B` and persisted in `localStorage` under `motions-sidebar-collapsed`. The shell grid becomes `56px minmax(0, 1fr)` (`.app-sidebar` width `56px`); `.sidebar-brand-text`, `.sidebar-summary`, `.tab-label`, `.nav-kbd`, `.nav-badge`, and `.privacy-label` are hidden, and `#tab-btn-testing`, `#tab-btn-training`, and `#tab-btn-settings` remain as centered `36px × 36px` icon buttons; when the collapsed rail is on `Training` (`[data-view="training"]`) `#tab-btn-training` takes the solid active fill. `.sidebar-header` and `.sidebar-footer` center their remaining icon/button, and `#sidebarSettingsDot` sits as a `6px` dot at `top: 6px; right: 6px;` so unsaved settings remain visible.
- **Main area (`.app-main`)**: `display: flex; flex-direction: column; min-width: 0; min-height: 0; overflow: hidden;`.
  - `.page` is `display: none` when inactive. `.page.active` is `display: flex; flex-direction: column; flex: 1; min-height: 0; min-width: 0; overflow: hidden;`.
  - Each page begins with a pinned `44px` `.window-toolbar` (`--color-surface-panel` fill, bottom hairline, `padding: 6px 16px; min-height: 44px;`, `flex-shrink: 0`). Between `960px` and `1200px` the testing, training, and labeling toolbars wrap cleanly to two rows (`height: auto; min-height: 44px`) so labeled selects and sub-view switches never crush.
- **Bottom `.statusbar`**: `grid-column: 1 / -1; grid-row: 2; height: 26px;` on `--color-ground-canvas` with top hairline. Left holds `#healthIndicator` (`#healthDot` + `#healthText`), a hairline divider, and `Local only · On-device processing`. Right holds `Alt+1–4 Views · Ctrl+B Sidebar · Space Play/Stop · [ ] Mark Rep` in tabular mono.

### Four Docked Split-Pane Views (`Testing`, `Training › Pipeline`, `Training › Labeling`, `Settings`)
Zero floating rounded cards, zero drop shadows on docked panes, `border-radius: 0` on panes. Internal grouping uses `1px solid var(--color-border-subtle)` hairlines and tonal shifts (`panel` → `well`).

1. **Testing (`#panel-testing`)** — `.testing-workbench` (`minmax(0, 1fr) 356px`), trained-ONNX-first with streamlined playback and quick local upload:
   - Toolbar: `<h1>Testing</h1>` + `#trainedModelPill` (`No trained model` / `Trained model ready` / `Angle Rules`) + `#sessionPill` left; `Video` (`#sourceSelect`, auto-matching `#testExercise`), `Exercise` (`#testExercise`), `#btnQuickUploadVideo` (`Add Video`), and `#btnTogglePlay` (`Start` / `Stop`) right.
   - Left `.stage-pane`: full-bleed `#stageViewport` (with drag-and-drop `#stageDropHint`, `#localVideo`, `#overlayCanvas`, `#stageIdle` with `#btnStagePickFile`, `#btnTestingTryBaseline`, `#btnTestingGoTraining`, `#stageLoading`, `#notSureBanner`), docked `#stageError`, docked `#testingTransportBar` (`#btnTestPausePlay`, `#testScrubber`, `#testTimeReadout`, `#btnTestSpeed` `1×`/`0.5×`, `#btnTestLoop`, `#btnTestSkeleton`), and docked `.telemetry-dock` (4-step `.phase-rail` + 5-cell `.angles-row`).
   - Right `.inspector-pane` (`border-left` hairline, `overflow-y: auto`, `--color-surface-panel`): **Live Evaluation** (`#activeEngineTag`, KPIs, meter, phase/reference metadata, joint feedback, research disclaimer) plus a collapsible `<details id="testModelDetails">` **Model & Bundle** footer housing `#testEngine` (`Trained Model (ONNX)` / `Angle Rules (Baseline)`), read-only bundle `.env-list` rows, `#btnInspectorReloadBundle`, and `#btnInspectorGoTraining`.
2. **Training (`#panel-training`) — Agent-Led Step Workspace (`pipeline-studio-shell`):**
   - Toolbar (`44px`): `<h1>Training</h1>` + `#trainingProgressChip` (8 `.tp-seg` segment ticks + `#trainingProgressText` count) + `#wsTakeoverPill` (`badge accent hidden`, shown only when takeovers are active; click releases all) left; `#btnFollowLive` (`Auto-follow on/off` with status dot, true two-way toggle), `#activityPillBtn` (`Activity`/`Working` + dot + event count), and `#btnToggleTechDetails` (`Agent Tools`) right. There is **no global Manual Mode button or `#manualModeStrip` banner**.
   - Left `.pipeline-spine-pane` (`272px` on `--color-ground-canvas` with right hairline; `244px` below `1220px`): `.spine-overview` header + `#pipelineSpine` ordered list grouped into **Inputs**, **Dataset & Labels**, and **Model & Export** (`.spine-group` > `.spine-group-items`), plus pinned `.spine-agent-footer` (live connection dot/status, `Copy pipeline prompt`, `Connect agent`). Each `.spine-item` has a `26px` circular `.spine-node` (number, check, spinner, or failure icon), `.spine-title`, optional `.spine-tag` (`Next` for pipeline target, `Manual` for takeover, `Leak`/`Failed` for errors), `.spine-metric`, and in-progress `.spine-progress` bar. Within a group, hairline connectors join node centers; selected rows use `--color-accent-tint` + `--color-accent-deep` border. ArrowUp/ArrowDown moves between steps.
   - Right `.pipeline-stage-canvas` (`overflow: hidden` flex column, solid `--color-surface-panel`, full width — not a narrow left-aligned column):
     - Pinned `.step-ws-head` (`flex-shrink: 0`): plain mono uppercase `#stageStepKicker` (`STEP X OF 8 · GROUP`, not a pill) + status `#outputNodePill` + `#outputNodeTitle` (`15px` 600) on the left, and `#theaterActions` on the right (at most one primary step action, optional contextual secondary step action, `Ask AI agent`, and per-step `Do this step myself` toggle `.takeover-btn`). Below sit `#stageStepSub` (plain-English purpose), `.step-ws-status-row` (`#wsStepStatusDot`, `#wsStepStatusText`, and `#wsPrereqJump` `Go to Step N` button), `#wsFeedbackRow` (persistent inline action feedback), and `#agentHandoffPanel` (accent-tint callout with `.agent-handoff-prompt` mono block, `Copy prompt`, `Copy CLI command`, and MCP prompt name hint).
     - Pinned `#stepJobStrip` (shown only for a running job or latest failed job on the selected step: spinner, job title, % badge, progress track, last log line, `Logs & Activity` and conditional `Cancel`) and `#stepManualBox` (`.step-takeover-panel` on `--color-ground-canvas` with strong bottom hairline, `max-height: 44%` internal scroll — shown only when `isStepTakenOver(stationId)` is true).
     - `.step-ws-scroll` (`flex: 1; min-height: 0; overflow-y: auto`): `#theaterBody` plus embedded `#step6LabelingStage` on Step 6 and `#step6FooterNavMount` after it. All steps share `.ws-kpi-band` (4 flat hairline-separated KPI cells with `24px` mono `.ws-kpi-value` or `15px` `.text-val`), `.ws-section` / `.ws-section-head` docked sections with bottom hairlines (no floating rounded card canvases), `.ws-prereq-band` compact upstream/prerequisite rows, `.ws-footer-nav` Previous/Next bar, and `text-wrap: balance`/`pretty` on headings and prose.
     - **Per-step body topology:** Step 1 installed-model cards (`.ws-model-option` with `Use`/Active + SHA-256 prefix) and Apache-2.0 catalog download cards; Step 2 collapsible import form (`Upload File` with drag-and-drop + `Local Path` tabs, person/exercise/camera/licence/source fields) + video preview (`16/10` `.ws-video-frame` stage) + full-width clip table (`data-video-field` inline inputs in takeover); Step 3 dot preview `<video>` + `<canvas id="wsDotsCanvas">` skeleton overlay (solid `score>0.3`, hollow rings low-conf, omit `score=0`) + batch queue + `.ws-verify-grid` quality summary; Step 4 stacked `.ws-split-track` bar + legend + ratio form + person-grouped split table (+ per-clip override table in takeover); Step 5 run options + filterable `.ws-rep-grid` gallery linking to Step 6 + honest `No reps found` state with manual-labeling escape; Step 6 `.step6-summary-band` KPIs, `#step6AutolabelBar` batch form, single-row horizontally scrolling `#labelStatusFilters` pill strip (never wraps `Gold` onto a second line), `268px` filmstrip + full-width `.step6-detail-col` review grid, and manual clip scorer `#labelManualOverridePanel` when toggled; Step 7 run options + readiness `.ws-check-list` + three-contender cards before training (or benchmark table with `.best-val`) + Run History with Promote; Step 8 status band, structured `#wsBundleReportMount` verification grid, bundle-file contents explainer, and rollback shortcuts.
   - Drawers (`#activityDrawer`, `#techDetailsPanel` titled **Agent Tools**, `#calibrationDrawer`) slide from the right edge over `#studioDrawerBackdrop` (dismissed on click-outside or `Escape`). `#activityDrawer` keeps its top Active Job card (`Logs` + Cancel), `All`/`Jobs`/`Errors` filters, and independent `Paths` toggle. `#calibrationDrawer` has a footer with `calibrationApplyChk` and working `Run Calibration` button (`POST /api/label-tasks/calibrate`).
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
- **Label Clip Timeline & Overlay:** `#labelStageViewport` mirrors the video stage with `#labelVideo`, `#labelOverlayCanvas`, `#labelStageIdle`, and `#labelStageLoading`. The docked `.label-transport-dock` places `#labelScrubber` (`input[type="range"]` on `accent-color: var(--color-accent-bright)`) beside `#labelTimeReadout`; `[ ]` and Space mirror `#btnMarkStart`, `#btnMarkEnd`, and `#btnLabelTogglePlay`. Any imported clip streams even without a dot table, while extracted dots draw skeleton overlays on the canvas. `#labelStageError` docks below the stage like `#stageError`.
  - **Downloadable Seeing Models (`#downloadableModelsList`):** Each `.model-row.model-download-row` shows name, `Apache-2.0` badge (`.badge.ok`), mono size badge, `.model-desc` description, and either a `Downloaded` badge or a primary `Download` button (`Downloading...`, disabled while that download runs; other download buttons disable while a download job is active). Active installed models get `#activeModelRow` selector styling `.model-select` (`200px` control) and a `.badge.accent` Active badge (or a secondary `Use` button) in `#modelsList`. `#modelDownloadWrap` is a recessed `.download-progress-wrap` with `.download-progress-head` and a docked `.progress-track`/`.progress-fill` (`scaleX`) mirrored into the Activity Log (`#jobLogs`, `#jobProgress`, `#jobStatusBadge`). Training Step 1 renders its own full-width `.ws-model-option` cards (`data-ws-action="download-model"` and `use-model`) and mirrors live download progress in `#stepJobStrip`.
- **Telemetry Dock:** Four `.phase-step` cells in `--color-surface-well`; `.phase-step.active` switches to `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text. Five `.angle-cell` wells display mono tabular angles.
- **Segmented Quality & Fault Chips:** `.seg-btn.active[data-q="good"]` uses pass tint/border/ink; `[data-q="needs_work"]` uses caution tint/border/ink. Checked `.chip` inputs use `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text with visible keyboard focus rings.
- **Tables:** Full-width collapsed hairline tables with `--color-surface-well` `th` headers, `--color-surface-hover` row hover (gated by hover capability), mono tabular `.num` columns, and `.best-val` cells in `--color-accent-bright`.
- **Inline Banners & Toasts:** Full `1px` borders in info/well or semantic pass/caution/alert tint+ink pairs. Toasts appear bottom-right above the status bar, transition opacity/transform/visibility smoothly, and never use blocking dialogs.

## Motion, Interaction & Accessibility
- **Hover gating:** Every `:hover` rule in `ui/styles.css` lives inside `@media (hover: hover) and (pointer: fine)`. Touch and coarse-pointer devices never receive stuck hover fills.
- **Easing:** Only compositor-friendly properties transition (`background-color`, `border-color`, `color`, `opacity`, `transform`, `visibility`) with `var(--ease-out)` (`cubic-bezier(0.23, 1, 0.32, 1)`) or `linear` for progress bars. Progress bars animate `transform: scaleX(...)` (`transform-origin: left center`), never width.
- **Reduced motion:** `@media (prefers-reduced-motion: reduce)` strips non-essential transforms and movement, disables `.app-shell` grid-template-columns transition (and spinner/skeleton animations), reduces `.subview-btn` and other controls to `100ms` color transitions, and reduces notices/toasts to brief `100ms` opacity/visibility transitions. Progress fill `scaleX` values remain intact (`transition: none`).
- **Selection behavior:** Window chrome (`.app-sidebar`, `.sidebar-nav`, `.window-toolbar`, `.statusbar`, buttons, tabs, chips, labels, badges) has `user-select: none` (plus `-webkit-user-select: none`). Inputs, selects, tables, log/pre blocks, and prose paragraphs explicitly have `user-select: text`.
- **DOM stability & preserved hooks for `app.js`:** Dynamic Training panels use `data-sig` signatures so `innerHTML` is replaced only when structural data changes; job/activity events update text, `disabled`, and `scaleX` transforms in place (`#jobProgress`, `#wsJobStripFill`, `.spine-progress-fill`, `#trainingProgressSegments` classes, `.hidden`, `.spine-item.is-selected/.is-done/.is-working/.is-target`, `aria-current="step"`, `aria-pressed` on `.takeover-btn` and `#btnFollowLive`). Step 6 DOM hooks keep `#step6LabelingStage`, `#step6QueueView`, `#labelStatusFilters`, `qsTotal`–`qsGold`, `#labelQueueProgress`, `#labelQueuePct`, `#repBrowserList`, `#repDetailContent`, `#labelManualOverridePanel`, `#labelVideo`, `#labelOverlayCanvas`, `#btnGood`/`#btnNeedsWork` `.active[data-q]`, and the hidden legacy anchor block at the bottom of `#panel-training`. Playback isolation stops Testing playback when leaving `#testing` and stops label playback when leaving `#training` or switching away from Step 6.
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
