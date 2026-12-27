---
name: motions Local Workbench
description: Dark-only native desktop clinical gait studio with burnt amber accents, a collapsible 224px/56px app rail, a four-view hierarchy (Testing, Training › Pipeline, Training › Labeling, Settings), trained-ONNX-first movement evaluation, downloadable Apache-2.0 seeing models, and docked split-pane workspaces with a clip timeline for on-device labeling.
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
- Four-view navigation hierarchy: **Testing** (`#testing`) evaluates movement with the trained ONNX model by default, **Training › Pipeline** (`#training`) runs the 5-step workflow, **Training › Labeling** (`#labeling` / `#training/labeling`) holds clinician rep scoring and the clip timeline, and **Settings** (`#settings`) owns preferences and model registration.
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
  - Vertical `role="tablist"` `.sidebar-nav` (`aria-orientation="vertical"`): four-view hierarchy of `.tab` buttons with authored `16px` SVG icons and `title` tooltips. Each label is wrapped in `.tab-label` so it hides cleanly when collapsed. Top-level `#tab-btn-testing` (`Testing`, `<kbd class="nav-kbd">1</kbd>`), `#tab-btn-training` (`Training`, `<span class="nav-badge" id="sidebarTrainingBadge">0/5</span>`), and `#tab-btn-settings` (`Settings`, `#sidebarSettingsDot.nav-dirty-dot.hidden`) frame the rail. Directly below `#tab-btn-training` sits the nested `.sidebar-subnav` (indented with a `1px solid var(--color-border-subtle)` left guide line) holding `#tab-btn-pipeline` (`.tab.tab-sub`, `data-tab="training"`, `"Pipeline"`) and `#tab-btn-labeling` (`.tab.tab-sub`, `data-tab="labeling"`, authored `16px` tag SVG icon, `"Labeling"`, `#sidebarLabelBadge`). Active tabs use solid `--color-accent-primary` with `--color-ink-on-accent` text and `--radius-xs` (`4px`). On `#training`, `#tab-btn-pipeline` is active; on `#labeling`, `#tab-btn-training` carries `.has-active-child` (`--color-accent-tint` fill, `--color-accent-deep` border, `--color-accent-ink` text) so the parent–child relationship stays visible. There is no sliding pill indicator element.
  - Middle `.sidebar-summary` with top hairline: Workspace Summary rows for Videos (`#sidebarVideoCount`), Rep Labels (`#sidebarLabelCount`), Seeing Model (`#sidebarModelName.summary-truncate`), and Trained Model (`#sidebarBundleState.summary-truncate`, `"Ready"` when `state.bundleLoaded` else `"Not trained"`).
  - Pinned `.sidebar-footer` (`margin-top: auto`, top hairline): lock icon + `Local only` label (`.privacy-badge`, `.privacy-label`) with `title="Local only · Zero uploads"`. There is no theme toggle.
  - **Collapsed rail (`.app-shell.sidebar-collapsed`, `@media (min-width: 960px)`):** toggled by `#btnToggleSidebar` or global `Ctrl+B` / `Cmd+B` and persisted in `localStorage` under `motions-sidebar-collapsed`. The shell grid becomes `56px minmax(0, 1fr)` (`.app-sidebar` width `56px`); `.sidebar-brand-text`, `.sidebar-summary`, `.tab-label`, `.nav-kbd`, `.nav-badge`, and `.privacy-label` are hidden. The nested `.sidebar-subnav` drops its indent and guide line, duplicate `#tab-btn-pipeline` is hidden, and `#tab-btn-testing`, `#tab-btn-training`, `#tab-btn-labeling`, and `#tab-btn-settings` remain as centered `36px × 36px` icon buttons; when the collapsed rail is on `Training` (`[data-view="training"]`) `#tab-btn-training` takes the solid active fill. `.sidebar-header` and `.sidebar-footer` center their remaining icon/button, and `#sidebarSettingsDot` sits as a `6px` dot at `top: 6px; right: 6px;` so unsaved settings remain visible.
- **Main area (`.app-main`)**: `display: flex; flex-direction: column; min-width: 0; min-height: 0; overflow: hidden;`.
  - `.page` is `display: none` when inactive. `.page.active` is `display: flex; flex-direction: column; flex: 1; min-height: 0; min-width: 0; overflow: hidden;`.
  - Each page begins with a pinned `44px` `.window-toolbar` (`--color-surface-panel` fill, bottom hairline, `padding: 6px 16px; min-height: 44px;`, `flex-shrink: 0`). Between `960px` and `1200px` the testing, training, and labeling toolbars wrap cleanly to two rows (`height: auto; min-height: 44px`) so labeled selects and sub-view switches never crush.
- **Bottom `.statusbar`**: `grid-column: 1 / -1; grid-row: 2; height: 26px;` on `--color-ground-canvas` with top hairline. Left holds `#healthIndicator` (`#healthDot` + `#healthText`), a hairline divider, and `Local only · On-device processing`. Right holds `Alt+1–4 Views · Ctrl+B Sidebar · Space Play/Stop · [ ] Mark Rep` in tabular mono.

### Four Docked Split-Pane Views (`Testing`, `Training › Pipeline`, `Training › Labeling`, `Settings`)
Zero floating rounded cards, zero drop shadows on docked panes, `border-radius: 0` on panes. Internal grouping uses `1px solid var(--color-border-subtle)` hairlines and tonal shifts (`panel` → `well`).

1. **Testing (`#panel-testing`)** — `.testing-workbench` (`minmax(0, 1fr) 356px`), trained-ONNX-first with no clinician labeling clutter:
   - Toolbar: `<h1>Testing</h1>` + `#trainedModelPill` (`No trained model` / `Trained model ready`) + `#sessionPill` on the left; compact inline labeled selects (`#sourceSelect`, `#testExercise`, `#testEngine` defaulting to `Trained Model (ONNX)` with `Angle Rules (Baseline)` as the alternate) and `#btnTogglePlay` (`#playIcon` + `#playLabel`) on the right.
   - Left `.stage-pane`: full-bleed `#stageViewport` (`flex: 1; min-height: 0; background: var(--color-stage-charcoal);`) containing `#localVideo`, `#overlayCanvas`, `#stageIdle` (trained-model copy plus inline `#testingGateActions` with `#btnTestingGoTraining` and `#btnTestingReloadBundle`, shown when `!state.bundleLoaded && testEngine === "onnx"`), `#stageLoading` (`#stageLoadingText`), and `#notSureBanner` (`#notSureReasons`). Docked `#stageError` strip beneath the viewport surfaces dot-table errors and WebSocket `{ error }` responses; clicking Start Session with ONNX and no loaded bundle shows the explicit gate message and never silently falls back. Docked bottom `.telemetry-dock` on `--color-surface-panel` contains the 4-step `.phase-rail`, `.telemetry-divider` hairline, and 5-cell `.angles-row` (`#angLKnee`, `#angRKnee`, `#angLHip`, `#angRHip`, `#angTorso`).
   - Right `.inspector-pane` (`border-left` hairline, `overflow-y: auto`, `--color-surface-panel`): two flat hairline-separated `.inspector-section` blocks — **Live Evaluation** (`#activeEngineTag` defaulting to `Trained ONNX`, KPIs, meter, phase/reference metadata, joint feedback, research disclaimer) and **Trained Model Bundle** (read-only `.env-list` rows for `#testBundleStatus`, `#testBundleVersion`, `#testBundleFile`, `#testBundleSkeleton`, plus `#btnInspectorReloadBundle` and `#btnInspectorGoTraining`). Clinician scoring lives only in Labeling.
2. **Training › Pipeline (`#panel-training`)** — `.training-workbench` (`minmax(0, 1fr) 340px`):
   - Toolbar: `<h1>Training</h1>` + `.subview-switch` (`Pipeline` active, `#btnSwitchToLabeling` for Labeling) + `#workflowProgressPill` left; `#btnRetryBenchmark` right (single instance — never duplicated in Step 5).
   - Left `.workflow-pane` (`overflow-y: auto`): flat full-bleed `.wf-section` steps `#wf-step-1` through `#wf-step-5` separated by bottom hairlines. The current step (`.is-current`) uses `--color-accent-tint` wash and a solid amber `.step-tag`. Step 1's `.step-action-bar` retains `#btnGoSettingsModel` (copy toggles between `Download or Register Model` and `Download / Manage Models`) and shows the compact inline `#step1ModelPicker` (`Active model` label + `#step1ModelSelect`) only when more than one seeing model is installed. Step 4's `#btnGoLabeling` reads `Open Labeling` and switches to `#labeling`. Step 5 pairs `#btnRunTrain` with `#btnGoTestingTrained` (`Test Trained Model`, enabled when `state.bundleLoaded`, opening Testing on the ONNX engine).
   - Right `.training-dock` (`border-left` hairline, flex column, `min-height: 0`, `overflow: hidden`): top `.training-stepper` wrapping `#workflowStepper` (`#stepperDot1..5`, `#stepperSub1..5`); bottom `.activity-log` (`flex: 1; min-height: 0; overflow: hidden`) with `#jobStatusBadge`, hairline `#jobProgress` track, and `#jobLogs` stretching with `flex: 1; min-height: 0` on `--color-stage-charcoal`.
3. **Training › Labeling (`#panel-labeling`)** — `.labeling-workbench` (`minmax(0, 1fr) 356px`):
   - Toolbar: `<h1>Training</h1>` + `.subview-switch` (`#btnSwitchToPipeline` for Pipeline, `Labeling` active) + `#labelingSessionPill` left; `Clip` (`#labelSourceSelect`, all imported videos), `Exercise` (`#labelExercise`, auto-synced to the selected clip's `exercise_id`), and `#btnLabelTogglePlay` (`#labelPlayIcon` + `#labelPlayLabel`, `Play Clip` / `Pause Clip`) right.
   - Left `.stage-pane`: full-bleed `#labelStageViewport` (`#labelVideo`, `#labelOverlayCanvas`, `#labelStageIdle` with `#btnLabelGoPipeline` `"Import Videos in Pipeline"`, `#labelStageLoading` with `#labelStageLoadingText`); docked `#labelStageError`; docked bottom `.label-transport-dock` on `--color-surface-panel` with the hairline-bounded clip timeline scrubber `#labelScrubber` (`input[type="range"]`, `min="0" max="1000"`) and `#labelTimeReadout` (`0.0s / 0.0s`). Every imported clip streams through `/api/videos/{id}/stream` for playback and scrubbing even before dot extraction, and extracted dot tables draw onto `#labelOverlayCanvas` whenever available.
   - Right `.inspector-pane` (`border-left` hairline, `overflow-y: auto`): the **Clinician Rep Scoring** `.inspector-section` moved intact from Testing — `#clipRange`, `#btnMarkStart`, `#btnMarkEnd`, `#chkLoopClip`, `#btnGood`, `#btnNeedsWork`, `#faultChips`, `#labelNotes`, `#labelError`, `#btnSaveLabel`, `#labelsCount`, and `#savedLabels`, wired to `#labelVideo`, `#labelSourceSelect`, and `#labelExercise`.
4. **Settings (`#panel-settings`)** — `.settings-workbench` (`216px minmax(0, 1fr)`):
   - Toolbar: `<h1>Preferences</h1>` + `#settingsDirtyBadge` left; `#btnResetSettings` and `#btnSaveSettings` right.
   - Left `.settings-nav` (`--color-ground-canvas`, right hairline): `.settings-nav-item[data-pref-target]` buttons targeting `pref-models`, `pref-bridge`, `pref-tracker`, `pref-bundle`, `pref-env`.
   - Right `.settings-detail` (`overflow-y: auto`): `#settingsBanner` above `.settings-detail-inner` (`max-width: 820px`).
   - **Form topology (strict):** `#pref-models` sits **outside and before** `<form id="settingsForm">`. Inside `#pref-models` (still outside `#settingsForm`) are the active model selector row `#activeModelRow` (`#activeModelSelect.model-select`), `#modelsList`, the `Download Recommended Seeing Models` subhead with `.field-note` and `#downloadableModelsList`, the inline progress strip `#modelDownloadWrap` (`#modelDownloadStatus`, `#modelDownloadPct`, `#modelDownloadProgress`), and sibling `<form id="registerModelForm">`. Inside `#settingsForm` are `#pref-bridge`, `#pref-tracker`, `#pref-bundle`, and `#pref-env`. A `<form>` is never nested inside another `<form>`; `#btnVerifyBundle` and `#btnReloadBundle` are `type="button"` inside `#settingsForm`. Numeric and select settings render as `.pref-row` rows: `.pref-copy` (label + `.field-help`) on the left, `136px` `.pref-control` aligned right, hairline bottom divider (`#activeModelRow` uses a `200px` control). Path inputs (`#setBundleDir`) use a wider `.pref-control-path` for legibility.

### Zero-Overflow Scrolling Rule
Every flex or grid ancestor between `.app-shell` (`100dvh`) and an independently scrolling pane (`.inspector-pane`, `.workflow-pane`, `.labeling-workbench`, `.settings-detail`, `#jobLogs`, `.training-stepper` on short viewports) **must** carry both `min-height: 0` and `min-width: 0`. Omitting either allows content to blow out the bounded viewport.

### Below `960px` Fallback
Below `960px` the shell reverts to a vertical document flow: `.app-shell` becomes a column flex container with natural height, sidebar nav becomes a wrapping horizontal tab row, `.testing-workbench`, `.training-workbench`, `.labeling-workbench`, and `.settings-workbench` collapse to a single column (`minmax(0, 1fr)`), inner panes stop independently scrolling (`overflow: visible`), and the video stages retain a `4 / 3` aspect ratio. Below `600px`, `.pref-row` rows stack their `136px` controls to full width.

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
- **Sidebar Tabs:** Non-active top-level tabs use `--color-stage-muted` icons/text on transparent background over the dark rail. Active `.tab.active` uses solid `--color-accent-primary` and `--color-ink-on-accent` text, `4px` radius, and compact keycap/badge children styled in `--color-accent-deep`. Nested `.sidebar-subnav` items (`#tab-btn-pipeline`, `#tab-btn-labeling`) sit behind a `1px solid var(--color-border-subtle)` left guide line in `12px` `.tab.tab-sub` rows; `#tab-btn-training.has-active-child` uses `--color-accent-tint` fill, `--color-accent-deep` border, and `--color-accent-ink` text while Labeling is active. Collapsing removes the subnav indent/guide, hides `#tab-btn-pipeline` and all `.nav-badge` children, and keeps Testing, Training, Labeling, and Settings centered as `36px × 36px` icon buttons.
- **Training Sub-View Switcher (`.subview-switch`):** Shared `role="group"` segmented control in both Training toolbars (`Pipeline` / `Labeling`), recessed on `--color-surface-well` with `--radius-sm`, containing `12px` `.subview-btn` buttons (`--radius-xs`). The active view uses solid `--color-accent-primary` with `aria-current="page"` and `font-weight: 600`; `#btnSwitchToLabeling` and `#btnSwitchToPipeline` switch views without a standalone Labeling top-level tab.
- **Sidebar Collapse Button (`#btnToggleSidebar.sidebar-collapse-btn`):** Quiet `28px` icon button in `.sidebar-header`, kept `display: inline-flex` at `>= 960px` so it stays visible on the desktop rail and is never overridden by `display: none`. Shows an authored sidebar-panel SVG; `aria-expanded`, `aria-label`, and `title` update between `Collapse sidebar (Ctrl+B)` and `Expand sidebar (Ctrl+B)`. Hover is gated to fine pointers; `:active` uses `--color-surface-hover` fill and `--color-border-strong` border.
- **Trained Model Gate & Bundle Inspector:** `#trainedModelPill` and `#sidebarBundleState` mirror `GET /api/health` (`bundle_loaded`, `bundle_info`). In `#panel-testing`, `#testingGateActions` (`#btnTestingGoTraining`, `#btnTestingReloadBundle`) appears inside `#stageIdle` only when `!state.bundleLoaded && testEngine === "onnx"`, and Start Session shows the explicit "No trained ONNX judging bundle is loaded…" `#stageError` instead of silently falling back. The **Trained Model Bundle** inspector section uses read-only `.env-list` rows (`#testBundleStatus`, `#testBundleVersion`, `#testBundleFile`, `#testBundleSkeleton`) and `#btnInspectorReloadBundle` / `#btnInspectorGoTraining`; bundle reload reuses `POST /api/bundle/load`, refreshes health, and reports a toast.
- **Label Clip Timeline & Overlay:** `#labelStageViewport` mirrors the video stage with `#labelVideo`, `#labelOverlayCanvas`, `#labelStageIdle`, and `#labelStageLoading`. The docked `.label-transport-dock` places `#labelScrubber` (`input[type="range"]` on `accent-color: var(--color-accent-bright)`) beside `#labelTimeReadout`; `[ ]` and Space mirror `#btnMarkStart`, `#btnMarkEnd`, and `#btnLabelTogglePlay`. Any imported clip streams even without a dot table, while extracted dots draw skeleton overlays on the canvas. `#labelStageError` docks below the stage like `#stageError`.
- **Downloadable Seeing Models (`#downloadableModelsList`):** Each `.model-row.model-download-row` shows name, `Apache-2.0` badge (`.badge.ok`), mono size badge, `.model-desc` description, and either a `Downloaded` badge or a primary `Download` button (`Downloading...`, disabled while that download runs; other download buttons disable while a download job is active). Active installed models get `#activeModelRow` selector styling `.model-select` (`200px` control) and a `.badge.accent` Active badge (or a secondary `Use` button) in `#modelsList`. `#modelDownloadWrap` is a recessed `.download-progress-wrap` with `.download-progress-head` and a docked `.progress-track`/`.progress-fill` (`scaleX`) mirrored into the Activity Log (`#jobLogs`, `#jobProgress`, `#jobStatusBadge`). Step 1 mirrors model switching with `.step1-model-picker` inside `.step-action-controls`.
- **Telemetry Dock:** Four `.phase-step` cells in `--color-surface-well`; `.phase-step.active` switches to `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text. Five `.angle-cell` wells display mono tabular angles.
- **Segmented Quality & Fault Chips:** `.seg-btn.active[data-q="good"]` uses pass tint/border/ink; `[data-q="needs_work"]` uses caution tint/border/ink. Checked `.chip` inputs use `--color-accent-tint` fill, `--color-accent-bright` border, and `--color-accent-ink` text with visible keyboard focus rings.
- **Tables:** Full-width collapsed hairline tables with `--color-surface-well` `th` headers, `--color-surface-hover` row hover (gated by hover capability), mono tabular `.num` columns, and `.best-val` cells in `--color-accent-bright`.
- **Inline Banners & Toasts:** Full `1px` borders in info/well or semantic pass/caution/alert tint+ink pairs. Toasts appear bottom-right above the status bar, transition opacity/transform/visibility smoothly, and never use blocking dialogs.

## Motion, Interaction & Accessibility
- **Hover gating:** Every `:hover` rule in `ui/styles.css` lives inside `@media (hover: hover) and (pointer: fine)`. Touch and coarse-pointer devices never receive stuck hover fills.
- **Easing:** Only compositor-friendly properties transition (`background-color`, `border-color`, `color`, `opacity`, `transform`, `visibility`) with `var(--ease-out)` (`cubic-bezier(0.23, 1, 0.32, 1)`) or `linear` for progress bars. Progress bars animate `transform: scaleX(...)` (`transform-origin: left center`), never width.
- **Reduced motion:** `@media (prefers-reduced-motion: reduce)` strips non-essential transforms and movement, disables `.app-shell` grid-template-columns transition (and spinner/skeleton animations), reduces `.subview-btn` and other controls to `100ms` color transitions, and reduces notices/toasts to brief `100ms` opacity/visibility transitions. Progress fill `scaleX` values remain intact (`transition: none`).
- **Selection behavior:** Window chrome (`.app-sidebar`, `.sidebar-nav`, `.window-toolbar`, `.statusbar`, buttons, tabs, chips, labels, badges) has `user-select: none` (plus `-webkit-user-select: none`). Inputs, selects, tables, log/pre blocks, and prose paragraphs explicitly have `user-select: text`.
- **Preserved contract for `app.js`:** Every legacy DOM ID is retained except the legacy sliding tab indicator span and the legacy theme toggle button, which are removed; clinician scoring IDs moved intact from Testing to `#panel-labeling`. JavaScript hooks include `.page.active`, `.tab.active`, `#tab-btn-pipeline.active`, `#tab-btn-training.has-active-child`, `#appShell[data-view]`, `.subview-btn.active`, `.hidden`, `.not-sure-banner.visible`, `.session-pill.live`, `.is-current`, `.is-done`, `#qualityMeter` and `#jobProgress` `scaleX` transforms, and `#btnGood` / `#btnNeedsWork` `.active[data-q]` states. Playback isolation stops Testing playback when leaving `#testing` and Labeling playback when leaving `#labeling`.
- **Keyboard shortcuts and hashes:** `Alt+1` Testing, `Alt+2` Training (Pipeline), `Alt+3` Labeling, `Alt+4` Settings; `Ctrl+B` / `Cmd+B` toggles the sidebar; `Space` toggles `#btnTogglePlay` on Testing and `#btnLabelTogglePlay` on Labeling; `[` / `]` mark rep start/end on Labeling; `Ctrl+S` / `Cmd+S` saves on Settings. URL hashes `#testing`, `#training`, `#labeling`, `#training/labeling` (aliases Labeling), and `#settings` are supported.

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
- **Don't** add one-sided colored bars on rounded cards, reintroduce floating card grids in the desktop workspace, or restore a sliding tab indicator span.
- **Don't** display a numeric quality score while deterministic `"NOT SURE"` flags are active.
