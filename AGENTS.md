# AGENTS.md — Operating Manual & Project Memory Rules

Internal training app: **`motions-lab`** (`org.motions.lab`, `ADR-021`). The plain **`motions`** product name is reserved for the future consumer/B2B app (Rust crates `motions-*` and the CLI binary `motions` keep their short names).

`motions` is a local, on-device system that watches a patient doing physiotherapy or Pilates exercises on camera and evaluates their movement: which exercise, current phase, rep count, form quality score, and which body part is off. Video never leaves the device. The goal is a fast, reliable product built with **Rust** for almost everything and minimal **Python** strictly for model training.

---

## Non-Negotiable Rules (Invariants)

1. **Rust-first, Python-minimal.** Rust owns the bridge math, ONNX (a standard cross-platform format for running trained AI models) inference, video/frame decoding, dot-table generation, and the workbench backend server. Python lives **only** inside `training/` for PyTorch model training, experiment analysis, and exporting `.onnx` files.
2. **One bridge everywhere.** Training and the app must run the **exact same** bridge math (the small layer that cleans, scales, and windows body dots). Expose compiled Rust to Python via thin PyO3 (a tool that lets Python call Rust code directly) bindings, and test against shared golden JSON example files in `fixtures/`.
3. **Strict person-level splits.** People in the test set must **never** appear in the training set. Enforce this rule in code, not just by convention, so the model cannot cheat by memorizing a person's body shape.
4. **Same seeing model in training and app.** Every dot table saved to disk must record the exact seeing-model name, version, skeleton definition (number and names of dots), and SHA-256 checksum (a unique digital fingerprint of the model file).
5. **Benchmark before adopting complexity.** Always compare a self-supervised model like JEPA (Joint-Embedding Predictive Architecture — an AI model that learns movement by filling in missing pieces in abstract space) against two simpler baselines on the exact same data splits: a plain angle-rule baseline and a small supervised sequence model.
6. **Licence hygiene.** Check the licence of the **training datasets**, not just the code licence, before shipping any pretrained pose-model weights or training on public datasets. Some whole-body models are trained on non-commercial research datasets.
7. **Deterministic "not sure" checks.** Before the judging model ever outputs a score, simple code checks in the bridge must trigger a `"not sure"` state if too many dots are low-confidence, limbs are cut off by the screen edge, the person is too small, or the camera is tilted.
8. **Update docs immediately after any change, before reporting.** Whenever code, structure, decisions, or project state changes, update the affected `.md` files right after completing the work and **before** reporting that work back to the user.
9. **Keep `AGENTS.md` lean (< 10 KB) as a rules + router file.** Detailed technical specs, schemas, data/label plans, risks, and ADRs belong in the routed `docs/*.md` files. **Ask the user before creating any new `.md` file.**
10. **Keep app, MCP, and all functions in harmony.** Whenever you add, change, or remove any feature, endpoint, setting, or behavior in one part of the system (backend, UI app, CLI, or MCP server), update the matching parts in the same change so everything stays in sync.

---

## Document Map & When to Update

Each document owns one job so facts are not duplicated. Follow the relative links below.

| File | Owns | Update When |
|---|---|---|
| [`AGENTS.md`](AGENTS.md) | Operating rules, invariants, repo layout, workflow checklists | A project rule, folder boundary, or toolchain requirement changes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System diagram, crates, data contracts, data/label/camera strategy, rollout stages, risks & device performance | A crate/folder, API, file schema, pipeline stage, data plan, or risk changes |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture Decision Records (`ACCEPTED`, `PROPOSED`, `OPEN`) | A design choice is proposed, accepted, superseded, or resolved |
| [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) | End-to-end build plan (Phase 0–6), proof gates, data track & risk guardrails | A phase starts/finishes, milestones shift, or proof gates change |
| [`docs/STATUS.md`](docs/STATUS.md) | Current state, blockers, host notes, next immediate step | Right after any change, before reporting |

---

## Session Checklists

### Session Start
1. Read [`docs/STATUS.md`](docs/STATUS.md) first to see where the last session stopped.
2. Check [`docs/DECISIONS.md`](docs/DECISIONS.md) for any `OPEN` or `PROPOSED` decisions affecting your task.
3. Read the relevant section of [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) before modifying crates or schemas, and [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) for phase exit gates.

### After Any Change (Before Reporting)
1. Update [`docs/STATUS.md`](docs/STATUS.md) with what changed, what was verified, open blockers, and the exact next step.
2. Log any new design choices or resolved questions in [`docs/DECISIONS.md`](docs/DECISIONS.md).
3. Update [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) if structure or schemas changed, and [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) if phase progress or milestones changed.
4. Keep docs concise and accurate; never leave stale claims about files or tests that do not exist yet.
5. Complete these doc updates **before** writing your report to the user.

---

## Planned Repository Layout

```text
motions/
├── README.md                  # Project overview, quick start & repository guide
├── AGENTS.md                  # This file
├── docs/
│   ├── ARCHITECTURE.md        # System diagram, crates, data contracts
│   ├── DECISIONS.md           # ADRs (accepted / proposed / open)
│   ├── MASTER_PLAN.md         # End-to-end build plan (Phase 0–6)
│   └── STATUS.md              # Rolling session handoff
├── crates/
│   ├── motions-core/          # Pure Rust bridge math, skeletons, rules, reps, split checks
│   ├── motions-inference/     # Rust ONNX Runtime runner (pose + judging) & ffmpeg reader
│   ├── motions-workbench/     # Local Rust HTTP/WebSocket server, evidence cards, label queue
│   ├── motions-cli/           # Thin `motions` CLI (JSON output) & `motions mcp` stdio server
│   └── motions-py/            # Thin PyO3 bindings exposing motions-core to Python
├── rubrics/                   # Versioned exercise checklists (`squat`, `glute_bridge`, `bird_dog`)
├── assets/
│   └── brand/                 # Source brand artwork (`app_icon.jpeg`, `logo_no_background.png`, `style.jpeg`)
├── desktop/                   # Standalone Tauri v2 desktop wrapper + generated `icons/` (outside root workspace)
├── ui/                        # Offline browser UI (human Testing, agent-led Training w/ per-step takeover, Settings) + assets/
├── training/                  # Minimal Python (PyTorch) training, eval & ONNX export
└── fixtures/                  # Shared golden JSON test examples for bridge math & rep finding
```

*Note: All 5 crates (`motions-core`, `motions-inference`, `motions-workbench`, `motions-cli`, `motions-py`), `rubrics/`, `ui/`, `training/`, and `fixtures/` are implemented (Phases 0–7). All mockup/synthetic/demo data, `bundle/`, and `training/artifacts/` remain clean — ready for real public-dataset videos and Apache-2.0 ONNX pose weights.*

---

## Host Environment Notes

- OS: Linux Debian 13 (`x86_64`, 8 CPU cores, no NVIDIA GPU detected).
- Rust: `rustc 1.100.1` and `cargo` are installed in `/home/dog/.cargo/bin`. Subshells may need:
  ```bash
  export PATH="$HOME/.cargo/bin:$PATH"
  ```
- Other installed tools: `ffmpeg`, `python3`, `node`, `npm`, `pnpm`, `gcc`.
- Desktop headers: Linux GTK/WebKit/OpenCV `-dev` packages and local `/dev/video*` webcams are not currently present in this shell.

---

## Subagent & Execution Delegation

In addition to built-in coding-harness subagents/sub-models (such as Gemini Helium in Antigravity or any main session harness sub-model), delegating scoped tasks to the local **OpenCode CLI** (`/home/dog/.opencode/bin/opencode`, `v2.6.1`) is **optional — use it whenever the main model sees fit** and it could potentially improve **any aspect of the work** (such as quality, accuracy, speed, performance, organization, second-opinion review, or anything else helpful). Otherwise do the work directly or with built-in subagents. When using OpenCode, use **OpenCode Go (`opencode-go/*`) only** (never other providers), with these two models:
- `opencode-go/kimi-k3.2-flash` *(UI label: Kimi K3.2 Flash)*
- `opencode-go/deepseek-v4.1-flash` *(UI label: DeepSeek V4.1 Flash 1214)*

Example command: `opencode run --archived -m opencode-go/kimi-k3.2-flash "<scoped prompt>"` (see `opencode run --help` for flags).

---

## Communication Style

The project owner is new to many ML, computer vision, and Rust concepts. When reporting progress or asking for decisions:
- Use plain, everyday English and short sentences.
- Briefly explain any technical term on first mention.
- Prefer concrete recommendations with clear trade-offs over open-ended menus.
