# AGENTS.md — Operating Manual & Project Memory Rules

Internal training app: **`motions-lab`** (`org.motions.lab`, `ADR-021`). The plain **`motions`** product name is reserved for the future consumer/B2B app (Rust crates `motions-*` and the CLI binary `motions` keep their short names).

`motions` is a local, on-device system that watches a patient doing physiotherapy or Pilates exercises on camera and evaluates their movement: which exercise, current phase, rep count, form quality score, and which body part is off. Video never leaves the device. The goal is a fast, reliable product built with **Rust** for almost everything and minimal **Python** strictly for model training.

---

## Non-Negotiable Rules (Invariants)

1. **Rust-first, Python-minimal.** Rust owns bridge math, ONNX inference, video decoding, dot tables, and the workbench server. Python runs **strictly offline** for PyTorch training, validation/analysis, and `.onnx` export — built-in scripts in `training/`, plus optional opt-in custom methods in `<data_dir>/methods/` (`ADR-035`, loopback-only; never on the live app/Testing path).
2. **One bridge everywhere.** Training and the app run the **exact same** compiled Rust bridge math (via thin PyO3 bindings `motions-py`), tested against `fixtures/` golden JSON files. All training methods (built-in and custom) must consume canonical Rust bridge windows and pass ONNX `parity_probe.json` verification (`ADR-035`).
3. **Strict person-level splits.** Test people must **never** appear in train/val (enforced in code). Model selection must use `val` or an internal person-level holdout from `train` — never locked `test` — and locked-test evaluations are budgeted (`ADR-035`).
4. **Same seeing model in training and app.** Every dot table records seeing-model name, version, skeleton, and SHA-256. `joint_map` preserves source ONNX SHA-256, mixing `pose_model_sha256` across training clips is blocked by default, and external `dots_import` landmarks are research/offline-only unless a matching ONNX model is registered for shipping (`ADR-035`).
5. **Benchmark before adopting complexity.** Compare every new method or complex model (e.g., JEPA) on identical locked person-level splits against simpler baselines (plain angle rules where defined + small supervised model, or the active champion run) before promoting.
6. **Licence hygiene.** Verify dataset **and** pretrained-weight licences before training or shipping (reject non-commercial/AGPL-3.0 weights such as Ultralytics YOLO). External `dots_import` sources require an explicit `licence` and default `commercial_ok: false`.
7. **Deterministic "not sure" checks.** Bridge code checks must suppress scores when dots are low-confidence, limbs are clipped, the person is too small, or the camera is tilted.
8. **Update docs immediately after any change, before reporting.** Update affected `.md` files right after completing work and **before** reporting back.
9. **Keep `AGENTS.md` lean (< 10 KB) as a rules + router file.** Detailed specs, schemas, data/label plans, risks, and ADRs belong in `docs/*.md`. **Ask the user before creating any new `.md` file.**
10. **Keep app, MCP, and all functions in harmony.** Sync backend features, endpoints, settings, and guardrails across HTTP, UI, CLI, TUI, and MCP in the same change. Keep Desktop/TUI supervisor-focused (avoid bloated GUI builders for agent-authored scripts or raw JSON).
11. **Agent-authored recipes, Rust-enforced guardrails (`ADR-035`).** Agents author versioned declarative specs (profiles, tags, methods) via tools; Rust executes deterministically and enforces split, parity, licence, and promotion gates with structured self-healing errors (`{error, reason_code, details, suggested_tools}`). Humans supervise/audit optionally (manual labeling stays fallback). Custom Python methods require loopback + explicit `allow_custom_training_methods` opt-in (trusted local execution, not an OS sandbox).

---

## Document Map & When to Update

Each document owns one job so facts are not duplicated. Follow the relative links below.

| File | Owns | Update When |
|---|---|---|
| [`AGENTS.md`](AGENTS.md) | Operating rules, invariants, repo layout, workflow checklists | A project rule, folder boundary, or toolchain requirement changes |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | System diagram, crates, data contracts, data/label/camera strategy, rollout stages, risks & device performance | A crate/folder, API, file schema, pipeline stage, data plan, or risk changes |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture Decision Records (`ACCEPTED`, `PROPOSED`, `OPEN`) | A design choice is proposed, accepted, superseded, or resolved |
| [`docs/MASTER_PLAN.md`](docs/MASTER_PLAN.md) | End-to-end build plan (Phase 0–9), proof gates, data track & risk guardrails | A phase starts/finishes, milestones shift, or proof gates change |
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
│   ├── MASTER_PLAN.md         # End-to-end build plan (Phase 0–9)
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

*Note: Phases 0–9 (`ADR-035` Slices 1A–3) are implemented across all 5 crates, `rubrics/`, `ui/`, `training/`, and `fixtures/`. `bundle/` and `training/artifacts/` stay clean for real videos and Apache-2.0 ONNX weights. Runtime custom profiles live in `<data_dir>/exercises/` and custom methods in `<data_dir>/methods/` without mutating repo `rubrics/`.*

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

Delegating scoped tasks to the local **OpenCode CLI** (`/home/dog/.opencode/bin/opencode`, `v2.6.1`) is optional — use it whenever helpful (quality, accuracy, speed, organization, second-opinion review); otherwise work directly or with built-in subagents. Use **OpenCode Go (`opencode-go/*`) only**, with these two models:
- `opencode-go/kimi-k3.2-flash` *(UI label: Kimi K3.2 Flash)*
- `opencode-go/deepseek-v4.1-flash` *(UI label: DeepSeek V4.1 Flash 1214)*

Example: `opencode run --archived -m opencode-go/kimi-k3.2-flash "<scoped prompt>"`.

---

## Communication Style

The project owner is new to many ML, computer vision, and Rust concepts. When reporting progress or asking for decisions:
- Use plain, everyday English and short sentences.
- Briefly explain any technical term on first mention.
- Prefer concrete recommendations with clear trade-offs over open-ended menus.
