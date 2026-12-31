/*
 * Static preview bootstrap. Loads the real production UI with read-only fixture
 * responses. No request reaches the workbench and all mutations are rejected.
 */
(() => {
  const nativeFetch = window.fetch.bind(window);
  const cache = new Map();
  const EMPTY = new URLSearchParams(location.search).get("empty") === "1";
  const preview = window.__adr038Preview = {
    runs: [],
    empty: EMPTY,
    session: EMPTY ? { session_id: "session_0003", title: "New Pilates study" } : { session_id: "session_0001", title: "Public squat study" },
    lines: [
      { line_id: "line_0001", title: "Main", status: "active" },
      { line_id: "line_0002", title: "Combine early teachers", status: "active" },
    ],
    selectedLineId: "line_0001",
  };
  const jsonResponse = (data, status = 200) => new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
  async function fixture(name) {
    if (!cache.has(name)) {
      cache.set(name, nativeFetch(`fixtures/${name}`).then(async res => {
        if (!res.ok) throw new Error(`Missing preview fixture ${name}`);
        return res.json();
      }));
    }
    return structuredClone(await cache.get(name));
  }
  function exampleRuns(base) {
    const source = base.run || base.runs?.[0] || base;
    const score = [1.0744, 0.982, 1.12, 1.18];
    return [1, 2, 3, 4].map((n, i) => ({
      ...source,
      run_id: `run_000${n}`,
      created_at_ms: Number(source.created_at_ms || 0) + i * 100000,
      epochs: n === 4 ? 24 : n * 6,
      labels_used: 9 + i * 3,
      videos_total: 42,
      train_videos: 33,
      test_videos: 1,
      unique_people: 42,
      status: n === 1 ? "promoted" : "kept_as_archive",
      promotion_note: n === 1 ? "Promoted initial champion." : "Kept as archive.",
      metrics: { ...source.metrics, combined_score: score[i] },
      last_val_metrics: { ...source.metrics, combined_score: [0.94, 1.01, 1.05, 1.09][i] },
      run_dir: `example/runs/run_000${n}`,
      bundle_dir: `example/runs/run_000${n}/bundle`,
    }));
  }
  function route(path) {
    if (path === "/api/health") return "health.json";
    if (path === "/api/index") return "index.json";
    if (path === "/api/benchmark") return "benchmark.json";
    if (path === "/api/runs" || path.startsWith("/api/runs?")) return "runs.json";
    if (path === "/api/methods") return "methods.json";
    if (path === "/api/pipeline/status") return "pipeline.json";
    if (path.startsWith("/api/agent-log")) return "agent-log.json";
    if (path === "/api/rubrics") return "rubrics.json";
    if (path === "/api/exercises") return "exercises.json";
    if (path === "/api/label-tasks/summary") return "label-summary.json";
    if (path === "/api/reps") return "reps.json";
    if (path === "/api/labels") return "labels.json";
    if (path === "/api/settings/schema") return "settings-schema.json";
    if (path === "/api/settings") return "settings.json";
    if (path === "/api/updates/status") return "updates.json";
    if (path === "/api/mcp/clients") return "mcp-clients.json";
    if (path === "/api/service/status") return "service.json";
    if (path === "/api/path/status") return "path.json";
    if (path.startsWith("/api/guide/")) return "guide.json";
    return null;
  }
  window.fetch = async (input, opts = {}) => {
    const url = new URL(typeof input === "string" ? input : input.url, location.href);
    const path = url.pathname;
    const method = String(opts.method || (typeof input !== "string" ? input.method : "GET") || "GET").toUpperCase();
    if (method !== "GET" || path.startsWith("/api/jobs") || path.endsWith("/promote") || path.endsWith("/delete")) {
      return jsonResponse({ error: "Static preview only — no workbench changes or training jobs were performed." }, 400);
    }
    if (EMPTY && path === "/api/health") {
      const data = await fixture("health.json");
      data.bundle_loaded = false;
      data.bundle_info = null;
      data.active_run_id = null;
      data.counts = { ...data.counts, videos: 0, labels: 0, runs: 0, videos_with_dots: 0, active_jobs: 0 };
      data.test_split_locked = false;
      return jsonResponse(data);
    }
    if (EMPTY && path === "/api/index") {
      const data = await fixture("index.json");
      return jsonResponse({ ...data, videos: [], testing_videos: [], labels: [], models: [], runs: [], active_run_id: null, test_split_locked: false, split_health: { ok: true, error: null, summary: { total_recordings: 0, unique_people: 0, recordings_per_split: {}, people_per_split: {}, recordings_per_exercise: {} } } });
    }
    if (EMPTY && path === "/api/benchmark") return jsonResponse({ results: [], selected_model: null });
    if (EMPTY && path.startsWith("/api/runs?")) return jsonResponse({ runs: [], active_run_id: null, total: 0, test_budget: null });
    if (EMPTY && path === "/api/pipeline/status") {
      const data = await fixture("pipeline.json");
      data.steps = (data.steps || []).map((s, i) => ({ ...s, done: false, run_state: i === 0 ? "pending" : "pending", blocked_reason: i === 0 ? null : "Complete the previous step first.", detail: i === 0 ? "Choose an installed or downloadable seeing model to begin this empty Training session." : "Not started in this Training session." }));
      data.test_split_locked = false;
      data.run = { current_number: 1, current_id: null, phase: "in_progress", completed_runs: 0, active_run_id: null, active_run_number: null, latest_run_id: null, latest_run_number: null, latest_run_status: null, has_changes_since_last_run: false, change_reasons: [], working_steps: [], new_videos_since_last_run: 0, new_labels_since_last_run: 0 };
      data.next_action = { step_id: "seeing_model", command: "motions models catalog", mcp_tool: "models_catalog", mcp_args: {}, explanation: "Choose a seeing model to begin this empty Training session." };
      data.test_budget = null;
      data.label_counts = { total: 0, proposed: 0, accepted: 0, disputed: 0, gold: 0, accepted_train: 0, accepted_test: 0 };
      data.by_exercise = {};
      data.split_health = { ok: true, error: null, summary: { total_recordings: 0, unique_people: 0, recordings_per_split: {}, people_per_split: {}, recordings_per_exercise: {} } };
      return jsonResponse(data);
    }
    if (/^\/api\/runs\/run_\d+$/.test(path)) {
      const run = preview.runs.find(r => r.run_id === path.split("/").pop());
      const report = await fixture("benchmark.json");
      return jsonResponse({ run, benchmark_report: report });
    }
    const name = route(path);
    if (!name) return jsonResponse({}, 200);
    if (name === "methods.json") return jsonResponse({ methods: [] });
    if (name === "exercises.json") {
      return jsonResponse({ exercises: [
        { exercise_id: "squat", title: "Squat", has_rubric: true, rubric_version: "1.0.0", detection_supported: true, clip_count: 14 },
        { exercise_id: "glute_bridge", title: "Glute Bridge", has_rubric: true, rubric_version: "1.0.0", detection_supported: true, clip_count: 15 },
        { exercise_id: "bird_dog", title: "Bird-Dog", has_rubric: true, rubric_version: "1.0.0", detection_supported: true, clip_count: 13 },
      ], rubric_errors: [] });
    }
    try {
      const data = await fixture(name);
      if (name === "runs.json") {
        const base = Array.isArray(data.runs) && data.runs.length ? data.runs[0] : data;
        preview.runs = exampleRuns(base);
        return jsonResponse({ ...data, runs: preview.runs, active_run_id: "run_0001", total: preview.runs.length, test_budget: { used: 6, limit: 10, fingerprint: "example-session-fingerprint" } });
      }
      if (name === "pipeline.json") {
        data.run = {
          ...data.run,
          current_number: 5,
          current_id: "run_0005",
          completed_runs: 4,
          latest_run_id: "run_0004",
          latest_run_number: 4,
          latest_run_status: "kept_as_archive",
          active_run_id: "run_0001",
          active_run_number: 1,
        };
        data.test_budget = { used: 6, limit: 10, fingerprint: "example-session-fingerprint" };
        const trained = data.steps?.find(s => s.id === "trained");
        if (trained) trained.detail = "Ready to train run_0005 (Experiment line: Main).";
        const bundle = data.steps?.find(s => s.id === "bundle");
        if (bundle) bundle.detail = "Pending run_0005 (live in Testing: run_0001).";
      }
      return jsonResponse(data);
    } catch (error) {
      return jsonResponse({ error: error.message }, 500);
    }
  };

  class PreviewWebSocket {
    static OPEN = 1;
    static CONNECTING = 0;
    constructor() {
      this.readyState = PreviewWebSocket.CONNECTING;
      setTimeout(() => {
        this.readyState = PreviewWebSocket.OPEN;
        this.onopen?.();
        this.onmessage?.({ data: JSON.stringify({ type: "snapshot", jobs: [], leases: [] }) });
      }, 0);
    }
    close() { this.readyState = 3; }
    send() {}
  }
  window.WebSocket = PreviewWebSocket;
  if (EMPTY) {
    history.replaceState(null, "", "?empty=1#training/seeing_model");
  } else if (!location.hash || location.hash === "#testing") {
    history.replaceState(null, "", "#training/trained");
  }
})();
