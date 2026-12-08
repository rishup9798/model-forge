// What the live training panel says, from a run's status (no React: runlog.check.mjs tests it in Node).
// Nothing here knows a model by name, so every model is covered, also ones added later.
import { dur } from "./apiclient.js";

export const ACTIVE = ["queued", "running"];
const KIND = { train: "Training", tune: "Parameter search", estimate: "Time estimate", cluster: "Clustering" };

// The newest queued / running run of these kinds: the one to follow after a refresh.
export const findLive = (runs, kinds) => (runs || []).find((r) => ACTIVE.includes(r.state) && kinds.includes(r.kind)) || null;

// How much of the fit under way is done (0..1), as far as the model says how many steps there are.
const within = (p) => (p.phase === "scoring" ? 0 : p.epoch && p.epochs ? Math.min(1, p.epoch / p.epochs) : 0);

// now: the server's time in seconds. fraction: 0..1, or null when there is nothing to measure.
export function runView(kind, status, now) {
  const what = status.progress?.step !== "search" && kind === "tune" && status.progress?.model ? KIND.train : KIND[kind] || "Run";
  const { state, started, finished, error, time_limit_s: limit, progress: p = {} } = status;
  if (!ACTIVE.includes(state)) {
    const took = started && finished ? dur(finished - started) : "";
    const end = { done: `finished${took && ` in ${took}`}`, cancelled: `cancelled${took && ` after ${took}`}`,
                  timed_out: "stopped at the time limit", interrupted: "interrupted: the backend was restarted" }[state] || state;
    return { title: `${KIND[kind] || "Run"} ${end}`, now: "", note: error || "", fraction: null, seconds: null };
  }
  if (state === "queued") return { title: `${what} · waiting to start`, now: "", note: "", fraction: null, seconds: null };

  const ago = (t) => Math.max(0, Math.round(now - t));
  const seconds = started ? ago(started) : null;
  const fit = p.since ? ago(p.since) : null;
  const part = [p.model, p.trial && `trial ${p.trial} of ${p.trials}`,
                p.fold && (p.fold === "final" ? "final fit" : `fold ${p.fold} of ${p.folds}`),
                p.phase === "scoring" ? "scoring" : p.phase === "preparing" ? "preparing the rows"
                  : p.epoch ? `epoch ${p.epoch} of ${p.epochs}` : p.fit_step && `step ${p.fit_step}`]
    .filter(Boolean).join(", ");
  // the guess is an average over earlier models: once this fit has outlasted it, it says nothing
  const left = p.eta_seconds != null && fit != null && ago(p.eta_from ?? p.since) < p.eta_seconds ? ` · about ${dur(p.eta_seconds)} left` : "";
  const fraction = p.total ? (p.done + within(p)) / p.total
    : p.models ? (p.model_index - 1 + (p.trial ? (p.trial - 1) / p.trials : 0)) / p.models : null;
  return {
    title: what + (p.models ? ` · model ${p.model_index} of ${p.models}` : ""),
    now: part ? part + (fit != null ? ` (${dur(fit)})` : "") + left : "Preparing the data",
    note: limit && seconds > limit ? `Over the ${Math.round(limit / 60)} min limit: it stops when the current fit ends.` : "",
    fraction, seconds,
  };
}

// One row per model of the run. fraction null: no bar.
export function modelRows(status, now) {
  const live = ACTIVE.includes(status.state), p = status.progress || {};
  const [metric, unit] = (status.board?.points || "").split(" per ");
  return (status.board?.models || []).map((m) => {
    const running = m.state === "running" && live;
    const word = { done: "Done", failed: "Failed", running: live ? "Training" : "Stopped", waiting: live ? "Waiting" : "Not trained" }[m.state] || "Stopped";
    const last = m.scores.at(-1);
    const text = running && m.total
      ? `${m.done} of ${m.total} ${unit === "trial" ? "trials" : "fits"}${last ? `, last ${metric} ${last[1].toFixed(3)}` : ""}` : m.result;
    const seconds = running && m.started ? Math.max(0, Math.round(now - m.started)) : m.seconds;
    // in a search one step is a trial of several fits, so the fit under way says little about it
    const part = running && p.key === m.key && unit !== "trial" ? (p.phase === "scoring" ? 1 : within(p)) : 0;
    return { ...m, word, text, time: seconds == null ? "" : dur(seconds),
             fraction: m.state === "failed" ? null : m.state === "done" ? 1 : m.total ? Math.min(1, (m.done + part) / m.total) : running ? null : 0 };
  });
}

const COLORS = ["#2563eb", "#16a34a", "#d97706", "#9333ea", "#0891b2", "#dc2626", "#4b5563", "#be185d"];  // = chartkit's first 8
const OTHER = "#b9ae9f";

// The score chart: one line per model. More models than colours: the chosen one in colour, the rest grey.
export function scoreLines(board, chosen) {
  const models = board?.models || [], [, unit] = (board?.points || "").split(" per ");
  if (!unit || !models.some((m) => m.scores.length)) return null;
  const color = (m) => (models.length <= COLORS.length ? COLORS[models.indexOf(m)] : m.key === chosen ? COLORS[0] : OTHER);
  const series = models.filter((m) => m.scores.length).sort((a, b) => (a.key === chosen) - (b.key === chosen) || models.indexOf(a) - models.indexOf(b))
    .map((m) => ({ label: m.label, x: m.scores.map((s) => s[0]), y: m.scores.map((s) => s[1]), color: color(m) }));
  return { title: board.points, unit, color, series, max: Math.max(2, ...models.map((m) => m.total - (unit === "fold" ? 1 : 0))) };
}
