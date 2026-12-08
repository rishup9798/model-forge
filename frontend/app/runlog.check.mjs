// Run from frontend/: node app/runlog.check.mjs
import assert from "node:assert/strict";
import { findLive, modelRows, runView, scoreLines } from "./runlog.js";

const st = (progress, extra) => ({ state: "running", started: 1000, time_limit_s: 3600, progress, ...extra });
const p = { model: "Logistic regression", model_index: 2, models: 4, fold: 3, folds: 5, done: 8, total: 24, since: 1300, eta_seconds: 240 };
let v = runView("train", st({ ...p, fit_step: 140 }), 1318);
assert.equal(v.title, "Training · model 2 of 4");
assert.equal(v.now, "Logistic regression, fold 3 of 5, step 140 (18 s) · about 4.0 min left");
assert.equal(v.seconds, 318);
assert.equal(Math.round(v.fraction * 100), 33);
assert.ok(!runView("train", st(p), 1600).now.includes("left"));                    // the guess has passed: don't show it
assert.match(runView("train", st(p), 4700).note, /Over the 60 min limit: it stops when the current fit ends/);
assert.equal(v.note, "");
assert.match(runView("train", st({ ...p, fold: "final" }), 1318).now, /^Logistic regression, final fit \(18 s\)/);
assert.match(runView("train", st({ ...p, phase: "scoring" }), 1318).now, /fold 3 of 5, scoring \(18 s\)/);
assert.match(runView("train", st({ ...p, epoch: 40, epochs: 200 }), 1318).now, /fold 3 of 5, epoch 40 of 200 \(18 s\)/);
assert.ok(!runView("train", st({ ...p, phase: "scoring", since: 1300, eta_from: 1000 }), 1318).now.includes("left"));
assert.match(runView("train", st({ ...p, phase: "preparing" }), 1318).now, /fold 3 of 5, preparing the rows \(18 s\)/);
assert.equal(runView("train", st({ ...p, phase: "training", epoch: 50, epochs: 100 }), 1318).fraction, 8.5 / 24);
assert.equal(runView("train", st({ ...p, phase: "scoring", epoch: 50, epochs: 100 }), 1318).fraction, 8 / 24);
v = runView("tune", st({ step: "search", model: "Ridge", model_index: 2, models: 2, trial: 3, trials: 20 }), 1010);
assert.equal(v.title, "Parameter search · model 2 of 2");
assert.match(v.now, /^Ridge, trial 3 of 20/);
assert.equal(Math.round(v.fraction * 100), 55);
assert.equal(runView("cluster", st({ model: "K-Means", model_index: 1, models: 2, since: 1000 }), 1004).now, "K-Means (4 s)");
assert.equal(runView("estimate", st({}), 1004).now, "Preparing the data");
assert.equal(runView("estimate", st({}), 1004).title, "Time estimate");
assert.ok(runView("train", st(p), 990).seconds === 0);                              // never a negative time
assert.equal(runView("train", { state: "queued" }, 0).title, "Training · waiting to start");
// ended runs, also those saved before the log existed
assert.equal(runView("train", { state: "done", started: 1000, finished: 1504 }, 9999).title, "Training finished in 8.4 min");
assert.equal(runView("train", { state: "done" }, 0).title, "Training finished");
assert.equal(runView("tune", { state: "cancelled", started: 1000, finished: 1020 }, 0).title, "Parameter search cancelled after 20 s");
assert.equal(runView("train", { state: "timed_out" }, 0).title, "Training stopped at the time limit");
assert.equal(runView("train", { state: "interrupted" }, 0).title, "Training interrupted: the backend was restarted");
v = runView("train", { state: "failed", error: "ValueError: x" }, 0);
assert.deepEqual([v.title, v.note, v.now, v.fraction], ["Training failed", "ValueError: x", "", null]);

// the model list and the score chart, from the board of the run
const m = (key, state, extra) => ({ key, label: key.toUpperCase(), device: "gpu", state, done: 0, total: 6, scores: [], seconds: null, result: "", ...extra });
const board = { points: "F1 per fold", models: [m("a", "done", { done: 6, seconds: 12, result: "F1 0.8", scores: [[1, 0.7], [2, 0.9]] }),
  m("b", "running", { done: 2, started: 1300, scores: [[1, 0.5]] }), m("c", "waiting"), m("d", "failed", { seconds: 3, result: "no luck" })] };
let rows = modelRows(st({ key: "b", phase: "training", epoch: 1, epochs: 2 }, { board }), 1318);
assert.deepEqual(rows.map((r) => [r.word, r.time, r.text]), [["Done", "12 s", "F1 0.8"], ["Training", "18 s", "2 of 6 fits, last F1 0.500"], ["Waiting", "", ""], ["Failed", "3 s", "no luck"]]);
assert.deepEqual(rows.map((r) => r.fraction), [1, 2.5 / 6, 0, null]);
assert.equal(modelRows(st({ key: "b", phase: "scoring" }, { board }), 1318)[1].fraction, 3 / 6);   // the fit is done, its score isn't
rows = modelRows({ state: "interrupted", board }, 9999);                            // a run that ended has nothing running or waiting
assert.deepEqual(rows.map((r) => r.word), ["Done", "Stopped", "Not trained", "Failed"]);
assert.deepEqual([modelRows({ state: "done" }, 0), scoreLines({}, "a")], [[], null]);  // runs from before the board existed
let sc = scoreLines(board, "a");
assert.deepEqual([sc.title, sc.unit, sc.series.length, sc.series.at(-1).y, sc.max], ["F1 per fold", "fold", 2, [0.7, 0.9], 5]);
const many = { points: "F1 per trial", models: Array.from({ length: 12 }, (_, i) => m(`m${i}`, "done", { scores: [[1, i]] })) };
sc = scoreLines(many, "m3");                                                         // too many for colours: the chosen one stands out
assert.equal(sc.series.at(-1).label, "M3");
assert.deepEqual([new Set(sc.series.slice(0, -1).map((s) => s.color)).size, sc.color(many.models[3]) !== sc.color(many.models[4])], [1, true]);

assert.equal(findLive([{ kind: "explain", state: "running" }, { kind: "train", state: "done" }], ["train"]), null);
assert.equal(findLive([{ run_id: "b", kind: "train", state: "queued" }, { run_id: "a", kind: "tune", state: "running" }], ["train", "tune"]).run_id, "b");
assert.equal(findLive(null, ["train"]), null);
console.log("run log check passed");
