"use client";

import { memo, useEffect, useMemo, useState } from "react";
import { call, dur } from "./apiclient";
import { LinePlot, niceTicks } from "./chartkit";
import EpochChart from "./epochchart";
import { ACTIVE, modelRows, runView, scoreLines } from "./runlog.js";

const LINES_SHOWN = 1000; // our starting point: newest log lines on the page until "show all"

const Lines = memo(function Lines({ lines }) {
  const [all, setAll] = useState(false);
  const from = all ? 0 : Math.max(0, lines.length - LINES_SHOWN);
  return (
    <div className="run-log-lines" tabIndex={0} aria-label="Run log">
      <div role="log">
        {from > 0 && <button type="button" className="ghost" onClick={() => setAll(true)}>Show all {lines.length.toLocaleString()} lines</button>}
        {lines.slice(from).map((x, i) => (
          <div key={from + i}><time>{x.t && new Date(x.t * 1000).toLocaleTimeString([], { hour12: false })}</time>{x.text}</div>
        ))}
      </div>
    </div>
  );
});

// The live panel of a run: what it is doing now, how far every model is, the chosen model's curve, the
// scores so far and the whole log. status: the answer of /api/run?...&since=N; lines: every log line read
// so far. The curve follows the model that is training until the user picks one.
export default function RunLog({ kind, status, lines, dsId, runId }) {
  const running = ACTIVE.includes(status.state);
  // the server's clock, kept going between two answers (the user's own clock may be wrong)
  const clock = useMemo(() => ({ now: status.now ?? status.started ?? 0, at: performance.now() }), [status]);
  const [, tick] = useState(0);
  useEffect(() => {
    if (!running) return undefined;
    const t = setInterval(() => tick((n) => n + 1), 1000);
    return () => clearInterval(t);
  }, [running]);

  const [pick, setPick] = useState(null);           // {run, key}: a pick belongs to its run
  const [curve, setCurve] = useState(null);         // {run, key, data}
  const models = status.board?.models || [];
  const chosen = (pick?.run === runId && models.find((m) => m.key === pick.key)) || models.find((m) => m.state === "running")
    || models.findLast((m) => m.state !== "waiting");
  const key = chosen?.key, steps = !!status.board?.points;     // clustering and the time estimate have no curves
  useEffect(() => {
    if (!key || !steps) return undefined;
    let old = false;
    call(`/api/run/epochs?id=${dsId}&run=${runId}&model=${key}`).then((data) => { if (!old) setCurve({ run: runId, key, data }); }).catch(() => {});
    return () => { old = true; };
  }, [status, key, steps, dsId, runId]);

  const now = clock.now + (performance.now() - clock.at) / 1000;
  const v = runView(kind, status, now);
  const rows = modelRows(status, now);
  const scores = scoreLines(status.board, key);
  const data = curve?.run === runId && curve.key === key ? curve.data : null;
  const gpu = running && models.some((m) => m.state === "running" && m.device === "gpu") && status.gpu;   // only while a GPU model trains
  return (
    <div className={`run-log${running ? " is-live" : ""}`} id="run-log">
      <div className="run-log-head">
        <b>{v.title}</b>
        {running && <progress aria-label="Run progress" max="1" {...(v.fraction == null ? {} : { value: v.fraction })} />}
        {running && v.fraction != null && <span className="run-log-time">{Math.floor(v.fraction * 100)}%</span>}
        {v.seconds != null && <span className="run-log-time">{dur(v.seconds)}</span>}
      </div>
      {v.now && <p>Now: {v.now}</p>}
      {gpu && <p className="run-log-gpu">GPU {gpu.load}% busy, {gpu.used_gb} of {gpu.total_gb} GB in use ({gpu.name})</p>}
      {v.note && <p className="run-log-note">{v.note}</p>}

      {rows.length > 0 && (
        <ul className="run-models" aria-label="Models of this run">
          {rows.map((m, i) => (
            <li key={m.key}>
              <button type="button" className={`is-${m.state}`} aria-pressed={m.key === key} disabled={!steps || m.state === "waiting"}
                      onClick={() => setPick({ run: runId, key: m.key })}>
                <i style={{ background: scores ? scores.color(models[i]) : "transparent" }} />
                <b>{m.label}</b>
                <span className="run-models-device">{m.device.toUpperCase()}</span>
                <span className="run-models-state">{m.word}</span>
                {m.fraction == null ? <span /> : <progress aria-label={`${m.label} progress`} max="1" value={m.fraction} />}
                <span className="run-models-time">{m.time}</span>
                <span className="run-models-text">{m.text}</span>
              </button>
            </li>
          ))}
        </ul>
      )}

      {steps && chosen && (
        <div className="run-charts">
          {data?.fits
            ? <EpochChart data={data} title={chosen.label} />
            : <p className="note">{chosen.label}: {running && chosen.state === "running" ? "no curve yet. Only models that train in epochs draw one." : "trained without epochs, so it has no loss curve. Its scores are in the other chart."}</p>}
          {scores && (
            <LinePlot title={`${scores.title}, every model`} xLabel={scores.unit} series={scores.series} height={300} width={640}
                      xDomain={[1, scores.max]} xTicks={niceTicks(1, scores.max).filter(Number.isInteger)} legendItems={[]}
                      note="A point is added as soon as a score is known. The colours are those of the list above." />
          )}
        </div>
      )}
      {lines.length > 0 && <Lines key={runId} lines={lines} />}
    </div>
  );
}
