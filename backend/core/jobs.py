"""Background runs: one at a time, with progress, a time limit and cancel. Status
lives in runs/<run_id>/status.json, so a restart shows "interrupted" instead of
"running forever".

A job is fn(job): job.progress(**info) reports progress, job.check() raises
Stopped when the user cancelled or the time limit passed. Both are honoured
between steps only -- a fit already running in this thread finishes first.
job.log(text) adds a line to runs/<run_id>/log.jsonl, the live log on the page.
ponytail: a thread, not a process; hard-killing one long fit needs a process
pool plus copying the data into it.
"""

import json
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

from core import logs, store

log = logs.get("jobs")

DEFAULT_TIME_LIMIT_S = 3600   # spec §8: 60 min per run, our starting point
LOG_WRITE_S = 0.5             # our starting point
_ACTIVE = {"queued", "running"}
_pool = ThreadPoolExecutor(max_workers=1)  # our starting point -- one run at a time: a run already uses the cores and the GPU
_cancel = {}                  # run_id -> Event, only for runs owned by this process
_futures = {}
_lock = threading.Lock()


class Stopped(Exception):
    """Raised by Job.check(); its message becomes the run state."""


def _update(run_path, **fields):
    with _lock:
        s = store.read_json(run_path / "status.json") or {}
        s.update(fields)
        store.write_json(run_path / "status.json", s)


def dur(seconds):
    return f"{seconds:.1f} s" if seconds < 10 else f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.1f} min"


def _write(run_path, lines):
    """Adds [(time, text)] to the run's live log. Never raises: a full disk or a locked file must not stop a run."""
    try:
        with open(run_path / "log.jsonl", "a", encoding="utf-8") as f:
            f.write("".join(json.dumps({"t": t, "text": text}) + "\n" for t, text in lines))
    except OSError as exc:
        log.warning("run %s: live log not written: %r", run_path.name, exc)


def _log(run_path, text):
    _write(run_path, [(time.time(), text)])
    log.info("run %s: %s", run_path.name, text)


def read_log(ds_id, run_id, since=0):
    """The live log's lines from number `since` on. A line still being written comes with the next read."""
    try:
        lines = (store.run_dir(ds_id, run_id) / "log.jsonl").read_bytes().split(b"\n")[:-1]
    except OSError:   # a run from before the log existed
        return []
    out = []
    for x in lines[max(since, 0):]:
        try:
            out.append(json.loads(x))
        except ValueError:   # the backend died while writing it; keep its place, the page counts lines
            out.append({"t": None, "text": "(unreadable line)"})
    return out


class Job:
    def __init__(self, ds_id, run_id, time_limit_s):
        self.ds_id, self.run_id, self.time_limit_s = ds_id, run_id, time_limit_s
        self.dir = store.run_dir(ds_id, run_id)
        self.started = None
        self.lines, self.written = [], 0.0   # step lines not yet in the file, and when it was last written

    def check(self):
        if _cancel[self.run_id].is_set():
            raise Stopped("cancelled")
        if self.time_limit_s and time.time() - self.started > self.time_limit_s:
            raise Stopped("timed_out")

    def progress(self, **info):
        try:
            _update(self.dir, progress=info)
        except OSError as exc:   # only the page waits for it: no reason to fail a fit
            log.warning("run %s: progress not written: %r", self.run_id, exc)

    def board(self, points, models):
        """Every model of the run for the live page: state, time, the scores so far. points: what a score is."""
        try:
            _update(self.dir, board={"points": points, "models": models})
        except OSError as exc:
            log.warning("run %s: board not written: %r", self.run_id, exc)

    def log(self, text, step=False, later=False):
        """step: for the page only, not for the backend's own log. later: one of very many step lines,
        written together with the next ones (at most every LOG_WRITE_S)."""
        self.lines.append((time.time(), text))
        if later and time.time() - self.written < LOG_WRITE_S:
            return
        _write(self.dir, self.lines)
        self.lines, self.written = [], time.time()
        if not (step or later):
            log.info("run %s: %s", self.run_id, text)


def start(ds_id, fn, settings, time_limit_s):
    run_id = store.new_run(ds_id)
    job = Job(ds_id, run_id, time_limit_s)
    store.write_json(job.dir / "settings.json", settings)
    _update(job.dir, state="queued", kind=settings.get("kind"), created=time.time(), time_limit_s=time_limit_s,
            progress={})
    if _cancel:   # runs queued or running in this process
        job.log("Waiting for another run to finish")
    _cancel[run_id] = threading.Event()
    _futures[run_id] = _pool.submit(_run, job, fn)
    log.info("run %s of %s queued (%s)", run_id, ds_id, settings.get("kind") or "job")
    return run_id


def _run(job, fn):
    state, error = "done", None
    if _cancel[job.run_id].is_set():
        state = "cancelled"
    else:
        job.started = time.time()
        _update(job.dir, state="running", started=job.started)
        job.log("Started")
        try:
            fn(job)
        except Stopped as stop:
            state = str(stop)
        except Exception as exc:  # noqa: BLE001 -- any failure must end as a visible state
            traceback.print_exc()
            state, error = "failed", f"{type(exc).__name__}: {exc}"
    took = f" {dur(time.time() - job.started)}" if job.started else ""
    job.log({"done": f"Finished in{took}", "cancelled": f"Cancelled after{took}" if took else "Cancelled before it started",
             "timed_out": f"Time limit of {dur(job.time_limit_s or 0)} reached"}.get(state, f"Failed: {error}"))
    _update(job.dir, state=state, error=error, finished=time.time())   # after the log: a page that sees the end has every line
    (log.warning if error else log.info)("run %s %s%s%s", job.run_id, state,
                                         f" after {time.time() - job.started:.1f}s" if job.started else "",
                                         f": {error}" if error else "")
    _cancel.pop(job.run_id, None)


def wait(run_id, timeout=None):
    _futures[run_id].result(timeout)


def cancel(ds_id, run_id):
    store.run_dir(ds_id, run_id)  # validates both ids; KeyError on bad input
    event = _cancel.get(run_id)
    if event is None:             # finished, or owned by a previous process
        return False
    if not event.is_set():
        _log(store.run_dir(ds_id, run_id), "Cancel requested: it stops when the current fit ends")
    event.set()
    return True


def status(ds_id, run_id):
    try:
        return store.read_json(store.run_dir(ds_id, run_id) / "status.json")
    except KeyError:
        return None


def list_runs(ds_id):
    try:
        ids = store.run_ids(ds_id)
    except KeyError:
        return []
    runs = [{"run_id": r, **(status(ds_id, r) or {})} for r in ids]
    for r in runs:
        r.pop("board", None)
    return sorted(runs, key=lambda s: s.get("created", 0), reverse=True)


def mark_interrupted():
    n = 0
    for run_path in store.all_run_dirs():
        s = store.read_json(run_path / "status.json") or {}
        if s.get("state") in _ACTIVE and run_path.name not in _cancel:
            _log(run_path, "Interrupted: the backend was restarted")
            _update(run_path, state="interrupted", finished=time.time())
            n += 1
    return n


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    import pandas as pd
    store.ROOT = Path(tempfile.mkdtemp())
    ds = store.create(pd.DataFrame({"a": [1]}), "d.csv")

    def work(job):
        for i in range(3):
            job.check()
            job.progress(step=i + 1, total=3)
    r = start(ds, work, {"kind": "demo"}, time_limit_s=60)
    wait(r)
    s = status(ds, r)
    assert s["state"] == "done" and s["progress"] == {"step": 3, "total": 3}, s
    assert store.read_json(store.run_dir(ds, r) / "settings.json") == {"kind": "demo"}
    Job(ds, r, 60).board("F1 per fold", [{"key": "a"}])
    assert status(ds, r)["board"] == {"points": "F1 per fold", "models": [{"key": "a"}]}
    assert "board" not in list_runs(ds)[0]                    # the run list stays small

    assert s["kind"] == "demo"                                # the page finds its running run by kind
    texts = lambda run: [x["text"] for x in read_log(ds, run)]
    assert texts(r)[0] == "Started" and texts(r)[-1].startswith("Finished in"), texts(r)
    assert read_log(ds, r, since=1) == read_log(ds, r)[1:] and read_log(ds, r, since=99) == []
    assert [dur(4.24), dur(28), dur(504)] == ["4.2 s", "28 s", "8.4 min"]
    with open(store.run_dir(ds, r) / "log.jsonl", "a", encoding="utf-8") as fh:
        fh.write('{"t": 1, "te')                              # a line still being written waits for the next read
    assert texts(r)[-1].startswith("Finished in"), texts(r)
    _log(store.run_dir(ds, r), "after a crash")               # glued to the half line: shown as unreadable, still counted
    _log(store.run_dir(ds, r), "next")
    assert texts(r)[-2:] == ["(unreadable line)", "next"], texts(r)

    def no_log(job):                                          # a log that can't be written never fails the run
        (job.dir / "log.jsonl").unlink()
        (job.dir / "log.jsonl").mkdir()
        job.log("x")
    r = start(ds, no_log, {}, time_limit_s=60)
    wait(r)
    assert status(ds, r)["state"] == "done" and read_log(ds, r) == [], status(ds, r)
    store.delete_run(ds, r)

    gate = threading.Event()
    def slow(job):
        gate.wait(5)
        job.check()
    r = start(ds, slow, {}, time_limit_s=60)
    behind = start(ds, lambda job: None, {}, time_limit_s=60)
    assert cancel(ds, r)
    gate.set()
    wait(r)
    assert status(ds, r)["state"] == "cancelled", status(ds, r)
    assert any("Cancel requested" in x for x in texts(r)) and texts(r)[-1].startswith("Cancelled"), texts(r)
    wait(behind)
    assert texts(behind)[0] == "Waiting for another run to finish", texts(behind)
    store.delete_run(ds, behind)
    assert not cancel(ds, r)                                  # finished runs can't be cancelled

    def late(job):
        time.sleep(0.3)
        job.check()
    r = start(ds, late, {}, time_limit_s=0.1)
    wait(r)
    assert status(ds, r)["state"] == "timed_out", status(ds, r)
    assert texts(r)[-1].startswith("Time limit of"), texts(r)

    def boom(job):
        raise RuntimeError("bad data")
    r = start(ds, boom, {}, time_limit_s=60)
    wait(r)
    assert status(ds, r)["state"] == "failed" and "bad data" in status(ds, r)["error"], status(ds, r)
    assert texts(r)[-1] == "Failed: RuntimeError: bad data", texts(r)

    ghost = store.new_run(ds)                                 # left "running" by a dead process
    store.write_json(store.run_dir(ds, ghost) / "status.json", {"state": "running", "created": 0})
    assert mark_interrupted() == 1
    assert status(ds, ghost)["state"] == "interrupted"
    assert texts(ghost) == ["Interrupted: the backend was restarted"], texts(ghost)
    runs = list_runs(ds)
    assert len(runs) == 5 and runs[0]["run_id"] == r and runs[-1]["run_id"] == ghost, [x["run_id"] for x in runs]
    def steps(job):                                           # very many step lines: few writes, nothing lost, in order
        writes, real = [], globals()["_write"]
        globals()["_write"] = lambda *a: (writes.append(1), real(*a))
        for i in range(2000):
            job.log(f"step {i}", later=True)
        job.log("after")
        globals()["_write"] = real
        job.progress(writes=len(writes))
    r_steps = start(ds, steps, {"kind": "demo"}, time_limit_s=60)
    wait(r_steps)
    assert [x["text"] for x in read_log(ds, r_steps)][1:-1] == [f"step {i}" for i in range(2000)] + ["after"]
    assert status(ds, r_steps)["progress"]["writes"] < 50, status(ds, r_steps)
    print("jobs self-check passed")
