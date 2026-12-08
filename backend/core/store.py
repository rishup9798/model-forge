"""Datasets, fitted pipelines and training runs on disk, so a restart or a new
upload loses nothing. Layout under ROOT:

  <dataset_id>/frame.pkl          current table (after cleaning)
  <dataset_id>/meta.json          {"filename", "title", "owner", "kind", "created", "clean_ops": [...]}
  <dataset_id>/prep.joblib        {"csv", "fitted"} from the last preprocessing run
  <dataset_id>/runs/<run_id>/     one folder per training run (jobs.py)
  <dataset_id>/cache/             saved results that can be computed again (load_cached); safe to delete

pickle/joblib keep pandas dtypes exactly, but can run code when loaded -- so this
module only loads files it wrote, and every id is validated before it becomes a
path. Every dataset has an owner (a user id); only the owner reaches it (api/auth.py
guard). The owner can delete it, and DATA_RETENTION_DAYS removes stale ones (plan §24).
"""

import hashlib
import json
import re
import shutil
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import joblib
import pandas as pd
from fastapi.encoders import jsonable_encoder

from core import config, logs

ROOT = Path(config.DATA_DIR)
CACHE_CAP = config.STORE_CAP  # frames kept in memory; disk is the source of truth (STORE_CAP in backend/.env)
_ID = re.compile(r"[0-9a-f]{12}")
_cache = OrderedDict()
_stamps = {}  # dataset id -> the version of frame.pkl that the table in _cache came from
_frames = threading.Lock()  # _cache and _stamps change together
_saving = threading.Lock()  # ponytail: one table save at a time for all datasets; one lock each if saves ever queue up
log = logs.get("store")
_lock = threading.Lock()  # meta.json read-modify-write from concurrent requests


def _new_id():
    return uuid.uuid4().hex[:12]


def _check(an_id):
    if not isinstance(an_id, str) or not _ID.fullmatch(an_id):
        raise KeyError(an_id)
    return an_id


def _dir(ds_id):
    return ROOT / _check(ds_id)


# Windows refuses to replace a file another thread has open (and to open one being
# replaced) with PermissionError; the clash lasts microseconds. Measured 2026-10-31: a
# writer every 10 ms + 2 readers every 5 ms failed 12-24 of ~430 writes, 4-7 of ~1780
# reads. Retrying is the standard answer; elsewhere the first try succeeds.
SHARE_RETRIES = 40        # our starting point: x SHARE_WAIT_S = 2 s worst case
SHARE_WAIT_S = 0.05


def _retry(fn):
    for attempt in range(SHARE_RETRIES):
        try:
            return fn()
        except PermissionError:
            if attempt == SHARE_RETRIES - 1:
                raise
            time.sleep(SHARE_WAIT_S)


def write_json(path, obj):
    path = Path(path)
    # one temp file per thread: two writers of the same file never share a temp file
    tmp = path.with_suffix(f"{path.suffix}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, default=str), encoding="utf-8")
    _retry(lambda: tmp.replace(path))  # atomic: a crash never leaves half a file


def read_json(path):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return json.loads(_retry(lambda: path.read_text(encoding="utf-8")))
    except FileNotFoundError:   # deleted between the check and the read
        return None


def _file_stamp(path):
    """A file's version: changes whenever it is replaced. None when it can't be read."""
    try:
        s = path.stat()
    except OSError:
        return None
    return f"{s.st_mtime_ns}-{s.st_size}"


def _remember(ds_id, df, stamp):
    with _frames:
        _cache[ds_id] = df
        _cache.move_to_end(ds_id)
        _stamps[ds_id] = stamp
        while len(_cache) > CACHE_CAP:
            _stamps.pop(_cache.popitem(last=False)[0], None)


def frame_stamp(ds_id, df):
    """The version of the saved table -- only when `df` is the table held in memory for
    this dataset and the file has not changed since. None = don't save or reuse results."""
    try:
        path = _dir(ds_id) / "frame.pkl"
    except KeyError:
        return None
    with _frames:
        stamp = _stamps.get(ds_id) if df is not None and _cache.get(ds_id) is df else None
    return stamp if stamp and stamp == _file_stamp(path) else None


def prep_stamp(ds_id):
    """The version of the saved preprocessing, None when there is none."""
    try:
        return _file_stamp(_dir(ds_id) / "prep.joblib")
    except KeyError:
        return None


def code_stamp(*parts):
    """Changes when the .py files in these backend folders / files, Python or an installed
    package change. Call it at import: it then describes the code that is running.
    If something can't be read (a file locked by another program), the value is new each
    time: the app still starts, and results saved by another run are not reused."""
    root = Path(__file__).parent.parent
    h = hashlib.sha256(sys.version.encode())
    try:
        for f in sorted(f for p in parts for f in ([root / p] if p.endswith(".py") else (root / p).rglob("*.py"))):
            h.update(f.relative_to(root).as_posix().encode() + f.read_bytes())
        # folder names carry the version: pandas-3.0.1.dist-info
        for name in sorted(d.name for p in sys.path if Path(p).is_dir() for d in Path(p).glob("*.dist-info")):
            h.update(name.encode())
    except OSError as exc:
        log.warning("saved analyses are not reused until the next restart: %r", exc)
        return _new_id()
    return h.hexdigest()[:12]


def load_cached(ds_id, name, key):
    """A result saved under exactly this key, else None. Never raises: the caller computes."""
    if key is None:
        return None
    try:
        saved = read_json(_dir(ds_id) / "cache" / f"{name}.json")
        return saved["value"] if saved and saved["key"] == key else None
    except Exception as exc:  # noqa: BLE001 -- a damaged copy must never break a page
        log.warning("saved %s of %s can't be read, computing it: %r", name, ds_id, exc)
        return None


def save_cached(ds_id, name, key, value):
    """Keep a result for load_cached. Encoded like FastAPI encodes an answer, so a reused
    result gives the same answer (write_json alone writes dates differently). Never raises."""
    if key is None:
        return
    try:
        value = jsonable_encoder(value)
        path = _dir(ds_id) / "cache" / f"{name}.json"
        path.parent.mkdir(exist_ok=True)   # no parents: a project deleted meanwhile stays deleted
        write_json(path, {"key": key, "value": value})
    except Exception as exc:  # noqa: BLE001 -- not saved = computed again next time
        log.warning("%s of %s not saved: %r", name, ds_id, exc)


def create(df, filename, owner=None, title=None, kind="dataset"):
    """kind: "dataset" (the analysis workflow) or "bibliometric" (publication records)."""
    ds_id = _new_id()
    _dir(ds_id).mkdir(parents=True)
    write_json(_dir(ds_id) / "meta.json", {"filename": filename, "title": (title or filename), "owner": owner,
                                           "kind": kind, "created": time.time(), "clean_ops": []})
    save_frame(ds_id, df)
    df.to_pickle(_dir(ds_id) / "original.pkl")   # never overwritten: what "reset" restores
    return ds_id


def owned_by(ds_id, user_id):
    """True only for an existing dataset of this user. Datasets created before
    accounts existed have no owner and belong to nobody."""
    m = meta(ds_id)
    return bool(m) and m.get("owner") is not None and m.get("owner") == user_id


def datasets(owner):
    """This user's datasets, newest change first: id, title, kind, rows/columns, runs."""
    out = []
    for p in ROOT.iterdir() if ROOT.exists() else []:
        if not _ID.fullmatch(p.name):
            continue
        m = read_json(p / "meta.json") or {}
        if m.get("owner") != owner:
            continue
        frame = _cache.get(p.name)
        out.append({"id": p.name, "title": m.get("title") or m.get("filename"), "filename": m.get("filename"),
                    "kind": m.get("kind", "dataset"), "created": m.get("created"), "updated": _touched(p),
                    "shape": m.get("shape") or (list(frame.shape) if frame is not None else None),
                    "runs": sum(1 for r in run_ids(p.name)   # training runs, not explanation / curve jobs
                                if (read_json(p / "runs" / r / "settings.json") or {}).get("kind") in ("train", "tune", "cluster")),
                    "saved_models": len(model_ids(p.name)),
                    "preprocessed": (p / "prep.joblib").exists(), "size_mb": size_mb(p)})
    return sorted(out, key=lambda d: d["updated"], reverse=True)


def _touched(path):
    # cache/ is written when a project is only opened, which is not a change
    return max((f.stat().st_mtime for f in path.rglob("*") if f.parent != path / "cache" and f.is_file()),
               default=path.stat().st_mtime)


def update_meta(ds_id, **fields):
    with _lock:
        m = meta(ds_id)
        m.update(fields)
        write_json(_dir(ds_id) / "meta.json", m)


def rename(ds_id, title):
    title = (title or "").strip()
    if not title:
        raise ValueError("Give the project a name.")
    with _lock:
        m = meta(ds_id)
        m["title"] = title[:200]
        write_json(_dir(ds_id) / "meta.json", m)


def delete_dataset(ds_id):
    """Remove a dataset and everything made from it (runs, models, results)."""
    path = _dir(ds_id)
    with _frames:
        _cache.pop(ds_id, None)
        _stamps.pop(ds_id, None)
    shutil.rmtree(path, ignore_errors=True)


def sweep(days, now=None):
    """Delete datasets not changed for `days` days (0 = keep everything). Returns
    the ids removed. Runs at startup (app.py)."""
    if days <= 0 or not ROOT.exists():
        return []
    cutoff = (now or time.time()) - days * 86400
    gone = [p.name for p in ROOT.iterdir() if _ID.fullmatch(p.name) and _touched(p) < cutoff]
    for ds_id in gone:
        delete_dataset(ds_id)
    return gone


def has_original(ds_id):
    return (_dir(ds_id) / "original.pkl").exists()


def reset_frame(ds_id):
    """Undo every cleaning step: restore the uploaded table and forget the ops.
    Returns the restored frame, or None when the dataset predates this copy."""
    path = _dir(ds_id) / "original.pkl"
    if not path.exists():
        return None
    df = pd.read_pickle(path)
    save_frame(ds_id, df)
    with _lock:
        m = meta(ds_id) or {}
        m["clean_ops"] = []
        write_json(_dir(ds_id) / "meta.json", m)
    return df


def save_frame(ds_id, df):
    path = _dir(ds_id) / "frame.pkl"
    tmp = path.with_suffix(".pkl.tmp")
    with _saving:   # two saves share the temp file: without this, one could get the other's version
        df.to_pickle(tmp)
        stamp = _file_stamp(tmp)   # before the rename, which keeps date and size
        _retry(lambda: tmp.replace(path))
        _remember(ds_id, df, stamp)
    with _lock:   # the project list shows the shape without loading every table
        m = meta(ds_id)
        if m is not None:
            m["shape"] = list(df.shape)
            write_json(_dir(ds_id) / "meta.json", m)


def load_frame(ds_id):
    """The current table, or None for an unknown or invalid id. Callers must not
    modify the returned frame in place (it is shared through the cache)."""
    try:
        path = _dir(ds_id) / "frame.pkl"
    except KeyError:
        return None
    if ds_id in _cache:
        _cache.move_to_end(ds_id)
        return _cache[ds_id]
    if not path.exists():
        return None
    stamp = _file_stamp(path)   # before reading: a save meanwhile makes it outdated, never wrong
    df = pd.read_pickle(path)
    _remember(ds_id, df, stamp)
    return df


def meta(ds_id):
    try:
        return read_json(_dir(ds_id) / "meta.json")
    except KeyError:
        return None


def add_clean_ops(ds_id, ops):
    with _lock:
        m = meta(ds_id)
        m["clean_ops"] = m["clean_ops"] + list(ops)
        write_json(_dir(ds_id) / "meta.json", m)


def clean_ops(ds_id):
    return (meta(ds_id) or {}).get("clean_ops", [])


def save_prep(ds_id, csv, fitted):
    path = _dir(ds_id) / "prep.joblib"
    tmp = path.with_suffix(".joblib.tmp")
    joblib.dump({"csv": csv, "fitted": fitted}, tmp)
    _retry(lambda: tmp.replace(path))


def load_prep(ds_id):
    try:
        path = _dir(ds_id) / "prep.joblib"
    except KeyError:
        return None
    return joblib.load(path) if path.exists() else None


def new_run(ds_id):
    run_id = _new_id()
    run_dir(ds_id, run_id).mkdir(parents=True)
    return run_id


def run_dir(ds_id, run_id):
    return _dir(ds_id) / "runs" / _check(run_id)


def run_ids(ds_id):
    runs = _dir(ds_id) / "runs"
    return sorted(p.name for p in runs.iterdir() if _ID.fullmatch(p.name)) if runs.exists() else []


def delete_run(ds_id, run_id):
    shutil.rmtree(run_dir(ds_id, run_id), ignore_errors=True)


def model_dir(ds_id, model_id):
    return _dir(ds_id) / "models" / _check(model_id)


def model_ids(ds_id):
    root = _dir(ds_id) / "models"
    return sorted(p.name for p in root.iterdir() if _ID.fullmatch(p.name)) if root.exists() else []


def new_model_id(ds_id):
    model_id = _new_id()
    model_dir(ds_id, model_id).mkdir(parents=True)
    return model_id


def delete_model(ds_id, model_id):
    shutil.rmtree(model_dir(ds_id, model_id), ignore_errors=True)


def suggestion_path(ds_id, key):
    folder = _dir(ds_id) / "suggestions"
    folder.mkdir(exist_ok=True)
    return folder / f"{_check(key)}.json"


_ANALYSES = {"stats", "biblio"}   # folders of saved analysis results inside a dataset


def save_analysis(ds_id, kind, result):
    """Keep one analysis result (statistics, bibliometrics) for the history and the report."""
    if kind not in _ANALYSES:
        raise KeyError(kind)
    folder = _dir(ds_id) / kind
    folder.mkdir(exist_ok=True)
    a_id = _new_id()
    write_json(folder / f"{a_id}.json", {**result, "id": a_id, "created": time.time()})
    return a_id


def analyses(ds_id, kind):
    if kind not in _ANALYSES:
        raise KeyError(kind)
    folder = _dir(ds_id) / kind
    out = [read_json(p) for p in folder.glob("*.json") if _ID.fullmatch(p.stem)] if folder.exists() else []
    return sorted([a for a in out if a], key=lambda a: a["created"], reverse=True)


def delete_analysis(ds_id, kind, a_id):
    if kind not in _ANALYSES:
        raise KeyError(kind)
    (_dir(ds_id) / kind / f"{_check(a_id)}.json").unlink(missing_ok=True)


def size_mb(path):
    path = Path(path)
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.suffix != ".tmp" and p.is_file()] if path.exists() else []
    return round(sum(p.stat().st_size for p in files) / 1e6, 3)


def all_run_dirs():
    if not ROOT.exists():
        return []
    return [p for p in ROOT.glob("*/runs/*") if _ID.fullmatch(p.parent.parent.name) and _ID.fullmatch(p.name)]


if __name__ == "__main__":
    import tempfile
    from pathlib import Path
    import pandas as pd
    ROOT = Path(tempfile.mkdtemp())
    df = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64"), "t": ["x", "y", None]})
    ds = create(df, "demo.csv")
    _cache.clear()                                               # simulate a restart
    pd.testing.assert_frame_equal(load_frame(ds), df)            # dtypes survive (Int64 stays Int64)
    assert meta(ds)["filename"] == "demo.csv"
    add_clean_ops(ds, [{"op": "trim_whitespace", "column": "t"}])
    add_clean_ops(ds, [{"op": "drop_duplicates"}])
    assert [o["op"] for o in clean_ops(ds)] == ["trim_whitespace", "drop_duplicates"]
    assert load_prep(ds) is None
    save_prep(ds, "a,t\n", {"features": ["a"]})
    assert load_prep(ds)["fitted"]["features"] == ["a"]
    for bad in ("../../etc", "ABCDEF123456", "", None, "0" * 13):
        assert load_frame(bad) is None and meta(bad) is None     # never touches a path outside ROOT
    run = new_run(ds)
    write_json(run_dir(ds, run) / "status.json", {"state": "done"})
    assert run_ids(ds) == [run] and read_json(run_dir(ds, run) / "status.json") == {"state": "done"}
    assert all_run_dirs() == [run_dir(ds, run)]
    # a status file polled while it is rewritten: no reader or writer may fail (Windows sharing clash)
    status, errors, stop = run_dir(ds, run) / "status.json", [], time.time() + 1.5

    def hammer(fn):
        while time.time() < stop:
            try:
                fn()
            except Exception as exc:  # noqa: BLE001 -- collected and asserted below
                errors.append(repr(exc))

    workers = [threading.Thread(target=hammer, args=(lambda: write_json(status, {"state": "running", "n": 1}),)),
               *[threading.Thread(target=hammer, args=(lambda: read_json(status),)) for _ in range(2)]]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert not errors, errors[:3]
    assert read_json(status) == {"state": "running", "n": 1}
    write_json(status, {"state": "done"})
    try:
        run_dir(ds, "../x")
        raise AssertionError("bad run id accepted")
    except KeyError:
        pass
    for _ in range(CACHE_CAP + 2):
        create(df, "x.csv")
    assert len(_cache) == CACHE_CAP

    # ownership, projects, deletion, retention
    mine = create(df, "mine.csv", owner=7, title="My study")
    assert owned_by(mine, 7) and not owned_by(mine, 8) and not owned_by(ds, 7)   # ds: no owner = nobody's
    assert not owned_by("../../etc", 7)
    listed = datasets(7)
    assert [d["id"] for d in listed] == [mine] and listed[0]["title"] == "My study" and listed[0]["shape"] == [3, 2]
    rename(mine, "  Renamed  ")
    assert datasets(7)[0]["title"] == "Renamed"
    delete_dataset(mine)
    assert datasets(7) == [] and load_frame(mine) is None
    old = create(df, "old.csv", owner=7)
    assert sweep(0) == [] and sweep(30) == []                        # fresh data is kept
    assert sweep(30, now=time.time() + 31 * 86400) and load_frame(old) is None
    ds = create(df, "a.csv", owner=7)                     # the sweep above removed the others
    a = save_analysis(ds, "stats", {"analysis": "describe"})
    assert [x["id"] for x in analyses(ds, "stats")] == [a]
    delete_analysis(ds, "stats", a)
    assert analyses(ds, "stats") == []
    for bad in (lambda: analyses(ds, "../x"), lambda: delete_analysis(ds, "stats", "../../meta")):
        try:
            bad()
            raise AssertionError("bad name accepted")
        except KeyError:
            pass
    # saved results are valid only for the exact table they were computed from
    ds = create(df, "c.csv", owner=7)
    s1 = frame_stamp(ds, load_frame(ds))
    assert s1 and frame_stamp(ds, df.copy()) is None and frame_stamp(ds, None) is None
    assert frame_stamp("../x", df) is None and prep_stamp("../x") is None and prep_stamp(ds) is None
    before = _touched(_dir(ds))
    time.sleep(0.05)
    save_cached(ds, "page", s1, {"n": 1})
    assert _touched(_dir(ds)) == before                  # opening a project is not a change
    assert load_cached(ds, "page", s1) == {"n": 1}
    assert load_cached(ds, "page", "other") is None and load_cached(ds, "page", None) is None
    _cache.clear()                                       # restart: still valid
    assert frame_stamp(ds, load_frame(ds)) == s1
    save_frame(ds, df.head(2))                           # cleaned: no longer valid
    held = load_frame(ds)
    assert frame_stamp(ds, held) not in (None, s1)
    df.to_pickle(_dir(ds) / "frame.pkl")                 # replaced by another process
    assert frame_stamp(ds, held) is None
    (_dir(ds) / "cache" / "page.json").write_text("{")   # damaged file: compute again
    assert load_cached(ds, "page", s1) is None
    save_prep(ds, "a", {}); p1 = prep_stamp(ds)
    save_prep(ds, "a,b", {}); assert p1 and prep_stamp(ds) != p1
    # saving a table while its project is being opened must never fail (Windows)
    errors, stop = [], time.time() + 1.5
    workers = [threading.Thread(target=hammer, args=(f,)) for f in
               (lambda: save_frame(ds, df), lambda: frame_stamp(ds, load_frame(ds)), lambda: prep_stamp(ds),
                lambda: save_prep(ds, "a", {}))]
    for w in workers:
        w.start()
    for w in workers:
        w.join()
    assert not errors, errors[:3]
    delete_dataset(ds)
    save_cached(ds, "page", "k", {})                     # a late save never brings a deleted project back
    assert not _dir(ds).exists()
    assert code_stamp("eda") == code_stamp("eda") != code_stamp("preprocessing")
    # a source file that can't be read must not stop the app from starting: nothing saved is reused then
    assert _ID.fullmatch(code_stamp("gone.py")) and code_stamp("gone.py") != code_stamp("gone.py")
    # two saves at the same instant: the version never belongs to the other table
    ds, tables = create(df, "two.csv"), [pd.DataFrame({"v": [k] * 2000}) for k in (1, 2)]
    for _ in range(60):
        both = [threading.Thread(target=save_frame, args=(ds, t)) for t in tables]
        for w in both:
            w.start()
        for w in both:
            w.join()
        held = load_frame(ds)
        assert frame_stamp(ds, held) and pd.read_pickle(_dir(ds) / "frame.pkl").equals(held), "wrong table under a valid version"
    print("store self-check passed")
